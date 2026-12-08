"""
Per-window transforms: augmentation, artificial holes, normalisation.

init_transforms builds the ordered pipeline from feed_data.transforms (the order matters: holes are drawn
before every normalisation, so hidden values never leak into it); transform_x runs it on (x, x_supp), x being
the model input with holes and x_supp the ground truth. Each normalising transform has an untransform that maps
predictions back to the original coordinates. ARCHITECTURE.md §3-4 lists every option.
"""
import functools
import warnings
import numpy as np
import plotly.graph_objects as go
import os
import pandas as pd
import torch
import logging

from DISK.utils.coordinates_utils import create_skeleton_plot, compute_svd


VIEW_INVARIANT_MODES = ('none', 'plain', 'fixed', 'oriented')


def view_invariant_mode(value):
    """feed_data.transforms.viewinvariant -> 'none' | 'plain' | 'fixed'.
    Booleans are the original form of the flag: true = 'plain', false = 'none'."""
    if isinstance(value, bool) or value is None:
        return 'plain' if value else 'none'
    if value not in VIEW_INVARIANT_MODES:
        raise ValueError(f"feed_data.transforms.viewinvariant must be one of {VIEW_INVARIANT_MODES} "
                         f"(or true/false), got {value!r}")
    return value


NORMALIZE_CUBE_MODES = ('none', 'window', 'dataset', 'global')
GLOBAL_SCALE = 300.  # normalizecube=global: every dataset divided by this, in its units (mm)


def normalize_cube_mode(value):
    """feed_data.transforms.normalizecube -> 'none' | 'window' | 'dataset' | 'global'.
    Booleans are the original form of the flag: true = 'window', false = 'none'."""
    if isinstance(value, bool) or value is None:
        return 'window' if value else 'none'
    if value not in NORMALIZE_CUBE_MODES:
        raise ValueError(f"feed_data.transforms.normalizecube must be one of {NORMALIZE_CUBE_MODES} "
                         f"(or true/false), got {value!r}")
    return value


NC_STATISTICS = ('minmax', 'z', 'body', 'local')


def window_box(x, statistic):
    """(low, high), each (..., D), over the time and keypoint axes of x (..., T, K, D), NaN = missing.
    minmax: the window's bounding box. z: centre = mean of the observed points, half-width = their
    root-mean-square distance to it, the same on every axis (so the scale is isotropic). body: the
    same centre, half-width = the RMS distance of the keypoints to their OWN frame's centroid, so the
    animal's size and posture spread but not how far it travels in the window: the scale stays the
    same whatever the window's length or frame rate (feed_data.time_aug), where minmax and z grow
    with the distance covered. NormalizeCube centres on (low + high) / 2 and divides by the largest
    high - low, so for z and body it computes (x - mean) / half-width, and its untransform needs no
    other statistics."""
    if statistic == 'minmax':
        return np.nanmin(x, axis=(-3, -2)), np.nanmax(x, axis=(-3, -2))
    centre = np.nanmean(x, axis=(-3, -2))
    if statistic == 'body':
        frame_centre = np.nanmean(x, axis=-2, keepdims=True)  # (..., T, 1, D)
        radius = np.sqrt(np.nanmean(np.sum((x - frame_centre) ** 2, axis=-1), axis=(-2, -1)))
    else:
        radius = np.sqrt(np.nanmean(np.sum((x - centre[..., None, None, :]) ** 2, axis=-1), axis=(-2, -1)))
    return centre - radius[..., None], centre + radius[..., None]


def local_window_box(x, neighbourhood):
    """Local min-max statistics of one window x (T, K, D), NaN = missing, for windows of any length.
    Every frame t gets the bounding box of the `neighbourhood` frames around it (a block of that many
    frames, centred on t and shifted inward at the window's ends); returns
      offset (T, D): the centre of frame t's box, so the centring follows the animal through the window;
      amplitude (scalar): the median over frames of their box's largest extent, one scale for the window.
    (x - offset) * 2 / amplitude keeps the pose geometry linear (a shift per frame, one scale) and the values
    bounded however long the window is. A window of at most `neighbourhood` frames has a single box, the
    whole window: exactly NormalizeCube minmax. Frames whose box holds no observed point (a gap longer than
    the neighbourhood) take their offset by linear interpolation from the nearest frames that have one."""
    T = x.shape[0]
    n = max(1, min(int(neighbourhood), T))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)   # all-NaN frames / blocks
        frame_min, frame_max = np.nanmin(x, axis=1), np.nanmax(x, axis=1)          # (T, D)
        block_min = np.nanmin(np.lib.stride_tricks.sliding_window_view(frame_min, n, axis=0), axis=-1)
        block_max = np.nanmax(np.lib.stride_tricks.sliding_window_view(frame_max, n, axis=0), axis=-1)
    start = np.clip(np.arange(T) - n // 2, 0, T - n)                                # each frame's block
    low, high = block_min[start], block_max[start]                                  # (T, D)
    offset = (low + high) / 2
    amplitude = float(np.nanmedian(np.max(high - low, axis=-1)))
    missing = np.isnan(offset).any(axis=-1)
    if missing.any() and not missing.all():
        frames = np.arange(T)
        for d in range(offset.shape[-1]):
            offset[missing, d] = np.interp(frames[missing], frames[~missing], offset[~missing, d])
    return offset, amplitude


def dataset_cube_amplitude(basedir, dataset_name, divider, statistic='minmax', max_windows=50000, chunk=4096):
    """Median, over the dataset's training windows, of the amplitude NormalizeCube would divide
    that window by (its largest extent over the axes, from window_box): one scale for the whole dataset.
    Configs with more than max_windows windows are read with an even stride (deterministic)."""
    import h5py
    path = os.path.join(basedir, 'datasets', dataset_name, 'dataset_w-0-nans.h5')
    if not os.path.exists(path):
        raise FileNotFoundError(f"normalizecube=dataset needs {path} to measure the dataset's scale")
    amplitudes = []
    with h5py.File(path, 'r') as f:
        for config in f['train'].values():
            X = config['X']  # (windows, keypoints, time, D)
            step = -(-X.shape[0] // max_windows)
            for start in range(0, X.shape[0], chunk * step):
                x = X[start: start + chunk * step: step][..., :divider]   # (windows, K, T, D)
                low, high = window_box(x, statistic)
                amplitudes.append(np.max(high - low, axis=1))
    amplitude = float(np.median(np.concatenate(amplitudes)))
    logging.info(f'[NormalizeCube] {dataset_name}: dataset amplitude ({statistic}) {amplitude:.4g} '
                 f'(median over {sum(len(a) for a in amplitudes)} training windows)')
    return amplitude


def dataset_extent(basedir, dataset_name, divider):
    """(low, high), each (divider,): per axis, the smallest and largest coordinate recorded in the
    dataset, over every split and skeleton config (the min_dataset / max_dataset attributes written
    at dataset creation). The box its keypoints never leave: a stand-in for the arena."""
    import h5py
    low, high = [], []
    with h5py.File(os.path.join(basedir, 'datasets', dataset_name, 'dataset_w-0-nans.h5'), 'r') as f:
        for split in ('train', 'val', 'test'):
            for config in f[split].values() if split in f else ():
                if 'min_dataset' in config.attrs:
                    low.append(config.attrs['min_dataset'][:divider])
                    high.append(config.attrs['max_dataset'][:divider])
    return np.min(low, axis=0), np.max(high, axis=0)


@functools.lru_cache(maxsize=None)
def dataset_arena(basedir, dataset_name, divider, percentiles=(0.5, 99.5), max_windows=20000):
    """(low, high), each (divider,): per axis, the range the animal's body centre (mean of its keypoints
    at a frame) stays in over the dataset's training windows -- where the walls and the floor let it
    go. Percentiles instead of the extremes: a few mistracked frames stretch the stored
    min_dataset / max_dataset far beyond the arena. One box per dataset: the recordings of a dataset
    are not told apart in its file. Configs with more than max_windows windows are read with an even
    stride (deterministic)."""
    import h5py
    path = os.path.join(basedir, 'datasets', dataset_name, 'dataset_w-0-nans.h5')
    if not os.path.exists(path):
        raise FileNotFoundError(f"feed_data.transforms.location needs {path} to measure the arena")
    centres = []
    with h5py.File(path, 'r') as f:
        for config in f['train'].values():
            if 'X' not in config or config['X'].shape[0] == 0:
                continue
            X = config['X']  # (windows, keypoints, time, D)
            centres.append(np.nanmean(X[::-(-X.shape[0] // max_windows)][..., :divider], axis=1).reshape(-1, divider))
    low, high = np.nanpercentile(np.concatenate(centres), percentiles, axis=0)
    logging.info(f'[Location] {dataset_name}: arena of the body centre, low {np.round(low, 1)}, high {np.round(high, 1)}')
    return low, high


@functools.lru_cache(maxsize=None)
def dataset_frontness(basedir, dataset_name, divider, min_straightness=0.5, max_windows=20000):
    """{keypoint name: how far in front of the body's centre it sits, in the dataset's units}, measured
    once per dataset for ViewInvariant_oriented. On the training windows whose path is straight
    enough (ViewInvariant_fixed's criterion), each keypoint's offset from the barycenter at the
    middle frame is projected on the direction of travel, and averaged: positive for the head end,
    negative for the tail end, without naming any keypoint. Configs with more than max_windows windows
    are read with an even stride (deterministic)."""
    import h5py
    import json
    path = os.path.join(basedir, 'datasets', dataset_name, 'dataset_w-0-nans.h5')
    if not os.path.exists(path):
        raise FileNotFoundError(f"viewinvariant=oriented needs {path} to measure which keypoints are in front")
    total, count = {}, {}
    with h5py.File(path, 'r') as f:
        for config in f['train'].values():
            if 'X' not in config or config['X'].shape[0] == 0:
                continue
            names = json.loads(config.attrs['keypoints'])
            X = config['X']  # (windows, keypoints, time, D)
            x = X[::-(-X.shape[0] // max_windows)][..., :2]
            centre = np.nanmean(x, axis=1)                                         # (windows, time, 2)
            path_length = np.linalg.norm(np.diff(centre, axis=1), axis=-1).sum(1)
            net = centre[:, -1] - centre[:, 0]
            distance = np.linalg.norm(net, axis=-1)
            straight = distance >= min_straightness * np.maximum(path_length, 1e-9)
            middle = x.shape[2] // 2
            offset = x[straight, :, middle] - centre[straight, middle][:, None]    # (windows, keypoints, 2)
            ahead = (offset * (net[straight] / distance[straight, None])[:, None]).sum(-1)
            for k, name in enumerate(names):
                total[name] = total.get(name, 0.) + np.nansum(ahead[:, k])
                count[name] = count.get(name, 0) + np.isfinite(ahead[:, k]).sum()
    frontness = {name: float(total[name] / count[name]) if count[name] else 0. for name in total}
    logging.info(f'[ViewInvariant_oriented] {dataset_name}: front to rear '
                 + ', '.join(f'{k} {v:.3g}' for k, v in sorted(frontness.items(), key=lambda kv: -kv[1])))
    return frontness


def init_transforms(_cfg, keypoints, divider, length_input_seq, basedir, outputdir, 
                    dataset_name=None, add_missing=True,
                    init_proba_df=None, length_proba_df=None): 
    """The ordered transform pipeline of feed_data.transforms: TimeStretch -> ViewInvariant -> holes
    (AddMissing_LengthProba, when add_missing) -> Location -> RandomRotation -> Normalize -> NormalizeCube /
    GlobalScale -> Arcsinh -> Swap2Kp -> Mirror -> ScaleJitter -> Jitter -> DropKeypoints, each included only
    when its option is on. Returns the list and the hole transform's probability tables."""
    transforms = []
    seed = _cfg.feed_data.transforms.add_missing.get('seed', None) if 'add_missing' in _cfg.feed_data.transforms else None
    time_stretch = _cfg.feed_data.transforms.get('time_stretch', 0)
    if time_stretch:
        transforms.append(TimeStretch(min_fraction=time_stretch, proba=1, divider=divider, verbose=0,
                                      outputdir=outputdir, seed=seed))
    vi_mode = view_invariant_mode(_cfg.feed_data.transforms.viewinvariant)
    if vi_mode != 'none':
        vi_class = {'plain': ViewInvariant, 'fixed': ViewInvariant_fixed, 'oriented': ViewInvariant_oriented}[vi_mode]
        vi_kwargs = {}
        if vi_mode == 'oriented':
            vi_kwargs['frontness'] = dataset_frontness(basedir, dataset_name if dataset_name else _cfg.dataset.name, divider)
        vi_transform = vi_class(proba=1, divider=divider, verbose=0, outputdir=outputdir, **vi_kwargs)
    # viewinvariant_on_observed: true -> ViewInvariant runs after the holes are drawn, so its centring and
    # rotation see only the coordinates the model is given; false -> before (every run up to step26), when
    # the middle frame's barycentre, body axis and front/back sign also read the values about to be hidden.
    vi_on_observed = _cfg.feed_data.transforms.get('viewinvariant_on_observed', False)
    if vi_mode != 'none' and not vi_on_observed:
        transforms.append(vi_transform)

    if 'add_missing' in _cfg.feed_data.transforms.keys():
        d_name = dataset_name if dataset_name else _cfg.dataset.name

        # ------------------------------------------------------------------
        # ONLY read from disk if DataFrames weren't passed directly (from .h5)
        # ------------------------------------------------------------------
        if init_proba_df is None or length_proba_df is None:
            file_0 = _cfg.feed_data.transforms.add_missing.files[0].replace(_cfg.dataset.name, d_name)
            file_0_path = os.path.join(basedir, 'datasets', file_0)
            
            if not os.path.exists(file_0_path):
                error_msg = f"[Transforms] Missing probability files for dataset '{d_name}'. Expected to find: {file_0_path}."
                logging.error(error_msg)
                raise FileNotFoundError(error_msg)
                
            file_1 = _cfg.feed_data.transforms.add_missing.files[1].replace(_cfg.dataset.name, d_name)
            length_proba_df = pd.read_csv(os.path.join(basedir, 'datasets', file_1))
            if 'length' not in length_proba_df.columns:
                raise ValueError(f'No "length" column in file {file_1}.')
                
            length_proba_df['length'] = length_proba_df['length'].astype('int')
            length_proba_df['keypoint'] = length_proba_df['keypoint'].astype('str')
            
            if file_0.endswith('.txt'):
                init_proba = np.loadtxt(os.path.join(basedir, 'datasets', file_0))
                init_proba_df = pd.DataFrame(columns=('keypoint',), data=keypoints)
                init_proba_df.loc[:, 'proba'] = init_proba
            elif file_0.endswith('.csv'):
                init_proba_df = pd.read_csv(os.path.join(basedir, 'datasets', file_0), dtype={'keypoint': str})
            else:
                raise ValueError('Invalid missing file extension.')
        # ------------------------------------------------------------------
        # Check whether keypoint probabilities depend on sets or are independent
        # (Fall back to checking keypoints names if file_1 wasn't loaded from a path)
        files = getattr(_cfg.feed_data.transforms.add_missing, 'files', None)
        
        if files is not None and len(files) > 1:
            file_1 = files[1]
            indep_keypoints = False if 'set_keypoint' in file_1 else True
        else:
            indep_keypoints = True

        if files is not None and len(files) > 2:
            file_2 = files[2].replace(_cfg.dataset.name, d_name)
            proba_n_missing = np.loadtxt(os.path.join(basedir, 'datasets', file_2))
        else:
            proba_n_missing = None

        if 'n_distinct_missing' in _cfg.feed_data.transforms.add_missing:
            n_distinct_missing = _cfg.feed_data.transforms.add_missing.n_distinct_missing
        else:
            n_distinct_missing = None

        # None (default) reproduces today's behaviour: an uncontrolled draw every call. Set to
        # make holes a function of (seed, epoch, sample index) -- see AddMissing_LengthProba.
        add_missing_seed = _cfg.feed_data.transforms.add_missing.get('seed', None)

        if add_missing:
            addmissing_transform = AddMissing_LengthProba(
                length_proba_df, keypoints, init_proba_df, divider=divider,
                proba_n_missing=proba_n_missing,
                n_distinct_missing=n_distinct_missing,
                indep_keypoints=indep_keypoints,
                pad=_cfg.feed_data.transforms.add_missing.pad,
                seed=add_missing_seed,
                whole_frame_proba=_cfg.feed_data.transforms.add_missing.get('whole_frame_proba', 0),
                whole_frame_length=_cfg.feed_data.transforms.add_missing.get('whole_frame_length', (4, 12)),
                whole_frame_train_only=_cfg.feed_data.transforms.add_missing.get('whole_frame_train_only', True),
                holes_on_real_gaps=_cfg.feed_data.transforms.add_missing.get('holes_on_real_gaps', False),
                verbose=0, proba=1, outputdir=outputdir
            )
            transforms.append(addmissing_transform)
            subset_keypoints = _cfg.feed_data.transforms.get('subset_keypoints', None)
            if subset_keypoints:   # test option evaluate.keep_keypoints: a smaller skeleton, before normalisation
                transforms.append(SubsetKeypoints(subset_keypoints, seed=add_missing_seed, proba=1, divider=divider,
                                                  verbose=0, outputdir=outputdir))
    if vi_mode != 'none' and vi_on_observed:
        transforms.append(vi_transform)

    if _cfg.feed_data.transforms.get('location', False):
        # right after the holes are drawn: it reads the coordinates ViewInvariant left, before any other change
        if _cfg.feed_data.transforms.get('rotation', 0) or _cfg.feed_data.transforms.get('mirror', 0):
            raise ValueError("feed_data.transforms.location cannot be combined with rotation or mirror: "
                             "they move the animal without moving the arena")
        transforms.append(Location(arena=dataset_arena(basedir, dataset_name if dataset_name else _cfg.dataset.name, divider),
                                   proba=1, divider=divider, verbose=0, outputdir=outputdir))

    rotation = _cfg.feed_data.transforms.get('rotation', 0)
    if rotation:
        if vi_mode != 'none':
            raise ValueError("feed_data.transforms.rotation needs viewinvariant=none: "
                             "ViewInvariant rotates every window back onto its body axis")
        transforms.append(RandomRotation(proba=rotation, divider=divider, verbose=0, outputdir=outputdir,
                                         seed=_cfg.feed_data.transforms.add_missing.get('seed', None)))

    if _cfg.feed_data.transforms.normalize:
        transforms.append(Normalize(proba=1, divider=divider, verbose=0, outputdir=outputdir))
    nc_mode = normalize_cube_mode(_cfg.feed_data.transforms.normalizecube)
    if nc_mode == 'global':
        transforms.append(GlobalScale(proba=1, divider=divider, verbose=0, outputdir=outputdir))
    elif nc_mode != 'none':
        statistic = _cfg.feed_data.transforms.get('normalizecube_stat', 'minmax')
        if statistic not in NC_STATISTICS:
            raise ValueError(f"feed_data.transforms.normalizecube_stat must be one of {NC_STATISTICS}, got {statistic!r}")
        if statistic == 'local' and nc_mode != 'window':
            raise ValueError("normalizecube_stat=local is per window: it needs feed_data.transforms.normalizecube=window")
        amplitude = dataset_cube_amplitude(basedir, dataset_name if dataset_name else _cfg.dataset.name, divider,
                                           statistic) if nc_mode == 'dataset' else None
        nc_transform = NormalizeCube(proba=1, divider=divider, verbose=0, outputdir=outputdir,
                                     amplitude=amplitude, statistic=statistic,
                                     local_seconds=_cfg.feed_data.transforms.get('normalizecube_local_seconds', 1.0))
        transforms.append(nc_transform)
        if add_missing and amplitude is None:   # per-window scale: holes must leave it one (AddMissing._has_scale)
            addmissing_transform.scale_of = nc_transform.scale
        if _cfg.feed_data.transforms.get('normalizecube_arcsinh', False):
            transforms.append(Arcsinh(proba=1, divider=divider, verbose=0, outputdir=outputdir))
    if 'swap' in _cfg.feed_data.transforms.keys() and _cfg.feed_data.transforms.swap > 0:
        swap_seed = _cfg.feed_data.transforms.add_missing.get('seed', None)
        transforms.append(Swap2Kp(proba=_cfg.feed_data.transforms.swap, divider=divider, verbose=0,
                                  outputdir=outputdir, seed=swap_seed))

    mirror = _cfg.feed_data.transforms.get('mirror', 0)
    if mirror:
        transforms.append(Mirror(proba=mirror, divider=divider, verbose=0, outputdir=outputdir, seed=seed))
    scale_jitter = _cfg.feed_data.transforms.get('scale_jitter', 0)
    if scale_jitter:
        transforms.append(ScaleJitter(max_change=scale_jitter, proba=1, divider=divider, verbose=0,
                                      outputdir=outputdir, seed=seed))
    jitter = _cfg.feed_data.transforms.get('jitter', 0)
    if jitter:
        transforms.append(Jitter(sigma=jitter, window_proba=_cfg.feed_data.transforms.get('jitter_proba', 1),
                                 proba=1, divider=divider, verbose=0, outputdir=outputdir, seed=seed))
    drop_keypoints = _cfg.feed_data.transforms.get('drop_keypoints', 0)
    if drop_keypoints:
        if 'chronos_disk' not in _cfg.network.type:
            raise ValueError("feed_data.transforms.drop_keypoints needs network=chronos_disk: "
                             "the other networks take a fixed number of keypoints")
        transforms.append(DropKeypoints(proba=drop_keypoints,
                                        window_proba=_cfg.feed_data.transforms.get('drop_keypoints_proba', 1),
                                        divider=divider, verbose=0, outputdir=outputdir, seed=seed))

    return transforms, proba_n_missing


def train_rng(seed, salt, kwargs):
    """The generator of a training-only augmentation for this window, or None on val and test.
    seed=None: an uncontrolled draw; an int: a function of (seed, epoch, window index, hole copy),
    salted so each augmentation draws its own sequence (AddMissing_LengthProba: none, Swap2Kp: 1,
    RandomRotation: 2)."""
    if not str(kwargs.get('split', '')).endswith('train'):
        return None
    if seed is None:
        return np.random.default_rng()
    copy = kwargs.get('copy', 0)
    return np.random.default_rng([int(seed), int(kwargs.get('epoch', 0)), int(kwargs.get('index', 0)), salt]
                                 + ([int(copy)] if copy else []))


class Transform(object):
    """
    The transforms are applied to input tensor of shape (timepoints, n_keypoints * 3D in format xyzxyz...)
    The same exact transform (same parameters) needs to be applied to the input tensor
    because it corresponds to one sequence, one movement
    """

    def __init__(self, proba, divider, verbose=0, outputdir='', **kwargs):
        self.proba = proba
        self.verbose = verbose
        self.outputdir = outputdir
        self.divider = divider

    @staticmethod
    def apply_transform(x, *args):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        ### NB: I added this option for x_supp where the transform is calculated on x and applied on x and x_supp
        raise NotImplementedError

    def untransform(self, x, *args, **kwargs):
        raise NotImplementedError


class ViewInvariant(Transform):
    """
    See: Xia, H., & Gao, X. (2021). Multi-scale mixed dense graph convolution network for skeleton-based action
         recognition. IEEE Access, 9, 36475–36484. https://doi.org/10.1109/ACCESS.2020.3049029

    This only applies a rotation in the X-Y plane. No norm transformation is carried.

    IMPORTANT DIFFERENCE BETWEEN ON THE GROUND AND CLIMBING SEQUENCES:
    - for the climbing sequences, the 3rd SVD vector is chosen to align (the one perpendicular to the back) instead
    of the 1st one
    - indeed, when the mouse is standing, the main vector of the SVD, the one along the back has only a small component
    on the XY plane, which makes the projection quite noisy and unstable.
    - the output transformed sequences should have the mouse main axis aligned with the y=0 axis and face the increasing
    x numbers - to continue to check
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # None (what init_transforms passes): the middle frame of each window, whatever its length
        # (feed_data.time_aug draws windows of several lengths); an int: that frame, or the last one
        # of a shorter window. For a SEQ_LENGTH window both give SEQ_LENGTH // 2.
        self.index_frame = kwargs.get('index_frame')

    def __str__(self):
        return 'ViewInvariant'

    def reference_frame(self, x):
        """The frame the rotation is computed on: see index_frame in __init__."""
        return x.shape[0] // 2 if self.index_frame is None else min(self.index_frame, x.shape[0] - 1)

    def svd_frame(self, x):
        """The frame the SVD is taken on: the frame nearest reference_frame with at least 3 observed
        keypoints (all of them for a smaller skeleton), or failing that, nearest with the most.
        With the holes already drawn (viewinvariant_on_observed) the reference frame can be partly or
        entirely missing; on a hole-free window it is always the reference frame."""
        n_observed = np.sum(~np.any(np.isnan(x), axis=2), axis=1)                 # (time,)
        enough = n_observed >= min(3, x.shape[1])
        candidates = np.where(enough if enough.any() else n_observed == n_observed.max())[0]
        return candidates[np.argmin(np.abs(candidates - self.reference_frame(x)))]

    def compute_transform(self, x):
        """Compute the transform"""
        # x is of shape (timepoints, n_keypoints , 3)
        points = x[self.svd_frame(x), :, :]
        points = points[~np.any(np.isnan(points), axis=1)]
        if len(points) == 0:
            # a window with no observed value at all (evaluate.real_gaps: 3 bogna test windows inside a stretch where
            # every keypoint is missing; never scored) has no orientation: left as it is
            return np.zeros(x.shape[-1]), np.eye(x.shape[-1]), 0, 0.

        barycenter, A = compute_svd(points)

        max_component_in_A = np.argmax(np.abs(A), axis=0)
        # choosing the vector which has the max component with our first_axis:
        if max_component_in_A[0] == 2:
            # the mouse is standing or climbing
            index_vect = 2
        else:
            # the mouse is on the ground, the main axis is the vector we need
            index_vect = 0
        vectx = A[:, index_vect]
        first_axis = np.array([1, 0, 0])
        # the angle with cos is the absolute measure of theta without a direction, only the tan calculus is giving the direction
        angle = np.arctan2(first_axis[1], first_axis[0]) - np.arctan2(vectx[1], vectx[0])
        return barycenter, A, index_vect, angle

    @staticmethod
    def apply_transform(x, barycenter, angle):
        if x is None:
            return None
        x_norm = np.copy(x) - barycenter
        x_prime = np.copy(x) - barycenter

        # modify the x coordinates
        x_prime[:, :, 0] = x_norm[:, :, 0] * np.cos(angle) - x_norm[:, :, 1] * np.sin(angle)
        # modify the y coordinates
        x_prime[:, :, 1] = x_norm[:, :, 0] * np.sin(angle) + x_norm[:, :, 1] * np.cos(angle)

        x_tmp = np.copy(x) - barycenter
        x_tmp = torch.from_numpy(x_tmp)
        x_prime_torch = torch.from_numpy(x_prime)
        angle_torch = torch.Tensor([angle]).type(torch.float)
        x_tmp[:, :, 0] = torch.cos(angle_torch) * x_prime_torch[:, :, 0] + torch.sin(angle_torch) * x_prime_torch[:, :, 1]
        x_tmp[:, :, 1] = - torch.sin(angle_torch) * x_prime_torch[:, :, 0] + torch.cos(angle_torch) * x_prime_torch[:, :, 1]

        return x_prime

    def make_visualization(self, x, barycenter, A, index_vectx, x_prime, **kwargs):
        a = create_skeleton_plot(x[self.reference_frame(x)], kwargs['skeleton_graph'], color='darkblue', name='Original')
        names = ['chosen' if index_vectx == i else 'not' for i in range(3)]
        scale = (kwargs['max_sample'] - kwargs['min_sample'])/2
        if self.divider > 2:
            a.append(go.Scatter3d(x=[barycenter[0], barycenter[0] + scale[0] * A[0, 0]],
                                    y=[barycenter[1], barycenter[1] + scale[0] * A[1, 0]],
                                    z=[barycenter[2], barycenter[2] + scale[0] * A[2, 0]],
                                    line=dict(color='blue', width=2),
                                    name=names[0]))
            a.append(go.Scatter3d(x=[barycenter[0], barycenter[0] + scale[1] * A[0, 1]],
                                    y=[barycenter[1], barycenter[1] + scale[1] * A[1, 1]],
                                    z=[barycenter[2], barycenter[2] + scale[1] * A[2, 1]],
                                    line=dict(color='orange', width=2),
                                    name=names[1]))
            a.append(go.Scatter3d(x=[barycenter[0], barycenter[0] + scale[2] * A[0, 2]],
                                    y=[barycenter[1], barycenter[1] + scale[2] * A[1, 2]],
                                    z=[barycenter[2], barycenter[2] + scale[2] * A[2, 2]],
                                    line=dict(color='green', width=2),
                                    name=names[2]))
            layout = go.Layout(scene=dict(aspectmode='cube',
                                          xaxis=dict(
                                             backgroundcolor="rgba(0, 0, 0,0)",
                                             gridcolor="white",
                                             showbackground=True,
                                             zerolinecolor="white",),
                                          yaxis=dict(
                                            backgroundcolor="rgba(0, 0, 0,0)",
                                            gridcolor="white",
                                            showbackground=True,
                                            zerolinecolor="white"),
                                          zaxis=dict(
                                            backgroundcolor="rgba(0, 0, 0,0)",
                                            gridcolor="white",
                                            showbackground=True,
                                            zerolinecolor="white",),))
        else:
            a.append(go.Scatter(x=[barycenter[0], barycenter[0] + scale[0] * A[0, 0]],
                                    y=[barycenter[1], barycenter[1] + scale[0] * A[1, 0]],
                                    line=dict(color='blue', width=2),
                                    name=names[0]))
            a.append(go.Scatter(x=[barycenter[0], barycenter[0] + scale[1] * A[0, 1]],
                                    y=[barycenter[1], barycenter[1] + scale[1] * A[1, 1]],
                                    line=dict(color='orange', width=2),
                                    name=names[1]))
            a.append(go.Scatter(x=[barycenter[0], barycenter[0] + scale[2] * A[0, 2]],
                                    y=[barycenter[1], barycenter[1] + scale[2] * A[1, 2]],
                                    line=dict(color='green', width=2),
                                    name=names[2]))
            layout = go.Layout(scene=dict(aspectmode='cube',
                                          xaxis=dict(
                                             backgroundcolor="rgba(0, 0, 0,0)",
                                             gridcolor="white",
                                             showbackground=True,
                                             zerolinecolor="white",),
                                          yaxis=dict(
                                            backgroundcolor="rgba(0, 0, 0,0)",
                                            gridcolor="white",
                                            showbackground=True,
                                            zerolinecolor="white"),))

        fig = go.Figure(data=a, layout=layout)
        fig.write_html(os.path.join(self.outputdir, f"data_before_view_invariant_{kwargs['index']}.html"))

        a1 = create_skeleton_plot(x_prime[self.reference_frame(x_prime), :].reshape(-1, self.divider), kwargs['skeleton_graph'],
                                  color='darkblue', name=f'Transformed index {index_vectx}')
        if self.divider > 2:
            a1.append(go.Scatter3d(x=[0, scale[0]], y=[0, 0],  z=[0, 0],  line=dict(color='blue', width=2)))
            a1.append(go.Scatter3d(x=[0, 0],  y=[0, scale[1]], z=[0, 0],  line=dict(color='orange', width=2)))
            a1.append(go.Scatter3d(x=[0, 0],  y=[0, 0],  z=[0, scale[2]], line=dict(color='green', width=2)))
        else:
            a1.append(go.Scatter(x=[0, scale[0]], y=[0, 0],line=dict(color='blue', width=2)))
            a1.append(go.Scatter(x=[0, 0],  y=[0, scale[1]], line=dict(color='orange', width=2)))
            a1.append(go.Scatter(x=[0, 0],  y=[0, 0], line=dict(color='green', width=2)))
        fig = go.Figure(data=a1, layout=layout)
        fig.write_html(os.path.join(self.outputdir, f"data_after_view_invariant_{kwargs['index']}.html"))

        fig = go.Figure(data=a[:-3], layout=layout)
        fig.write_html(os.path.join(self.outputdir, f"data_before_view_invariant_no_basis_{kwargs['index']}.html"))


    def __call__(self, x, *args, x_supp=(), **kwargs):

        barycenter, A, index_vect, angle = self.compute_transform(x)

        """ Apply the transform """
        # x and x_prime is with holes if any
        x_prime = self.apply_transform(x, barycenter, angle)
        # x_supp_prime has no holes if any, if not, not used
        x_supp_prime = []
        for xx in x_supp:
            x_supp_prime.append(self.apply_transform(xx, barycenter, angle))

        if (kwargs.get('verbose_sample', False) or self.verbose == 2) and kwargs.get('skeleton_graph') is not None:
            ### visualization for debugging puposes
            self.make_visualization(x, barycenter, A, index_vect, x_prime, **kwargs)

        kwargs['VI_barycenter'] = barycenter
        kwargs['VI_angle'] = angle
        ## update min and max sample in the kwargs dict after ViewInvariant
        max_ = np.nanmax(x_prime, axis=(0, 1))  # should be of shape 3 (for the x, y, and z axes)
        min_ = np.nanmin(x_prime, axis=(0, 1))  # same
        kwargs['min_sample'] = min_
        kwargs['max_sample'] = max_

        if np.all(np.isnan(x_prime)):
            print('[ViewInvariant] all nan in x_prime')

        return x_prime, tuple(x_supp_prime), kwargs

    def untransform(self, x, *args, **kwargs):
        ## then un-View Invariant

        if torch.is_tensor(kwargs['VI_barycenter']):
            angle = kwargs['VI_angle'].detach().cpu().numpy()
            barycenter = kwargs['VI_barycenter'].detach().cpu().numpy()
        else:
            angle = kwargs['VI_angle']
            barycenter = kwargs['VI_barycenter']

        if len(x.shape) == 3:  # time, keypoints, 3D or 2D

            x_norm = np.array(x)
            x_prime = np.array(x)
            barycenter = np.tile(np.tile(barycenter, x.shape[1]), x.shape[0]).reshape(x.shape)
            x_prime[:, :, 0] = np.cos(angle) * x_norm[:, :, 0] + np.sin(angle) * x_norm[:, :, 1]
            x_prime[:, :, 1] = - np.sin(angle) * x_norm[:, :, 0] + np.cos(angle) * x_norm[:, :, 1]
            x_prime += barycenter

            x_prime[x == 0] = 0

            return x_prime

        elif len(x.shape) == 4:  # batch, time, keypoints, 2D or 3D

            x_norm = np.array(x)
            x_prime = np.array(x)

            angle_tiled = np.tile(np.tile(angle,  x.shape[2]), x.shape[1]).reshape(x.shape[:-1])
            barycenter = np.tile(np.tile(kwargs['VI_barycenter'], x.shape[2]), x.shape[1]).reshape(x.shape)

            x_prime[:, :, :, 0] = np.cos(angle_tiled) * x_norm[:, :, :, 0] + np.sin(angle_tiled) * x_norm[:, :, :, 1]
            x_prime[:, :, :, 1] = - np.sin(angle_tiled) * x_norm[:, :, :, 0] + np.cos(angle_tiled) * x_norm[:, :, :, 1]
            x_prime += barycenter

            x_prime[x == 0] = 0

            return x_prime

        else:
            raise ValueError


class ViewInvariant_fixed(ViewInvariant):
    """
    Same SVD-based view-invariant rotation as ViewInvariant, but resolves the SVD sign
    ambiguity using the animal's own direction of motion instead of hardcoded keypoint
    identities (front/back keypoint indices).

    THE AMBIGUITY: SVD/PCA returns a principal AXIS (a line), not a directed vector -- the sign
    of each singular vector is arbitrary (numerically, A[:, k] and -A[:, k] are equally valid
    solutions). ViewInvariant.compute_transform() picks one of these axes as "facing forward"
    but has no way to know which end is the actual front of the animal, so the resulting
    canonical orientation can flip 180 degrees essentially at random from sample to sample.

    THE FIX: animals overwhelmingly move in the direction they're facing, so the barycenter's
    net displacement over the sample window is a keypoint-name-agnostic "facing forward" prior.
    The chosen axis is flipped (angle += pi) whenever it points opposite to that net motion --
    but only when the trajectory is "straight enough" to be a reliable signal, measured as
    straightness = ||net displacement|| / (total path length walked), a scale-independent ratio
    in [0, 1] (1 = perfectly straight line, 0 = doubled back to the start) so no per-dataset
    distance threshold tuning is needed. Below min_straightness, the sample is considered too
    close to stationary/wandering and the SVD's natural sign is left as-is -- there's no
    reliable name-agnostic signal in that case either way.
    """
    def __init__(self, min_straightness=0.5, **kwargs):
        super().__init__(**kwargs)
        self.min_straightness = min_straightness

    def __str__(self):
        return 'ViewInvariant_fixed'

    def compute_transform(self, x):
        barycenter, A, index_vect, angle = super().compute_transform(x)

        # Net displacement of the whole-body barycenter over the sample, in the XY plane only --
        # the plane this transform actually rotates in (see the class docstring above).
        per_frame_barycenter = np.nanmean(x[:, :, :2], axis=1)  # (T, 2)
        valid = ~np.any(np.isnan(per_frame_barycenter), axis=1)
        valid_frames = per_frame_barycenter[valid]

        if len(valid_frames) >= 2:
            steps = np.diff(valid_frames, axis=0)
            path_length = np.sum(np.linalg.norm(steps, axis=1))
            net_displacement = valid_frames[-1] - valid_frames[0]
            net_distance = np.linalg.norm(net_displacement)
            straightness = net_distance / path_length if path_length > 1e-9 else 0.0

            if straightness >= self.min_straightness:
                vectx = A[:2, index_vect]
                if np.dot(vectx, net_displacement) < 0:
                    # the chosen axis points opposite to the direction of travel -- flip it.
                    # Equivalent to recomputing angle with -vectx instead of vectx: since
                    # angle = -arctan2(vectx[1], vectx[0]), negating vectx shifts angle by pi
                    # (mod 2*pi), and sin/cos downstream are periodic so no wrapping is needed.
                    angle = angle + np.pi

        return barycenter, A, index_vect, angle


class ViewInvariant_oriented(ViewInvariant):
    """Same SVD-based rotation as ViewInvariant, with the sign of the body axis decided on every
    window, from the pose: the axis is flipped when it points away from the window's own
    rear-to-front vector, sum over keypoints of frontness[k] * (keypoint k - barycenter) at the
    frame the SVD is taken on. frontness (dataset_frontness) says how far in front of the body's
    centre each keypoint sits on average; it is measured once per dataset from the direction of
    travel, which ViewInvariant_fixed applies window by window and so only where the animal walks
    straight (16 to 57% of the windows of the rat datasets)."""
    def __init__(self, frontness, **kwargs):
        super().__init__(**kwargs)
        self.frontness = frontness  # {keypoint name: value}: a dataset can hold several skeletons
        self.skeleton_frontness = {}
        self.window_frontness = None

    def __str__(self):
        return 'ViewInvariant_oriented'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        names = tuple(kwargs['keypoints'])  # of this window's skeleton, from ParentDataset.__getitem__
        if names not in self.skeleton_frontness:
            # a keypoint no straight training window contains says nothing about the front: weight 0
            self.skeleton_frontness[names] = np.array([self.frontness.get(str(name), 0.) for name in names])
        self.window_frontness = self.skeleton_frontness[names]
        return super().__call__(x, *args, x_supp=x_supp, **kwargs)

    def compute_transform(self, x):
        barycenter, A, index_vect, angle = super().compute_transform(x)
        offset = x[self.svd_frame(x), :, :2] - barycenter[:2]                # (keypoints, 2), NaN = missing
        front = np.nansum(self.window_frontness[:, None] * offset, axis=0)
        if np.dot(A[:2, index_vect], front) < 0:
            angle = angle + np.pi  # see ViewInvariant_fixed
        return barycenter, A, index_vect, angle


N_LOCATION_FEATURES = 5


class Location(Transform):
    """Where the animal is in its arena, frame by frame, for the model's location embedding
    (feed_data.transforms.location; AlternSTTransformer.location_proj). Leaves the window untouched and
    stores kwargs['location'], (time, 5):
      - the body centre on each axis, -1 to 1 across the arena (dataset_arena; 0 on the third axis
        of a 2D dataset). The body centre is the mean of the keypoints observed at that frame, so a
        hidden keypoint's position does not leak in; a frame with none takes the window's mean.
      - cos and sin of the direction the body axis points to in the arena. ViewInvariant rotates every
        window onto that axis, so without it the model could not tell which side a wall is on.
        Both 0 when ViewInvariant is off: the window is then still in arena axes.
    Runs right after the holes are drawn, on the coordinates ViewInvariant left (rotated by
    VI_angle about VI_barycenter), which it maps back to the arena."""
    def __init__(self, arena, **kwargs):
        self.low, self.high = arena
        super().__init__(**kwargs)

    def __str__(self):
        return 'Location'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', category=RuntimeWarning)  # frames whose keypoints are all hidden
            centre = np.nanmean(x, axis=1)                                   # (time, D), in the window's frame
        centre = np.where(np.isnan(centre), np.nanmean(centre, axis=0), centre)
        location = np.zeros((x.shape[0], N_LOCATION_FEATURES))
        if 'VI_angle' in kwargs:  # ViewInvariant.apply_transform: x' = R(angle) (x - barycenter)
            angle = kwargs['VI_angle']
            c, s = np.cos(angle), np.sin(angle)
            arena_centre = np.array(centre)
            arena_centre[:, 0] = c * centre[:, 0] + s * centre[:, 1]
            arena_centre[:, 1] = -s * centre[:, 0] + c * centre[:, 1]
            centre = arena_centre + kwargs['VI_barycenter'][:x.shape[2]]
            location[:, 3], location[:, 4] = c, -s                           # R(-angle) applied to the body axis (1, 0)
        location[:, :x.shape[2]] = 2 * (centre - self.low) / (self.high - self.low) - 1
        kwargs['location'] = location
        return x, x_supp, kwargs

    def untransform(self, x, *args, **kwargs):
        return x


class RandomRotation(Transform):
    """Augmentation as in BehaVERT (Shin et al., IJCV 2026, §3.3): rotate the window by a uniform
    random angle about the vertical axis (in the x-y plane, the plane ViewInvariant works in).
    Training windows only (kwargs['split'] ends with 'train'); val and test pass through untouched.
    Rotates about the origin: NormalizeCube, which runs after, recentres the window anyway."""
    def __init__(self, seed=None, **kwargs):
        # See AddMissing_LengthProba.__init__ for what seed=None vs seed=<int> means.
        self.seed = seed
        super().__init__(**kwargs)

    def __str__(self):
        return 'RandomRotation'

    @staticmethod
    def rotate(x, angle):
        c, s = np.cos(angle), np.sin(angle)
        x_prime = np.array(x)
        x_prime[..., 0] = c * x[..., 0] - s * x[..., 1]
        x_prime[..., 1] = s * x[..., 0] + c * x[..., 1]
        return x_prime

    def __call__(self, x, *args, x_supp=(), **kwargs):
        angle = 0.
        if str(kwargs.get('split', '')).endswith('train'):
            # salted (trailing 2) so the draw differs from AddMissing_LengthProba's and Swap2Kp's
            copy = kwargs.get('copy', 0)
            rng = np.random.default_rng([int(self.seed), int(kwargs.get('epoch', 0)), int(kwargs.get('index', 0)), 2]
                                        + ([int(copy)] if copy else [])) \
                if self.seed is not None else np.random.default_rng()
            if rng.random() < self.proba:
                angle = rng.uniform(0, 2 * np.pi)
        kwargs['rot_angle'] = angle  # always set: self.kwargs persists from one sample to the next
        if angle == 0.:
            return x, x_supp, kwargs
        return self.rotate(x, angle), tuple(self.rotate(xx, angle) for xx in x_supp), kwargs

    def untransform(self, x, *args, **kwargs):
        angle = kwargs.get('rot_angle', 0.)
        if torch.is_tensor(angle):
            angle = angle.detach().cpu().numpy()
        angle = np.asarray(angle, dtype=float)
        if not np.any(angle):
            return x
        if x.ndim == 4:  # batch, time, keypoints, 2D or 3D: one angle per window
            angle = angle.reshape(-1, 1, 1)
        return self.rotate(np.asarray(x), -angle)


class TimeStretch(Transform):
    """Augmentation: slow the movement down, as a higher frame rate would. A segment covering a
    fraction of the window, uniform in [min_fraction, 1], starting anywhere, is stretched to the
    window's length by linear interpolation (0.5 = up to twice slower). Speeding up would need frames
    from outside the window. Runs first, so the holes are drawn on the stretched window with their
    usual lengths. Training windows only; windows with missing values in the data are left as they are."""
    def __init__(self, min_fraction, seed=None, **kwargs):
        self.min_fraction = min_fraction
        self.seed = seed
        super().__init__(**kwargs)

    def __str__(self):
        return 'TimeStretch'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        rng = train_rng(self.seed, 5, kwargs)
        if rng is None or np.isnan(x).any():
            return x, x_supp, kwargs
        T = x.shape[0]
        span = rng.uniform(self.min_fraction, 1) * (T - 1)  # in frames, between the first and last one read
        position = rng.uniform(0, T - 1 - span) + np.linspace(0, span, T)
        before = np.minimum(position.astype(int), T - 2)
        weight = (position - before).reshape((T,) + (1,) * (x.ndim - 1))
        return (1 - weight) * x[before] + weight * x[before + 1], x_supp, kwargs

    def untransform(self, x, *args, **kwargs):
        return x


class Arcsinh(Transform):
    """feed_data.transforms.normalizecube_arcsinh: x -> arcsinh(x) right after NormalizeCube, as Chronos-2's
    InstanceNorm(use_arcsinh=True) does after its standardisation. About linear within +-1 (arcsinh(1) = 0.88),
    logarithmic beyond (2 -> 1.44, 8 -> 2.78, 12 -> 3.18): windows where the animal travels far stay moderate but
    distinct, and the map is exactly invertible (sinh). NaN holes stay NaN. Every window, train and test."""
    def __str__(self):
        return 'Arcsinh'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        return np.arcsinh(x), tuple(np.arcsinh(xx) for xx in x_supp), kwargs

    def untransform(self, x, *args, **kwargs):
        return np.sinh(np.asarray(x))


class Mirror(Transform):
    """Augmentation: with probability proba, reflect the window left to right (y -> -y, the axis
    across the body once ViewInvariant has put the body axis on x). Keypoints keep their rows: the
    result is the mirror-image animal. Training windows only."""
    def __init__(self, seed=None, **kwargs):
        self.seed = seed
        super().__init__(**kwargs)

    def __str__(self):
        return 'Mirror'

    @staticmethod
    def reflect(x):
        x_prime = np.array(x)
        x_prime[..., 1] = -x_prime[..., 1]
        return x_prime

    def __call__(self, x, *args, x_supp=(), **kwargs):
        rng = train_rng(self.seed, 6, kwargs)
        kwargs['mirrored'] = rng is not None and rng.random() < self.proba  # always set: self.kwargs persists
        if not kwargs['mirrored']:
            return x, x_supp, kwargs
        return self.reflect(x), tuple(self.reflect(xx) for xx in x_supp), kwargs

    def untransform(self, x, *args, **kwargs):
        mirrored = kwargs.get('mirrored', False)
        if torch.is_tensor(mirrored):
            mirrored = mirrored.detach().cpu().numpy()
        sign = np.where(np.asarray(mirrored, dtype=bool), -1., 1.)
        if x.ndim == 4:  # batch, time, keypoints, 2D or 3D: one flag per window
            sign = sign.reshape(-1, 1, 1)
        x_prime = np.array(x)
        x_prime[..., 1] = sign * x_prime[..., 1]
        return x_prime


class ScaleJitter(Transform):
    """Augmentation: multiply the window by a factor drawn log-uniformly in
    [1 / (1 + max_change), 1 + max_change], as a smaller or larger animal would give. Runs after
    NormalizeCube, which centres the window. Training windows only."""
    def __init__(self, max_change, seed=None, **kwargs):
        self.max_change = max_change
        self.seed = seed
        super().__init__(**kwargs)

    def __str__(self):
        return 'ScaleJitter'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        rng = train_rng(self.seed, 7, kwargs)
        limit = np.log1p(self.max_change)
        factor = 1. if rng is None else float(np.exp(rng.uniform(-limit, limit)))
        kwargs['scale_factor'] = factor  # always set: self.kwargs persists from one sample to the next
        if factor == 1.:
            return x, x_supp, kwargs
        return x * factor, tuple(xx * factor for xx in x_supp), kwargs

    def untransform(self, x, *args, **kwargs):
        factor = kwargs.get('scale_factor', 1.)
        if torch.is_tensor(factor):
            factor = factor.detach().cpu().numpy()
        factor = np.asarray(factor, dtype=float)
        if x.ndim == 4:  # batch, time, keypoints, 2D or 3D: one factor per window
            factor = factor.reshape(-1, 1, 1, 1)
        return np.asarray(x) / factor


class Jitter(Transform):
    """Augmentation: Gaussian noise of standard deviation sigma on every coordinate the model is given,
    independent across frames, keypoints and axes. The target (x_supp) stays clean, so the model
    learns to impute from noisy tracking. Runs after NormalizeCube: sigma is in its units (the cube
    is 2 wide), last of all so the noise is not rescaled. Only a window_proba share of the training
    windows is jittered (1 = all). Training windows only."""
    def __init__(self, sigma, window_proba=1., seed=None, **kwargs):
        self.sigma = sigma
        self.window_proba = window_proba
        self.seed = seed
        super().__init__(**kwargs)

    def __str__(self):
        return 'Jitter'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        rng = train_rng(self.seed, 3, kwargs)
        if rng is None or (self.window_proba < 1 and rng.random() >= self.window_proba):
            return x, x_supp, kwargs
        return x + rng.normal(0, self.sigma, x.shape), x_supp, kwargs

    def untransform(self, x, *args, **kwargs):
        return x


class DropKeypoints(Transform):
    """Augmentation: each keypoint without a hole is left out of a training window with probability
    proba, so the model sees skeletons of varying composition. Only decides which keypoints stay
    (kwargs['keep_keypoints'], None = all): ParentDataset.__getitem__ removes the others once every
    transform has run, so the holes and the window's normalisation are those of the full skeleton.
    Keypoints with a hole always stay: they are what the loss is computed on. Only a window_proba
    share of the training windows loses keypoints (1 = all); the others keep the full skeleton."""
    def __init__(self, window_proba=1., seed=None, **kwargs):
        self.window_proba = window_proba
        self.seed = seed
        super().__init__(**kwargs)

    def __str__(self):
        return 'DropKeypoints'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        kwargs['keep_keypoints'] = None  # always set: self.kwargs persists from one sample to the next
        rng = train_rng(self.seed, 4, kwargs)
        if rng is not None and (self.window_proba >= 1 or rng.random() < self.window_proba):
            has_hole = np.isnan(x).any(axis=(0, 2))
            keep = has_hole | (rng.random(x.shape[1]) >= self.proba)
            if not keep.any():  # a window without holes whose keypoints were all drawn
                keep[rng.integers(x.shape[1])] = True
            if not keep.all():
                kwargs['keep_keypoints'] = keep
        return x, x_supp, kwargs

    def untransform(self, x, *args, **kwargs):
        return x


class SubsetKeypoints(Transform):
    """Test option (evaluate.keep_keypoints): each window keeps only n of its keypoints, as if the dataset had a
    smaller skeleton. Runs right after AddMissing and REMOVES the other keypoints from x and the ground truth, so the
    normalisation and every later transform see only the kept ones (unlike DropKeypoints, which removes them at the
    end). Keypoints with a hole are always kept; the others are drawn at random per window, seeded by (seed, window
    index), so every model is scored on the same subsets. kwargs['subset_keypoints']: the kept keypoints (bool over
    the original ones), for ParentDataset to subset the observed mask and the keypoint names; None = all kept."""
    def __init__(self, n_keep, seed=None, **kwargs):
        self.n_keep = int(n_keep)
        self.seed = seed
        super().__init__(**kwargs)

    def __str__(self):
        return 'SubsetKeypoints'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        kwargs['subset_keypoints'] = None  # always set: self.kwargs persists from one sample to the next
        n_kp = x.shape[1]
        if self.n_keep >= n_kp:
            return x, x_supp, kwargs
        keep = np.isnan(x).any(axis=(0, 2)) & ~np.isnan(x_supp[0]).all(axis=(0, 2))   # keypoints with a hole
        rng = np.random.default_rng([int(self.seed or 0), int(kwargs.get('index', 0)), 6])
        others = rng.permutation(np.flatnonzero(~keep))
        keep[others[:max(self.n_keep - int(keep.sum()), 0)]] = True
        kwargs['subset_keypoints'] = keep
        kwargs['keypoints'] = [k for k, kept in zip(kwargs['keypoints'], keep) if kept]
        return x[:, keep], tuple(xx[:, keep] for xx in x_supp), kwargs

    def untransform(self, x, *args, **kwargs):
        return x


class GlobalScale(Transform):
    """normalizecube=global: no centring, no per-window or per-dataset scale, every coordinate of every
    dataset divided by the same GLOBAL_SCALE. Only brings the numbers to the range the network is
    trained in, so that position, size and orientation stay as recorded."""
    def __str__(self):
        return 'Global_Scale'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        return x / GLOBAL_SCALE, tuple(xx / GLOBAL_SCALE for xx in x_supp), kwargs

    def untransform(self, x, *args, **kwargs):
        return x * GLOBAL_SCALE


class NormalizeCube(Transform):
    """
    See: https://github.com/shlizee/Predict-Cluster/blob/master/ucla_demo.ipynb
    normalize_ucla_data function

    Normalization per sample, outputs between -1 and 1
    for the 3 axes.

    amplitude=None: each window is divided by its own largest extent (cancels the animal's size
    and how much it moves). amplitude=<float>: every window of the dataset is divided by that one
    number (dataset_cube_amplitude), so windows keep their relative size; the centring is unchanged.
    """
    def __init__(self, amplitude=None, statistic='minmax', local_seconds=1.0, **kwargs):
        # statistic='local' (local_window_box): the centre follows the animal frame by frame (the box of the
        # local_seconds around each frame), one scale per window; needs the window's frame rate (kwargs['frame_rate'])
        # and stores the per-frame centre and the scale as kwargs['nc_offset'] (T, D) and kwargs['nc_amplitude'].
        self.amplitude = amplitude
        self.statistic = statistic
        self.local_seconds = float(local_seconds)
        super().__init__(**kwargs)

    def __str__(self):
        return 'Normalize_Cube'

    def window_amplitude(self, extent):
        """extent: (..., D) max - min per axis -> the divisor, (...) or the dataset's scalar."""
        return np.max(extent, axis=-1) if self.amplitude is None else self.amplitude

    def scale(self, x, **kwargs):
        """The divisor __call__ will use for window x (NaN = missing): 0 or NaN when what is visible has no extent."""
        if self.statistic == 'local':
            frame_rate = float(kwargs.get('frame_rate') or 0)
            if frame_rate <= 0:
                raise ValueError('normalizecube_stat=local needs the window frame rate (dataset FREQ)')
            return local_window_box(np.asarray(x, dtype=float), int(round(self.local_seconds * frame_rate)))[1]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            min_, max_ = window_box(np.asarray(x, dtype=float), self.statistic)
        return float(self.window_amplitude(max_ - min_))

    def __call__(self, x, *args, x_supp=(), **kwargs):
        """Compute the transform"""
        # x of shape (time points, keypoints,  3)
        if self.statistic == 'local':
            frame_rate = float(kwargs.get('frame_rate') or 0)
            if frame_rate <= 0:
                raise ValueError('normalizecube_stat=local needs the window frame rate (dataset FREQ)')
            offset, amplitude = local_window_box(x, int(round(self.local_seconds * frame_rate)))
            kwargs['nc_offset'], kwargs['nc_amplitude'] = offset, amplitude
            kwargs['min_sample'], kwargs['max_sample'] = window_box(x, 'minmax')   # informational only
            x_prime = 2 * (x - offset[:, None, :]) / amplitude
            x_supp_prime = tuple(2 * (xx - offset[:, None, :]) / amplitude for xx in x_supp)
            return x_prime, x_supp_prime, kwargs
        min_, max_ = window_box(x, self.statistic)  # each of shape 3 (for the x, y, and z axes)
        amplitude = self.window_amplitude(max_ - min_)  # same for every axis
        kwargs['min_sample'] = min_
        kwargs['max_sample'] = max_
        if np.any(np.isnan(min_)) or np.any(np.isnan(max_)):
            print(f'[Problem in NormalizeCube] {min_}, {max_}, {x}')

        """Apply the transform"""
        x_prime = 2 * (x - ((max_ + min_) / 2)) / amplitude  # normalizes between -1 and 1

        x_supp_prime = []
        for xx in x_supp:
            yy = 2 * (xx - ((max_ + min_) / 2)) / amplitude  # normalizes between -1 and 1
            x_supp_prime.append(yy)

        return x_prime, tuple(x_supp_prime), kwargs

    def untransform(self, x, *args, **kwargs):
        if self.statistic == 'local':
            offset, amplitude = (np.asarray(v.detach().cpu().numpy() if torch.is_tensor(v) else v, dtype=np.float64)
                                 for v in (kwargs['nc_offset'], kwargs['nc_amplitude']))
            if len(x.shape) == 3:      # (T, K, D), offset (T, D), amplitude scalar
                return amplitude.reshape(()) / 2 * x + offset[:, None, :]
            if len(x.shape) == 4:      # (B, T, K, D), offset (B, T, D), amplitude (B,)
                return amplitude.reshape(-1, 1, 1, 1) / 2 * x + offset[:, :, None, :]
            raise ValueError
        if torch.is_tensor(kwargs['min_sample']):
            min_sample = kwargs['min_sample'].detach().cpu().numpy()
            max_sample = kwargs['max_sample'].detach().cpu().numpy()
        else:
            min_sample = kwargs['min_sample']
            max_sample = kwargs['max_sample']

        if len(x.shape) == 3:  # time, keypoints, 3D or 2D

            min_tiled = np.tile(np.tile(min_sample, x.shape[1]), x.shape[0]).reshape(x.shape)
            max_tiled = np.tile(np.tile(max_sample, x.shape[1]), x.shape[0]).reshape(x.shape)

            amplitude = self.window_amplitude(max_sample - min_sample)  # scalar

        elif len(x.shape) == 4:
            # x shape: batch, time, keypoints, 2D or 3D
            # min_sample shape: batch, 2D or 3D
            min_tiled = np.array([np.tile(np.tile(m,  x.shape[2]), x.shape[1]) for m in min_sample]).reshape(x.shape)
            max_tiled = np.array([np.tile(np.tile(m,  x.shape[2]), x.shape[1]) for m in max_sample]).reshape(x.shape)

            amplitude = np.broadcast_to(np.reshape(self.window_amplitude(max_sample - min_sample), (-1, 1, 1, 1)),
                                        x.shape)
        else:
            raise ValueError

        # same for every axis
        reconstructed = amplitude / 2 * x + (max_tiled + min_tiled) / 2

        return reconstructed

class Normalize(Transform):
    """
    See: https://github.com/shlizee/Predict-Cluster/blob/master/ucla_demo.ipynb
    normalize_ucla_data function

    Normalization per sample, outputs between -1 and 1
    for the 3 axes.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return 'Normalize'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        """Compute the transform"""
        # x of shape (time points, keypoints,  3)
        max_ = np.nanmax(x, axis=(0, 1))  # should be of shape 3 (for the x, y, and z axes)
        min_ = np.nanmin(x, axis=(0, 1))  # same
        kwargs['min_sample'] = min_
        kwargs['max_sample'] = max_
        if np.any(np.isnan(min_)) or np.any(np.isnan(max_)):
            print(f'[Problem in Normalize] {min_}, {max_}, {x}')

        """Apply the transform"""
        x_prime = 2 * (x - min_) / (max_ - min_) - 1  # normalizes between -1 and 1
        x_supp_prime = []
        for xx in x_supp:
            yy = 2 * (xx - min_) / (max_ - min_) - 1  # normalizes between -1 and 1
            x_supp_prime.append(yy)

        return x_prime, tuple(x_supp_prime), kwargs

    def untransform(self, x, *args, **kwargs):
        if torch.is_tensor(kwargs['min_sample']):
            min_sample = kwargs['min_sample'].detach().cpu().numpy()
            max_sample = kwargs['max_sample'].detach().cpu().numpy()
        else:
            min_sample = kwargs['min_sample']
            max_sample = kwargs['max_sample']

        if len(x.shape) == 3:  # time, keypoints, 3D or 2D

            min_tiled = np.tile(np.tile(min_sample, x.shape[1]), x.shape[0]).reshape(x.shape)
            max_tiled = np.tile(np.tile(max_sample, x.shape[1]), x.shape[0]).reshape(x.shape)

        elif len(x.shape) == 4:  # batch, time, keypoints, 2D or 3D
            min_tiled = np.tile(np.tile(min_sample, x.shape[2]), x.shape[1]).reshape(x.shape)
            max_tiled = np.tile(np.tile(max_sample, x.shape[2]), x.shape[1]).reshape(x.shape)
        else:
            raise ValueError

        reconstructed = min_tiled + (max_tiled - min_tiled) * (1 + x) / 2

        return reconstructed


class Swap2Kp(Transform):
    """
    The idea is to swap 2 keypoints randomly for a random time, to train/test DISK to be robust to swaps.
    For now all the probability distributions are uniform over keypoint pairs, and start + length
    """
    def __init__(self, seed=None, **kwargs):
        # See AddMissing_LengthProba.__init__ for what seed=None vs seed=<int> means.
        self.seed = seed
        super().__init__(**kwargs)

    def __str__(self):
        return 'Swap_2_keypoints'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        """Compute the transform
        :args x: the input sample
        :kwargs x_supp: the corresponding ground truth that could also be changed. Here it will not be changed,
                        as swapping is corrupting the data
        """
        epoch = kwargs.get('epoch', 0)
        index = kwargs.get('index', 0)
        # Salted (trailing 1) so this draw doesn't reuse the exact sequence AddMissing_LengthProba
        # drew for the same (epoch, index) when both seeds happen to match.
        copy = kwargs.get('copy', 0)  # see AddMissing_LengthProba.__call__
        rng = np.random.default_rng([int(self.seed), int(epoch), int(index), 1] + ([int(copy)] if copy else [])) \
            if self.seed is not None else np.random.default_rng()

        if rng.random() >= self.proba:
            kwargs.pop('swap_kp', None)
            kwargs.pop('swap_length', None)
            kwargs.pop('swap_start_index', None)
            kwargs.pop('swap_gt', None)
            return x, x_supp, kwargs

        # x of shape (time points, keypoints,  3)
        rd_kps = rng.choice(a=x.shape[1],
                                 size=2,
                                 replace=False)  # returns a 1D-array
        length = rng.choice(a=np.arange(1, x.shape[0]),
                                 size=1,
                                 replace=False)[0]  # returns an int
        start_index = rng.choice(a=x.shape[0] - length,
                                 size=1,
                                 replace=False)[0]  # returns an int
        kwargs['swap_kp'] = rd_kps
        kwargs['swap_length'] = length
        kwargs['swap_start_index'] = start_index

        """Apply the transform"""
        x_prime = np.array(x)
        x_prime[start_index: start_index + length, rd_kps[0]] = np.array(x[start_index: start_index + length, rd_kps[1]])
        x_prime[start_index: start_index + length, rd_kps[1]] = np.array(x[start_index: start_index + length, rd_kps[0]])

        if len(x_supp) > 1:
            raise Warning('[TRANSFORMS][]SWAP2KP] x_supp is longer than expected')
        elif len(x_supp) > 0:
            x_supp_prime = [x_supp[0]]
            yy = np.array(x_supp[0])
            yy[start_index: start_index + length, rd_kps[0]] = np.array(x_supp[0][start_index: start_index + length, rd_kps[1]])
            yy[start_index: start_index + length, rd_kps[1]] = np.array(x_supp[0][start_index: start_index + length, rd_kps[0]])
            x_supp_prime.append(yy)
        else:
            x_supp_prime = []

        return x_prime, tuple(x_supp_prime), kwargs

    def untransform(self, x, *args, **kwargs):
        if 'swap_kp' in kwargs:
            rd_kps = kwargs['swap_kp']
            length = kwargs['swap_length']
            start_index = kwargs['swap_start_index']

            # swap again, symmetrical
            reconstructed = np.array(x)
            reconstructed[start_index: start_index + length, rd_kps[0]] = x[start_index: start_index + length, rd_kps[1]]
            reconstructed[start_index: start_index + length, rd_kps[1]] = x[start_index: start_index + length, rd_kps[0]]

            return reconstructed

        return x



class AddMissing_LengthProba(Transform):
    """Artificial holes drawn from a dataset's real missingness statistics: per-keypoint probability of
    being missing (init_proba_df) and gap-length distribution (length_proba_df). x gets NaN in the holes,
    x_supp keeps the ground truth; the loss is computed on these holes.

    A transform (not a dataset step) because it must run before every normalisation, so the hidden values
    never leak into the centring and scale, and because each sample gets new holes at each epoch (or
    fixed ones under seed). init_transforms places it accordingly.
    With holes_on_real_gaps, windows with real missing values also get holes; see __call__ for the
    acceptance rules (a hole on an observed value, something left visible, a positive NormalizeCube scale).
    """

    def __init__(self, length_proba_df, list_keypoints, init_proba_df, indep_keypoints=True,
                 proba_n_missing=None, n_distinct_missing=None, pad=(0, 0), seed=None,
                 whole_frame_proba=0., whole_frame_length=(4, 12), whole_frame_train_only=True,
                 holes_on_real_gaps=False, **kwargs):
        # whole_frame_proba: in TRAINING windows only, the probability of one extra gap where every keypoint is
        # missing at once (a full tracking dropout, as MICE's span masking), of a length uniform in
        # whole_frame_length (frames, both ends included). 0 = off.
        self.whole_frame_proba = float(whole_frame_proba)
        self.whole_frame_length = tuple(int(v) for v in whole_frame_length)
        self.whole_frame_train_only = bool(whole_frame_train_only)
        # holes_on_real_gaps: add the holes even when the window already has real missing values (time_aug
        # real_gaps); False keeps the old rule (a window with any NaN gets no holes). A hole falling on a real gap
        # adds nothing (no ground truth there: the loss skips it, ParentDataset's target_mask).
        self.holes_on_real_gaps = bool(holes_on_real_gaps)   # False: also val/test windows (evaluate.whole_frame_proba)
        # seed=None (default): draw from the process-global RNG, same as before this option
        # existed -- every epoch/worker/n_cpus combination gets a different, uncontrolled draw.
        # seed=<int>: holes become a pure function of (seed, epoch, sample index), so they no
        # longer depend on worker count, batch size, or how many DataLoader iterators were
        # created before this one. See __call__ for how epoch/index reach here.
        self.seed = seed

        # --- Clean & Standardize DataFrames loaded from H5 or CSV ---
        self.length_proba_df = length_proba_df.copy()
        self.length_proba_df['length'] = self.length_proba_df['length'].astype('int')
        self.length_proba_df['keypoint'] = self.length_proba_df['keypoint'].astype('str')
        self.length_proba_df['proba'] = self.length_proba_df['proba'].astype('float')

        self.init_proba_df = init_proba_df.copy()
        self.init_proba_df['keypoint'] = self.init_proba_df['keypoint'].astype('str')
        self.init_proba_df['proba'] = self.init_proba_df['proba'].astype('float')
        # ------------------------------------------------------------

        self.list_keypoints = list_keypoints
        self.pad_before = max(int(pad[0]), 0)
        self.pad_after = max(int(pad[1]), 0)
        self.proba_n_missing = proba_n_missing
        self.indep_keypoints = indep_keypoints
        self.n_distinct_missing = n_distinct_missing
        self.cumsum_proba_n_missing = np.cumsum(self.proba_n_missing) if self.proba_n_missing is not None else None

        super().__init__(**kwargs)

    def __call__(self, x, *args, x_supp=(), **kwargs):
        if not self.holes_on_real_gaps:
            return self._draw(x, *args, x_supp=x_supp, **kwargs)
        # With real gaps a draw can put every hole on values that are already missing (no ground truth, nothing
        # to score): draw again (a new key per attempt) until a hole lands on an observed value; after 20 tries,
        # hide one observed value at random so the window always has something to impute.
        x_arr = np.asarray(x)
        observed = ~np.isnan(x_arr).any(axis=-1)
        # pad counted from each keypoint's own observed frames, not from the window edges: its first pad[0] and last
        # pad[1] observed frames are never holes. A keypoint coming back after a real gap keeps a visible frame, so no
        # hole is ever blind (a keypoint with data in the window always keeps one frame). Without real gaps the first
        # observed frame is frame 0, which the window pad already protects: same holes as before.
        protected = np.zeros_like(observed)
        for k in range(observed.shape[1]):
            frames = np.flatnonzero(observed[:, k])
            protected[frames[:self.pad_before], k] = True
            if self.pad_after:
                protected[frames[-self.pad_after:], k] = True
        for attempt in range(20):
            x_with_holes, x_supp_out, kw = self._draw(x, *args, x_supp=x_supp, hole_attempt=attempt, **kwargs)
            x_with_holes[protected] = x_arr[protected]
            missing = np.isnan(x_with_holes).any(axis=-1)
            # accepted: something to score (a hole on an observed value) AND enough left visible to normalise the
            # window: the holes must not leave the normalisation a zero or undefined scale (one visible point, or
            # visible points that all sit alone in their 1 s boxes), which would turn every target into inf
            if (missing & observed).any() and (~missing).any() and self._has_scale(x_with_holes, **kwargs):
                return x_with_holes, x_supp_out, kw
        x_with_holes = np.array(x, dtype=np.float32)   # fallback: one hidden observed value, the rest kept
        candidates = np.argwhere(observed & ~protected)
        if len(candidates):
            rng = np.random.default_rng([int(self.seed or 0), int(kwargs.get('epoch', 0)), int(kwargs.get('index', 0)), 5])
            t, k = candidates[rng.integers(len(candidates))]
            x_with_holes[t, k] = np.nan
        return x_with_holes, x_supp_out, kw

    def _has_scale(self, x_with_holes, **kwargs):
        """True if the window normalisation that follows (scale_of: NormalizeCube.scale, set by init_transforms) gets a
        positive scale from the values left visible; True when there is no per-window normalisation."""
        if getattr(self, 'scale_of', None) is None:
            return True
        scale = self.scale_of(np.asarray(x_with_holes, dtype=float)[..., :3], **kwargs)
        return bool(np.isfinite(scale) and scale > 0)

    def _draw(self, x, *args, x_supp=(), hole_attempt=0, **kwargs):
        # x of shape (time points, keypoints, 3 or 4)
        verbose_sample = kwargs.get('verbose_sample', False)
        x_with_holes = np.array(x, dtype=np.float32)

        # Get actual number of keypoints in current sequence
        actual_num_kps = x_with_holes.shape[1]

        # A local Generator instead of the global np.random state. When self.seed is set, the
        # key is (seed, epoch, sample index): 'epoch' is the phase-relative epoch a caller sets
        # on the dataset (0 at the start of *this* training run, whether that's from scratch or
        # right after a checkpoint load -- see ParentDataset.set_epoch), and 'index' arrives via
        # kwargs (ParentDataset.__getitem__). That makes the draw depend only on what sample is
        # being asked for and how far into this run's training it is, not on n_cpus, batch_size,
        # or how many other DataLoader iterators happened to run first. seed=None keeps today's
        # behaviour: a fresh, uncontrolled draw every call.
        epoch = kwargs.get('epoch', 0)
        index = kwargs.get('index', 0)
        # copy > 0: a window read again with its own holes (HoleCopiesDataset,
        # training.sampling.train_hole_copies / val_hole_copies); copy 0 keeps the key every run has always used.
        copy = kwargs.get('copy', 0)
        rng = np.random.default_rng([int(self.seed), int(epoch), int(index)] + ([2, int(copy)] if copy else [])
                                    + ([3, int(hole_attempt)] if hole_attempt else [])) \
            if self.seed is not None else np.random.default_rng()

        if not self.holes_on_real_gaps and np.max(np.sum(np.any(np.isnan(x_with_holes), axis=2), axis=1)) > 0:
            if self.verbose == 2 or verbose_sample:
                print('[AddMissing Transform] There is already a missing keypoint in the sequence. Not adding more')
        else:
            missing_values_placeholder = np.nan
            if self.proba_n_missing is None:
                n_missing = 1
            else:
                n_missing = np.where(rng.random() <= self.cumsum_proba_n_missing)[0][0] + 1

            if not self.indep_keypoints:
                buffer = int(self.pad_before)
                while buffer < x.shape[0] - self.pad_after:
                    rd_kp = rng.choice(a=self.init_proba_df['keypoint'],
                                       size=1,
                                       p=self.init_proba_df['proba'].values,
                                       replace=False)[0]

                    length_df = self.length_proba_df.loc[self.length_proba_df['keypoint'] == rd_kp, :]
                    if len(length_df) == 0:
                        break
                    length_input = length_df.sample(n=1, weights='proba', random_state=rng)['length'].values[0]
                    length_input = min(length_input, x.shape[0] - buffer - self.pad_after)

                    non_missing_df = self.length_proba_df.loc[self.length_proba_df['keypoint'] == 'non_missing', :]
                    inter_lengths_sample = non_missing_df.sample(n=1, weights='proba', random_state=rng)['length'].values[0] if len(non_missing_df) > 0 else 0

                    inter_lengths = np.fmin(inter_lengths_sample, x.shape[0] - self.pad_after - length_input - buffer)

                    start_missing = buffer + inter_lengths
                    end_missing = start_missing + length_input
                    buffer = end_missing

                    for missing_kp_index in rd_kp.split(' '):
                        if missing_kp_index in self.list_keypoints:
                            idx = self.list_keypoints.index(missing_kp_index)
                            # Safe clamp to current bounds
                            if idx >= actual_num_kps:
                                idx = int(rng.integers(0, actual_num_kps))
                            x_with_holes[start_missing: end_missing, idx, :] = missing_values_placeholder

            else:
                if self.n_distinct_missing is None:
                    # original behavior
                    buffer = self.pad_before
                    while buffer < x.shape[0] - self.pad_after:
                        rd_kp = rng.choice(a=self.init_proba_df['keypoint'],
                                           size=n_missing,
                                           p=self.init_proba_df['proba'].values,
                                           replace=False)

                        length_df = self.length_proba_df.groupby('keypoint').sample(n=1, weights='proba', random_state=rng)
                        valid_lengths = length_df.loc[length_df['keypoint'].isin(rd_kp), 'length'].values
                        if len(valid_lengths) == 0:
                            break
                        length_input = rng.choice(valid_lengths, 1)[0]
                        lengths = np.fmin(length_input, x.shape[0] - buffer - self.pad_after)

                        non_missing_df = length_df.loc[length_df['keypoint'] == 'non_missing', 'length'].values
                        inter_lengths_sample = non_missing_df[0] if len(non_missing_df) > 0 else 0

                        inter_lengths = np.fmin(inter_lengths_sample, x.shape[0] - self.pad_after - buffer - lengths)

                        start_missing = buffer + inter_lengths
                        end_missing = start_missing + lengths
                        buffer = int(end_missing)

                        if isinstance(rd_kp, (np.ndarray, list)):
                            rd_kp = str(rd_kp[0])
                        else:
                            rd_kp = str(rd_kp)

                        if rd_kp in self.list_keypoints:
                            index_rd_kp = self.list_keypoints.index(rd_kp)
                        else:
                            index_rd_kp = int(rng.integers(0, actual_num_kps))

                        # Safe clamp to current bounds
                        if index_rd_kp >= actual_num_kps:
                            index_rd_kp = int(rng.integers(0, actual_num_kps))

                        x_with_holes[start_missing:end_missing, index_rd_kp, :] = missing_values_placeholder
                else:
                    # new behavior - pre-select n_distinct_missing keypoints
                    n_distinct = len(self.list_keypoints) if self.n_distinct_missing == 'all' else int(self.n_distinct_missing)
                    init_proba_kp = self.init_proba_df.loc[self.init_proba_df['keypoint'] != 'non_missing']

                    if len(init_proba_kp) > 0:
                        selected_kps = rng.choice(
                            a=init_proba_kp['keypoint'].values,
                            size=min(n_distinct, len(init_proba_kp)),
                            p=init_proba_kp['proba'].values / init_proba_kp['proba'].values.sum(),
                            replace=False
                        )
                        for kp in selected_kps:
                            buffer = self.pad_before
                            while buffer < x.shape[0] - self.pad_after:
                                length_df = self.length_proba_df.loc[self.length_proba_df['keypoint'] == kp]
                                if len(length_df) == 0:
                                    break
                                length_input = length_df.sample(n=1, weights='proba', random_state=rng)['length'].values[0]
                                lengths = np.fmin(length_input, x.shape[0] - buffer - self.pad_after)

                                non_missing_df = self.length_proba_df.loc[self.length_proba_df['keypoint'] == 'non_missing']
                                inter_lengths_sample = non_missing_df.sample(n=1, weights='proba', random_state=rng)['length'].values[0] if len(non_missing_df) > 0 else 0

                                inter_lengths = np.fmin(inter_lengths_sample, x.shape[0] - self.pad_after - buffer - lengths)

                                start_missing = buffer + inter_lengths
                                end_missing = start_missing + lengths
                                buffer = int(end_missing)

                                if kp in self.list_keypoints:
                                    idx = self.list_keypoints.index(kp)
                                else:
                                    idx = int(rng.integers(0, actual_num_kps))

                                # Safe clamp to current bounds
                                if idx >= actual_num_kps:
                                    idx = int(rng.integers(0, actual_num_kps))

                                x_with_holes[start_missing:end_missing, idx, :] = missing_values_placeholder

            if self.whole_frame_proba > 0 \
                    and (not self.whole_frame_train_only or str(kwargs.get('split', '')).endswith('train')) \
                    and rng.random() < self.whole_frame_proba:
                low, high = self.whole_frame_length
                room = x.shape[0] - self.pad_before - self.pad_after
                length = min(int(rng.integers(low, high + 1)), room)
                if length > 0:
                    start = self.pad_before + int(rng.integers(0, room - length + 1))
                    x_with_holes[start:start + length] = missing_values_placeholder

            if self.verbose == 2 or verbose_sample:
                print("nb of missing kp:", np.sum(np.sum(np.any(np.isnan(x_with_holes), axis=2), axis=0) > 0))
            v = np.sum(np.isnan(x_with_holes[..., 0]))
            if v == 0 and (self.verbose == 2 or verbose_sample):
                print("nb of missing values:", v)

        return x_with_holes, x_supp, kwargs


def transform_x(x, transformations, **kwargs):
    '''

    :param x: can have nan in the places where coordinates is missing
    :param transformations:
    :param kwargs:
    :return:
    '''
    x_supp = ()

    for t in transformations:
        if isinstance(t, AddMissing_LengthProba) and len(x_supp) == 0:
            x_supp = (np.copy(x),)  # the supp sample is the one without holes, but other reflection, normalization, ...
            # will be computed on x and applied both on x_gt and x
            x, x_supp, kwargs = t(x, x_supp=x_supp, **kwargs)  # the main sample is the one with holes
            # in the case, where no hole is added, x is original x, and x_gt is None
        elif isinstance(t, Swap2Kp):
            x, x_supp, kwargs = t(x, x_supp=x_supp, **kwargs)
        else:
            x, x_supp, kwargs = t(x, x_supp=x_supp, **kwargs)

    return x, x_supp, kwargs


def reconstruct_before_normalization(data, data_dict, transforms):

    for transform in transforms[::-1]:
        if isinstance(transform, AddMissing_LengthProba):
            continue
        data = transform.untransform(data, **data_dict)
    return data