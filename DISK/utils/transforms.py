import numpy as np
import plotly.graph_objects as go
import os
import pandas as pd
import torch
import logging

from DISK.utils.coordinates_utils import create_skeleton_plot, compute_svd


VIEW_INVARIANT_MODES = ('none', 'plain', 'fixed')


def view_invariant_mode(value):
    """feed_data.transforms.viewinvariant -> 'none' | 'plain' | 'fixed'.
    Booleans are the original form of the flag: true = 'plain', false = 'none'."""
    if isinstance(value, bool) or value is None:
        return 'plain' if value else 'none'
    if value not in VIEW_INVARIANT_MODES:
        raise ValueError(f"feed_data.transforms.viewinvariant must be one of {VIEW_INVARIANT_MODES} "
                         f"(or true/false), got {value!r}")
    return value


def init_transforms(_cfg, keypoints, divider, length_input_seq, basedir, outputdir, 
                    dataset_name=None, add_missing=True,
                    init_proba_df=None, length_proba_df=None): 
    transforms = []
    vi_mode = view_invariant_mode(_cfg.feed_data.transforms.viewinvariant)
    if vi_mode != 'none':
        vi_class = ViewInvariant_fixed if vi_mode == 'fixed' else ViewInvariant
        transforms.append(vi_class(proba=1, divider=divider, verbose=0,
                                   index_frame=int(length_input_seq / 2),
                                   outputdir=outputdir))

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
                verbose=0, proba=1, outputdir=outputdir
            )
            transforms.append(addmissing_transform)

    rotation = _cfg.feed_data.transforms.get('rotation', 0)
    if rotation:
        if vi_mode != 'none':
            raise ValueError("feed_data.transforms.rotation needs viewinvariant=none: "
                             "ViewInvariant rotates every window back onto its body axis")
        transforms.append(RandomRotation(proba=rotation, divider=divider, verbose=0, outputdir=outputdir,
                                         seed=_cfg.feed_data.transforms.add_missing.get('seed', None)))

    if _cfg.feed_data.transforms.normalize:
        transforms.append(Normalize(proba=1, divider=divider, verbose=0, outputdir=outputdir))
    if _cfg.feed_data.transforms.normalizecube:
        transforms.append(NormalizeCube(proba=1, divider=divider, verbose=0, outputdir=outputdir))
    if 'swap' in _cfg.feed_data.transforms.keys() and _cfg.feed_data.transforms.swap > 0:
        swap_seed = _cfg.feed_data.transforms.add_missing.get('seed', None)
        transforms.append(Swap2Kp(proba=_cfg.feed_data.transforms.swap, divider=divider, verbose=0,
                                  outputdir=outputdir, seed=swap_seed))

    return transforms, proba_n_missing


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
        self.index_frame = kwargs['index_frame']
        
    def __str__(self):
        return 'ViewInvariant'

    def compute_transform(self, x):
        """Compute the transform"""
        # indices_for_barycenter = np.arange(0, 6, dtype=int) # back, coord, & hips # changed 2022-07-07
        # x is of shape (timepoints, n_keypoints , 3)
        if x.shape[0] <= self.index_frame:
            idx = x.shape[0] - 1
        else:
            idx = self.index_frame
        points = x[idx, :, :]
        mask_na_points = np.any(np.isnan(points), axis=1)
        if np.all(mask_na_points):
            idces = np.where(np.sum(np.isnan(x), axis=(1, 2)) == 0)[0]
            idx = idces[np.argmin(np.abs(idces - self.index_frame))]
            points = x[idx, :, :]
            mask_na_points = np.any(np.isnan(points), axis=1)
        points = points[~mask_na_points]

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
        a = create_skeleton_plot(x[self.index_frame], kwargs['skeleton_graph'], color='darkblue', name='Original')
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

        a1 = create_skeleton_plot(x_prime[self.index_frame, :].reshape(-1, self.divider), kwargs['skeleton_graph'],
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
    identities (unlike transforms_fixed_VI.py's ViewInvariant, which hardcodes which keypoint
    is at the front/back via front_idx/post_idx).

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


class NormalizeCube(Transform):
    """
    See: https://github.com/shlizee/Predict-Cluster/blob/master/ucla_demo.ipynb
    normalize_ucla_data function

    Normalization per sample, outputs between -1 and 1
    for the 3 axes.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return 'Normalize_Cube'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        """Compute the transform"""
        # x of shape (time points, keypoints,  3)
        max_ = np.nanmax(x, axis=(0, 1))  # should be of shape 3 (for the x, y, and z axes)
        min_ = np.nanmin(x, axis=(0, 1))  # same
        amplitude = np.max(max_ - min_)  # same for every axis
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
        if torch.is_tensor(kwargs['min_sample']):
            min_sample = kwargs['min_sample'].detach().cpu().numpy()
            max_sample = kwargs['max_sample'].detach().cpu().numpy()
        else:
            min_sample = kwargs['min_sample']
            max_sample = kwargs['max_sample']

        if len(x.shape) == 3:  # time, keypoints, 3D or 2D

            min_tiled = np.tile(np.tile(min_sample, x.shape[1]), x.shape[0]).reshape(x.shape)
            max_tiled = np.tile(np.tile(max_sample, x.shape[1]), x.shape[0]).reshape(x.shape)

            amplitude = np.max(max_sample - min_sample) # scalar

        elif len(x.shape) == 4:
            # x shape: batch, time, keypoints, 2D or 3D
            # min_sample shape: batch, 2D or 3D
            min_tiled = np.array([np.tile(np.tile(m,  x.shape[2]), x.shape[1]) for m in min_sample]).reshape(x.shape)
            max_tiled = np.array([np.tile(np.tile(m,  x.shape[2]), x.shape[1]) for m in max_sample]).reshape(x.shape)

            amplitude = np.repeat(np.repeat(np.repeat(np.max(max_sample - min_sample, axis=1), x.shape[3]),  x.shape[2]), x.shape[1]).reshape(x.shape)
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
    ### FR - 2022-06-07:
    ### should be first transform, it is not checked automatically though
    ### this is implemented as a transform because
    ### - it needs to be applied first before other normlization to  not leak data through the normalization
    ### - it needs to be applied differently for each sample at each epoch

    def __init__(self, length_proba_df, list_keypoints, init_proba_df, indep_keypoints=True,
                 proba_n_missing=None, n_distinct_missing=None, pad=(0, 0), seed=None, **kwargs):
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
        rng = np.random.default_rng([int(self.seed), int(epoch), int(index)] + ([2, int(copy)] if copy else [])) \
            if self.seed is not None else np.random.default_rng()

        if np.max(np.sum(np.any(np.isnan(x_with_holes), axis=2), axis=1)) > 0:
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
            #x = transformations[0](x, **kwargs)
            x, x_supp, kwargs = t(x, x_supp=x_supp, **kwargs)

    return x, x_supp, kwargs


def reconstruct_before_normalization(data, data_dict, transforms):

    for transform in transforms[::-1]:
        if isinstance(transform, AddMissing_LengthProba):
            continue
        data = transform.untransform(data, **data_dict)
    return data