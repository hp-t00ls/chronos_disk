import numpy as np
import plotly.graph_objects as go
import os
import pandas as pd
import torch
import logging

from DISK.utils.coordinates_utils import create_skeleton_plot, compute_svd


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
BACK_KEYPOINTS = ["left_back",  "right_back"]
KNEE_KEYPOINTS = ["left_knee",  "right_knee"]
N_FL2_SAMPLES  = None  # None = use all samples
FL2_DATASET    = "INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper"


# ─────────────────────────────────────────────────────────────────────────────
# RODRIGUES HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _apply_vi_numpy(x, front_idx, post_idx, index_frame):
    """Minimal VI in pure numpy — used only for reference vector computation."""
    T   = x.shape[0]
    idx = min(index_frame, T - 1)

    points   = x[idx]
    mask_nan = np.any(np.isnan(points), axis=1)
    if np.all(mask_nan):
        valid = np.where(np.sum(np.isnan(x), axis=(1, 2)) == 0)[0]
        if len(valid) == 0:
            return x.copy()
        idx      = valid[np.argmin(np.abs(valid - index_frame))]
        points   = x[idx]
        mask_nan = np.any(np.isnan(points), axis=1)

    pts_clean  = points[~mask_nan]
    barycenter = np.nanmean(pts_clean, axis=0)
    centered   = pts_clean - barycenter
    _, _, Vt   = np.linalg.svd(centered, full_matrices=False)
    A          = Vt.T

    max_component = np.argmax(np.abs(A), axis=0)
    index_vect    = 2 if max_component[0] == 2 else 0
    vectx         = A[:, index_vect]

    front_pt = x[idx, front_idx, :]
    post_pt  = x[idx, post_idx,  :]
    if np.any(np.isnan(front_pt)) or np.any(np.isnan(post_pt)):
        valid_f = np.where(
            ~np.isnan(x[:, front_idx, 0]) & ~np.isnan(x[:, post_idx, 0])
        )[0]
        ref_vec = (x[valid_f[np.argmin(np.abs(valid_f - index_frame))], front_idx, :]
                   - x[valid_f[np.argmin(np.abs(valid_f - index_frame))], post_idx, :]
                   if len(valid_f) > 0 else np.array([1.0, 0.0, 0.0]))
    else:
        ref_vec = front_pt - post_pt

    if np.dot(vectx, ref_vec) < 0:
        vectx = -vectx

    angle   = np.arctan2(0.0, 1.0) - np.arctan2(vectx[1], vectx[0])
    x_norm  = x - barycenter
    x_prime = x_norm.copy()
    x_prime[:, :, 0] = x_norm[:, :, 0] * np.cos(angle) - x_norm[:, :, 1] * np.sin(angle)
    x_prime[:, :, 1] = x_norm[:, :, 0] * np.sin(angle) + x_norm[:, :, 1] * np.cos(angle)
    return x_prime


def _get_back_knee_vector(x_vi, back_indices, knee_indices, index_frame):
    """Extract mean back->knee unit vector after VI, with frame fallback."""
    T = x_vi.shape[0]

    def mean_point(indices, frame):
        pts = [x_vi[frame, i, :] for i in indices
               if i < x_vi.shape[1] and not np.any(np.isnan(x_vi[frame, i, :]))]
        return np.mean(pts, axis=0) if pts else None

    for delta in range(T):
        for sign in ([0] if delta == 0 else [1, -1]):
            f = index_frame + sign * delta
            if 0 <= f < T:
                bp = mean_point(back_indices, f)
                kp = mean_point(knee_indices, f)
                if bp is not None and kp is not None:
                    vec  = bp - kp
                    norm = np.linalg.norm(vec)
                    if norm > 1e-8:
                        return vec / norm
    return None


def _collect_mean_vector(npz_path, keypoints, front_idx, post_idx,
                          back_indices, knee_indices, index_frame, n_samples):
    data        = np.load(npz_path)
    X           = data["X"]
    N, T, _     = X.shape
    n_keypoints = len(keypoints)
    indices = np.arange(N) if n_samples is None else np.random.permutation(N)[:min(n_samples, N)]
    vectors     = []
    for i in indices:
        sample = X[i].reshape(T, n_keypoints, 3).astype(np.float64)
        x_vi   = _apply_vi_numpy(sample, front_idx, post_idx, index_frame)
        v      = _get_back_knee_vector(x_vi, back_indices, knee_indices, index_frame)
        if v is not None:
            vectors.append(v)
    mean_vec = np.mean(vectors, axis=0)
    mean_vec /= np.linalg.norm(mean_vec)
    return mean_vec


def _rodrigues(v_src, v_tgt):
    v_src = v_src / np.linalg.norm(v_src)
    v_tgt = v_tgt / np.linalg.norm(v_tgt)
    cos_a = np.clip(np.dot(v_src, v_tgt), -1.0, 1.0)
    if cos_a > 1.0 - 1e-8:
        return np.eye(3)
    if cos_a < -1.0 + 1e-8:
        perp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(v_src, perp)) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        axis = np.cross(v_src, perp)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    axis  = np.cross(v_src, v_tgt)
    axis /= np.linalg.norm(axis)
    sin_a = np.sqrt(1.0 - cos_a ** 2)
    K = np.array([
        [0,        -axis[2],  axis[1]],
        [axis[2],   0,       -axis[0]],
        [-axis[1],  axis[0],  0      ],
    ])
    return np.eye(3) + sin_a * K + (1 - cos_a) * (K @ K)


def compute_rodrigues_R(fl2_path, clb_path, keypoints, front_idx, post_idx,
                         back_indices, knee_indices, index_frame,
                         n_samples=N_FL2_SAMPLES, seed=42):
    """
    Compute the rotation matrix R such that R @ v_clb aligns with v_fl2,
    where both vectors are mean back->knee unit vectors extracted after VI.

    Called once at the start of training when using CLB dataset.
    """
    np.random.seed(seed)

    fl2_npz = os.path.join(fl2_path, "train_dataset_w-0-nans.npz")
    clb_npz = os.path.join(clb_path, "train_dataset_w-0-nans.npz")

    v_fl2 = _collect_mean_vector(fl2_npz, keypoints, front_idx, post_idx,
                                  back_indices, knee_indices, index_frame, n_samples)
    v_clb = _collect_mean_vector(clb_npz, keypoints, front_idx, post_idx,
                                  back_indices, knee_indices, index_frame, n_samples)

    logging.info(f"FL2 mean back->knee (after VI): {v_fl2}  |  Z={v_fl2[2]:.4f}")
    logging.info(f"CLB mean back->knee (after VI): {v_clb}  |  Z={v_clb[2]:.4f}")

    R = _rodrigues(v_clb, v_fl2)

    # ── sanity checks ──────────────────────────────────────────────────────
    v_clb_rotated = R @ v_clb
    angle_before  = np.degrees(np.arccos(np.clip(np.dot(v_clb, v_fl2), -1, 1)))
    angle_after   = np.degrees(np.arccos(np.clip(np.dot(v_clb_rotated, v_fl2), -1, 1)))

    logging.info("=" * 60)
    logging.info("RODRIGUES PITCH CORRECTION — SANITY CHECK")
    logging.info("=" * 60)
    logging.info(f"  FL2 mean back->knee (after VI) : {np.round(v_fl2, 4)}  Z={v_fl2[2]:.4f}")
    logging.info(f"  CLB mean back->knee (after VI) : {np.round(v_clb, 4)}  Z={v_clb[2]:.4f}")
    logging.info(f"  Angle CLB->FL2 before rotation : {angle_before:.3f} deg")
    logging.info(f"  CLB vector after R applied     : {np.round(v_clb_rotated, 4)}")
    logging.info(f"  Angle CLB->FL2 after  rotation : {angle_after:.3f} deg  (should be ~0)")
    assert angle_after < 1e-4, f"[Rodrigues] Rotation did not align vectors! Residual angle: {angle_after:.6f} deg"
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6), "[Rodrigues] R is not orthogonal!"
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6), "[Rodrigues] R is not a proper rotation (det != 1)!"
    logging.info(f"  R orthogonal                   : OK")
    logging.info(f"  det(R) = 1                     : OK")
    logging.info("=" * 60)

    return R


# ─────────────────────────────────────────────────────────────────────────────
# INIT TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────

def init_transforms(_cfg, keypoints, divider, length_input_seq, basedir, outputdir, add_missing=True):
    transforms = []

    front_idx    = keypoints.index('back') if 'back' in keypoints else 0
    post_idx     = keypoints.index('hip')  if 'hip'  in keypoints else 1
    back_indices = [keypoints.index(k) for k in BACK_KEYPOINTS if k in keypoints]
    knee_indices = [keypoints.index(k) for k in KNEE_KEYPOINTS if k in keypoints]
    index_frame  = int(length_input_seq / 2)

    # ── compute Rodrigues R once ───────────────────────────────────────────
    fl2_path = os.path.join(basedir, 'datasets', FL2_DATASET)
    clb_path = os.path.join(basedir, 'datasets', _cfg.dataset.name)

    rodrigues_R = compute_rodrigues_R(
        fl2_path     = fl2_path,
        clb_path     = clb_path,
        keypoints    = keypoints,
        front_idx    = front_idx,
        post_idx     = post_idx,
        back_indices = back_indices,
        knee_indices = knee_indices,
        index_frame  = index_frame,
    )

    if 'add_missing' in _cfg.feed_data.transforms.keys():
        length_proba_df = pd.read_csv(os.path.join(basedir, 'datasets', _cfg.feed_data.transforms.add_missing.files[1]))
        if 'length' not in length_proba_df.columns:
            raise ValueError(f'No "length" column in file {_cfg.feed_data.transforms.add_missing.files[1]}.')
        length_proba_df['length'] = length_proba_df['length'].astype('int')
        length_proba_df['keypoint'] = length_proba_df['keypoint'].astype('str')
        if _cfg.feed_data.transforms.add_missing.files[0].endswith('.txt'):
            init_proba = np.loadtxt(os.path.join(basedir, 'datasets', _cfg.feed_data.transforms.add_missing.files[0]))
            init_proba_df = pd.DataFrame(columns=('keypoint',), data=keypoints)
            init_proba_df.loc[:, 'proba'] = init_proba
        elif _cfg.feed_data.transforms.add_missing.files[0].endswith('.csv'):
            init_proba_df = pd.read_csv(os.path.join(basedir, 'datasets', _cfg.feed_data.transforms.add_missing.files[0]),
                                        dtype={'keypoint': str})
        else:
            raise ValueError('[init_transforms] First missing file should be a txt or csv file')

        indep_keypoints = False if 'set_keypoint' in _cfg.feed_data.transforms.add_missing.files[1] else True

        if len(_cfg.feed_data.transforms.add_missing.files) > 2:
            proba_n_missing = np.loadtxt(
                os.path.join(basedir, 'datasets', _cfg.feed_data.transforms.add_missing.files[2]))
        else:
            proba_n_missing = None

        if 'n_distinct_missing' in _cfg.feed_data.transforms.add_missing:
            n_distinct_missing = _cfg.feed_data.transforms.add_missing.n_distinct_missing
        else:
            n_distinct_missing = None

        if add_missing:
            transforms.append(AddMissing_LengthProba(
                length_proba_df, keypoints, init_proba_df,
                divider=divider,
                proba_n_missing=proba_n_missing,
                n_distinct_missing=n_distinct_missing,
                indep_keypoints=indep_keypoints,
                pad=_cfg.feed_data.transforms.add_missing.pad,
                verbose=0, proba=1, outputdir=outputdir
            ))

    if _cfg.feed_data.transforms.viewinvariant:
        transforms.append(ViewInvariant(
            proba       = 1,
            divider     = divider,
            verbose     = 0,
            index_frame = index_frame,
            front_idx   = front_idx,
            post_idx    = post_idx,
            outputdir   = outputdir,
            rodrigues_R = rodrigues_R,
        ))

    if _cfg.feed_data.transforms.normalize:
        transforms.append(Normalize(proba=1, divider=divider, verbose=0, outputdir=outputdir))
    if _cfg.feed_data.transforms.normalizecube:
        transforms.append(NormalizeCube(proba=1, divider=divider, verbose=0, outputdir=outputdir))
    if 'swap' in _cfg.feed_data.transforms.keys() and _cfg.feed_data.transforms.swap > 0:
        transforms.append(Swap2Kp(proba=_cfg.feed_data.transforms.swap, divider=divider, verbose=0, outputdir=outputdir))

    return transforms, proba_n_missing


# ─────────────────────────────────────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────

class Transform(object):
    def __init__(self, proba, divider, verbose=0, outputdir='', **kwargs):
        self.proba    = proba
        self.verbose  = verbose
        self.outputdir = outputdir
        self.divider  = divider

    @staticmethod
    def apply_transform(x, *args):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        raise NotImplementedError

    def untransform(self, x, *args, **kwargs):
        raise NotImplementedError


class ViewInvariant(Transform):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.index_frame = kwargs['index_frame']
        self.front_idx   = kwargs['front_idx']
        self.post_idx    = kwargs['post_idx']
        self.rodrigues_R = kwargs.get('rodrigues_R', None)  # precomputed 3x3 ndarray

    def __str__(self):
        return 'ViewInvariant'

    def compute_transform(self, x):
        if x.shape[0] <= self.index_frame:
            idx = x.shape[0] - 1
        else:
            idx = self.index_frame

        front_pt = x[idx, self.front_idx, :]
        post_pt  = x[idx, self.post_idx,  :]
        if np.any(np.isnan(front_pt)) or np.any(np.isnan(post_pt)):
            valid_frames = np.where(
                ~np.isnan(x[:, self.front_idx, 0]) & ~np.isnan(x[:, self.post_idx, 0])
            )[0]
            if len(valid_frames) > 0:
                alt_idx    = valid_frames[np.argmin(np.abs(valid_frames - self.index_frame))]
                ref_vector = x[alt_idx, self.front_idx, :] - x[alt_idx, self.post_idx, :]
            else:
                ref_vector = np.array([1, 0, 0])
        else:
            ref_vector = front_pt - post_pt

        points = x[idx, :, :]
        mask_na_points = np.any(np.isnan(points), axis=1)
        if np.all(mask_na_points):
            idces = np.where(np.sum(np.isnan(x), axis=(1, 2)) == 0)[0]
            if len(idces) > 0:
                idx   = idces[np.argmin(np.abs(idces - self.index_frame))]
                points = x[idx, :, :]
                mask_na_points = np.any(np.isnan(points), axis=1)
            else:
                # No frames with all valid keypoints, use frame with least NaNs
                nan_counts = np.sum(np.isnan(x), axis=(1, 2))
                idx = np.argmin(nan_counts)
                points = x[idx, :, :]
                mask_na_points = np.any(np.isnan(points), axis=1)
        points = points[~mask_na_points]
        
        # Safety check: if no valid points remain, return identity transform
        if len(points) == 0:
            return np.array([0, 0, 0]), np.eye(3), 0, 0.0

        barycenter, A = compute_svd(points)
        
        # Safety check: if SVD failed, return identity transform
        if A is np.nan or barycenter is np.nan:
            return np.array([0, 0, 0]), np.eye(3), 0, 0.0
        
        max_component_in_A = np.argmax(np.abs(A), axis=0)
        index_vect = 2 if max_component_in_A[0] == 2 else 0
        vectx      = A[:, index_vect]

        if np.dot(vectx, ref_vector) < 0:
            vectx = -vectx

        angle = np.arctan2(np.array([1, 0, 0])[1], np.array([1, 0, 0])[0]) - np.arctan2(vectx[1], vectx[0])
        return barycenter, A, index_vect, angle

    @staticmethod
    def apply_transform(x, barycenter, angle, rodrigues_R=None):
        if x is None:
            return None

        # 1. center + yaw rotation
        x_norm  = np.copy(x) - barycenter
        x_prime = np.copy(x_norm)
        x_prime[:, :, 0] = x_norm[:, :, 0] * np.cos(angle) - x_norm[:, :, 1] * np.sin(angle)
        x_prime[:, :, 1] = x_norm[:, :, 0] * np.sin(angle) + x_norm[:, :, 1] * np.cos(angle)

        # 2. pitch correction (Rodrigues) — applied in VI space
        if rodrigues_R is not None:
            shape    = x_prime.shape
            x_flat   = x_prime.reshape(-1, 3)
            nan_mask = np.any(np.isnan(x_flat), axis=1)
            x_flat[~nan_mask] = (rodrigues_R @ x_flat[~nan_mask].T).T
            x_prime  = x_flat.reshape(shape)

        return x_prime

    def __call__(self, x, *args, x_supp=(), **kwargs):
        barycenter, A, index_vect, angle = self.compute_transform(x)

        x_prime      = self.apply_transform(x, barycenter, angle, self.rodrigues_R)
        x_supp_prime = [self.apply_transform(xx, barycenter, angle, self.rodrigues_R) for xx in x_supp]

        if (kwargs.get('verbose_sample', False) or self.verbose == 2) and kwargs.get('skeleton_graph') is not None:
            self.make_visualization(x, barycenter, A, index_vect, x_prime, **kwargs)

        kwargs['VI_barycenter'] = barycenter
        kwargs['VI_angle']      = angle
        kwargs['min_sample']    = np.nanmin(x_prime, axis=(0, 1))
        kwargs['max_sample']    = np.nanmax(x_prime, axis=(0, 1))

        if np.all(np.isnan(x_prime)):
            print('[ViewInvariant] all nan in x_prime')

        return x_prime, tuple(x_supp_prime), kwargs

    def untransform(self, x, *args, **kwargs):
        if torch.is_tensor(kwargs['VI_barycenter']):
            angle      = kwargs['VI_angle'].detach().cpu().numpy()
            barycenter = kwargs['VI_barycenter'].detach().cpu().numpy()
        else:
            angle      = kwargs['VI_angle']
            barycenter = kwargs['VI_barycenter']

        if len(x.shape) == 3:
            x_norm  = np.array(x)
            x_prime = np.array(x)
            barycenter = np.tile(np.tile(barycenter, x.shape[1]), x.shape[0]).reshape(x.shape)
            x_prime[:, :, 0] = np.cos(angle) * x_norm[:, :, 0] + np.sin(angle) * x_norm[:, :, 1]
            x_prime[:, :, 1] = -np.sin(angle) * x_norm[:, :, 0] + np.cos(angle) * x_norm[:, :, 1]
            x_prime += barycenter
            x_prime[x == 0] = 0
            return x_prime

        elif len(x.shape) == 4:
            x_norm        = np.array(x)
            x_prime       = np.array(x)
            angle_tiled   = np.tile(np.tile(angle, x.shape[2]), x.shape[1]).reshape(x.shape[:-1])
            barycenter    = np.tile(np.tile(kwargs['VI_barycenter'], x.shape[2]), x.shape[1]).reshape(x.shape)
            x_prime[:, :, :, 0] = np.cos(angle_tiled) * x_norm[:, :, :, 0] + np.sin(angle_tiled) * x_norm[:, :, :, 1]
            x_prime[:, :, :, 1] = -np.sin(angle_tiled) * x_norm[:, :, :, 0] + np.cos(angle_tiled) * x_norm[:, :, :, 1]
            x_prime += barycenter
            x_prime[x == 0] = 0
            return x_prime
        else:
            raise ValueError

    def make_visualization(self, x, barycenter, A, index_vectx, x_prime, **kwargs):
        a     = create_skeleton_plot(x[self.index_frame], kwargs['skeleton_graph'], color='darkblue', name='Original')
        names = ['chosen' if index_vectx == i else 'not' for i in range(3)]
        scale = (kwargs['max_sample'] - kwargs['min_sample']) / 2
        if self.divider > 2:
            for i, col in enumerate(['blue', 'orange', 'green']):
                a.append(go.Scatter3d(
                    x=[barycenter[0], barycenter[0] + scale[0] * A[0, i]],
                    y=[barycenter[1], barycenter[1] + scale[1] * A[1, i]],
                    z=[barycenter[2], barycenter[2] + scale[2] * A[2, i]],
                    line=dict(color=col, width=2), name=names[i]
                ))
            layout = go.Layout(scene=dict(aspectmode='cube'))
        else:
            for i, col in enumerate(['blue', 'orange', 'green']):
                a.append(go.Scatter(
                    x=[barycenter[0], barycenter[0] + scale[0] * A[0, i]],
                    y=[barycenter[1], barycenter[1] + scale[1] * A[1, i]],
                    line=dict(color=col, width=2), name=names[i]
                ))
            layout = go.Layout()
        go.Figure(data=a, layout=layout).write_html(
            os.path.join(self.outputdir, f"data_before_view_invariant_{kwargs['index']}.html"))
        a1 = create_skeleton_plot(x_prime[self.index_frame].reshape(-1, self.divider),
                                  kwargs['skeleton_graph'], color='darkblue', name=f'Transformed {index_vectx}')
        go.Figure(data=a1, layout=layout).write_html(
            os.path.join(self.outputdir, f"data_after_view_invariant_{kwargs['index']}.html"))


# ── remaining transforms unchanged from original transforms.py ───────────────

class NormalizeCube(Transform):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return 'Normalize_Cube'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        max_ = np.nanmax(x, axis=(0, 1))
        min_ = np.nanmin(x, axis=(0, 1))
        amplitude = np.max(max_ - min_)
        kwargs['min_sample'] = min_
        kwargs['max_sample'] = max_
        if np.any(np.isnan(min_)) or np.any(np.isnan(max_)):
            print(f'[Problem in NormalizeCube] {min_}, {max_}, {x}')
        x_prime      = 2 * (x - ((max_ + min_) / 2)) / amplitude
        x_supp_prime = [2 * (xx - ((max_ + min_) / 2)) / amplitude for xx in x_supp]
        return x_prime, tuple(x_supp_prime), kwargs

    def untransform(self, x, *args, **kwargs):
        if torch.is_tensor(kwargs['min_sample']):
            min_sample = kwargs['min_sample'].detach().cpu().numpy()
            max_sample = kwargs['max_sample'].detach().cpu().numpy()
        else:
            min_sample = kwargs['min_sample']
            max_sample = kwargs['max_sample']
        if len(x.shape) == 3:
            min_tiled = np.tile(np.tile(min_sample, x.shape[1]), x.shape[0]).reshape(x.shape)
            max_tiled = np.tile(np.tile(max_sample, x.shape[1]), x.shape[0]).reshape(x.shape)
            amplitude = np.max(max_sample - min_sample)
        elif len(x.shape) == 4:
            min_tiled = np.array([np.tile(np.tile(m, x.shape[2]), x.shape[1]) for m in min_sample]).reshape(x.shape)
            max_tiled = np.array([np.tile(np.tile(m, x.shape[2]), x.shape[1]) for m in max_sample]).reshape(x.shape)
            amplitude = np.repeat(np.repeat(np.repeat(np.max(max_sample - min_sample, axis=1), x.shape[3]), x.shape[2]), x.shape[1]).reshape(x.shape)
        else:
            raise ValueError
        return amplitude / 2 * x + (max_tiled + min_tiled) / 2


class Normalize(Transform):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return 'Normalize'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        max_ = np.nanmax(x, axis=(0, 1))
        min_ = np.nanmin(x, axis=(0, 1))
        kwargs['min_sample'] = min_
        kwargs['max_sample'] = max_
        if np.any(np.isnan(min_)) or np.any(np.isnan(max_)):
            print(f'[Problem in Normalize] {min_}, {max_}, {x}')
        x_prime      = 2 * (x - min_) / (max_ - min_) - 1
        x_supp_prime = [2 * (xx - min_) / (max_ - min_) - 1 for xx in x_supp]
        return x_prime, tuple(x_supp_prime), kwargs

    def untransform(self, x, *args, **kwargs):
        if torch.is_tensor(kwargs['min_sample']):
            min_sample = kwargs['min_sample'].detach().cpu().numpy()
            max_sample = kwargs['max_sample'].detach().cpu().numpy()
        else:
            min_sample = kwargs['min_sample']
            max_sample = kwargs['max_sample']
        if len(x.shape) == 3:
            min_tiled = np.tile(np.tile(min_sample, x.shape[1]), x.shape[0]).reshape(x.shape)
            max_tiled = np.tile(np.tile(max_sample, x.shape[1]), x.shape[0]).reshape(x.shape)
        elif len(x.shape) == 4:
            min_tiled = np.tile(np.tile(min_sample, x.shape[2]), x.shape[1]).reshape(x.shape)
            max_tiled = np.tile(np.tile(max_sample, x.shape[2]), x.shape[1]).reshape(x.shape)
        else:
            raise ValueError
        return min_tiled + (max_tiled - min_tiled) * (1 + x) / 2


class Swap2Kp(Transform):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def __str__(self):
        return 'Swap_2_keypoints'

    def __call__(self, x, *args, x_supp=(), **kwargs):
        if np.random.rand() >= self.proba:
            kwargs.pop('swap_kp', None)
            kwargs.pop('swap_length', None)
            kwargs.pop('swap_start_index', None)
            kwargs.pop('swap_gt', None)
            return x, x_supp, kwargs
        rd_kps      = np.random.choice(a=x.shape[1], size=2, replace=False)
        length      = np.random.choice(a=np.arange(1, x.shape[0]), size=1, replace=False)[0]
        start_index = np.random.choice(a=x.shape[0] - length, size=1, replace=False)[0]
        kwargs['swap_kp']          = rd_kps
        kwargs['swap_length']      = length
        kwargs['swap_start_index'] = start_index
        x_prime = np.array(x)
        x_prime[start_index:start_index + length, rd_kps[0]] = np.array(x[start_index:start_index + length, rd_kps[1]])
        x_prime[start_index:start_index + length, rd_kps[1]] = np.array(x[start_index:start_index + length, rd_kps[0]])
        if len(x_supp) > 1:
            raise Warning('[TRANSFORMS][SWAP2KP] x_supp is longer than expected')
        elif len(x_supp) > 0:
            x_supp_prime = [x_supp[0]]
            yy = np.array(x_supp[0])
            yy[start_index:start_index + length, rd_kps[0]] = np.array(x_supp[0][start_index:start_index + length, rd_kps[1]])
            yy[start_index:start_index + length, rd_kps[1]] = np.array(x_supp[0][start_index:start_index + length, rd_kps[0]])
            x_supp_prime.append(yy)
        else:
            x_supp_prime = []
        return x_prime, tuple(x_supp_prime), kwargs

    def untransform(self, x, *args, **kwargs):
        if 'swap_kp' in kwargs:
            rd_kps      = kwargs['swap_kp']
            length      = kwargs['swap_length']
            start_index = kwargs['swap_start_index']
            reconstructed = np.array(x)
            reconstructed[start_index:start_index + length, rd_kps[0]] = x[start_index:start_index + length, rd_kps[1]]
            reconstructed[start_index:start_index + length, rd_kps[1]] = x[start_index:start_index + length, rd_kps[0]]
            return reconstructed
        return x


class AddMissing_LengthProba(Transform):
    def __init__(self, length_proba_df, list_keypoints, init_proba_df,
                 indep_keypoints=True, proba_n_missing=None, n_distinct_missing=None,
                 pad=(0, 0), **kwargs):
        self.length_proba_df        = length_proba_df
        self.init_proba_df          = init_proba_df
        self.list_keypoints         = list_keypoints
        self.pad_before             = max(int(pad[0]), 0)
        self.pad_after              = max(int(pad[1]), 0)
        self.proba_n_missing        = proba_n_missing
        self.indep_keypoints        = indep_keypoints
        self.n_distinct_missing     = n_distinct_missing
        self.cumsum_proba_n_missing = np.cumsum(self.proba_n_missing) if self.proba_n_missing is not None else None
        super().__init__(**kwargs)

    def __call__(self, x, *args, x_supp=(), verbose_sample=False, **kwargs):
        x_with_holes = np.array(x, dtype=np.float32)
        if np.max(np.sum(np.any(np.isnan(x_with_holes), axis=2), axis=1)) > 0:
            if self.verbose == 2 or verbose_sample:
                print('[AddMissing Transform] Already missing keypoints. Not adding more.')
        else:
            missing_values_placeholder = np.nan
            n_missing = 1 if self.proba_n_missing is None else \
                np.where(np.random.rand() <= self.cumsum_proba_n_missing)[0][0] + 1

            if not self.indep_keypoints:
                buffer = int(self.pad_before)
                while buffer < x.shape[0] - self.pad_after:
                    rd_kp       = np.random.choice(a=self.init_proba_df['keypoint'], size=1,
                                                   p=self.init_proba_df['proba'].values, replace=False)[0]
                    length_df   = self.length_proba_df.loc[self.length_proba_df['keypoint'] == rd_kp, :].sample(n=1, weights='proba')
                    length_input = min(length_df['length'].values[0], x.shape[0] - buffer - self.pad_after)
                    inter_lengths = np.fmin(
                        self.length_proba_df.loc[self.length_proba_df['keypoint'] == 'non_missing', :].sample(n=1, weights='proba')['length'].values[0],
                        x.shape[0] - self.pad_after - length_input - buffer)
                    start_missing = buffer + inter_lengths
                    end_missing   = start_missing + length_input
                    buffer        = end_missing
                    for missing_kp_index in rd_kp.split(' '):
                        x_with_holes[start_missing:end_missing, self.list_keypoints.index(missing_kp_index), :] = missing_values_placeholder
            else:
                if self.n_distinct_missing is None:
                    buffer = self.pad_before
                    while buffer < x.shape[0] - self.pad_after:
                        rd_kp        = np.random.choice(a=self.init_proba_df['keypoint'], size=n_missing,
                                                        p=self.init_proba_df['proba'].values, replace=False)
                        length_df    = self.length_proba_df.groupby('keypoint').sample(n=1, weights='proba')
                        length_input = np.random.choice(length_df.loc[length_df['keypoint'].isin(rd_kp), 'length'].values, 1)[0]
                        lengths      = np.fmin(length_input, x.shape[0] - buffer - self.pad_after)
                        inter_lengths = np.fmin(
                            length_df.loc[length_df['keypoint'] == 'non_missing', 'length'].values,
                            x.shape[0] - self.pad_after - buffer - lengths)[0]
                        start_missing = buffer + inter_lengths
                        end_missing   = start_missing + lengths
                        buffer        = int(end_missing)
                        index_rd_kp   = np.array([self.list_keypoints.index(k) for k in rd_kp]) if len(rd_kp) > 1 else self.list_keypoints.index(rd_kp)
                        x_with_holes[start_missing:end_missing, index_rd_kp, :] = missing_values_placeholder
                else:
                    n_distinct     = len(self.list_keypoints) if self.n_distinct_missing == 'all' else int(self.n_distinct_missing)
                    init_proba_kp  = self.init_proba_df.loc[self.init_proba_df['keypoint'] != 'non_missing']
                    selected_kps   = np.random.choice(
                        a       = init_proba_kp['keypoint'].values,
                        size    = min(n_distinct, len(init_proba_kp)),
                        p       = init_proba_kp['proba'].values / init_proba_kp['proba'].values.sum(),
                        replace = False
                    )
                    for kp in selected_kps:
                        buffer = self.pad_before
                        while buffer < x.shape[0] - self.pad_after:
                            length_df    = self.length_proba_df.loc[self.length_proba_df['keypoint'] == kp]
                            length_input = length_df.sample(n=1, weights='proba')['length'].values[0]
                            lengths      = np.fmin(length_input, x.shape[0] - buffer - self.pad_after)
                            inter_lengths = np.fmin(
                                self.length_proba_df.loc[self.length_proba_df['keypoint'] == 'non_missing'].sample(n=1, weights='proba')['length'].values[0],
                                x.shape[0] - self.pad_after - buffer - lengths)
                            start_missing = buffer + inter_lengths
                            end_missing   = start_missing + lengths
                            buffer        = int(end_missing)
                            x_with_holes[start_missing:end_missing, self.list_keypoints.index(kp), :] = missing_values_placeholder
        return x_with_holes, (), kwargs


def transform_x(x, transformations, **kwargs):
    has_add_missing = any(isinstance(t, AddMissing_LengthProba) for t in transformations)
    x_supp = (np.copy(x),) if has_add_missing else ()
    for t in transformations:
        if isinstance(t, AddMissing_LengthProba):
            x, _, kwargs = t(x, x_supp=x_supp, **kwargs)
        else:
            x, x_supp, kwargs = t(x, x_supp=x_supp, **kwargs)
    return x, x_supp, kwargs


def reconstruct_before_normalization(data, data_dict, transforms):
    for transform in transforms[::-1]:
        if isinstance(transform, AddMissing_LengthProba):
            continue
        data = transform.untransform(data, **data_dict)
    return data