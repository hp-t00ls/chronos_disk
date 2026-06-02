"""
rotated_dataset_no_baked_vi.py

Creates a pitch-corrected version of the CLB dataset WITHOUT baking ViewInvariant.

This allows comparison with the baked-VI version to isolate:
  - Whether Rodrigues rotation alone helps transfer
  - Whether baking VI was hurting transfer learning

Pipeline:
  Per-sample (BAKED INTO .npz):
    raw → VI → Rodrigues(v_clb, fl2_ref_vector) → Inverse_VI → raw_corrected

  At training time (SAME for both FL2 and CLB rotated, applied dynamically):
    stored → VI (runtime) → NormalizeCube (runtime)

FL2 reference vector is computed from:
    FL2 raw → ViewInvariant → extract back->knee unit vector → mean over samples

Usage:
    python rotated_dataset_no_baked_vi.py
"""
import numpy as np
import os
import shutil
import traceback

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
ROOT_PATH        = "/home/hippolyte/projects/my_DISK"
CLB_DATASET_NAME = "INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper"
FL2_DATASET_NAME = "INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper"
OUT_DATASET_NAME = "INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_rotated_no_baked_VI"

BACK_KEYPOINTS = ["left_back",  "right_back"]
KNEE_KEYPOINTS = ["left_knee",  "right_knee"]

N_FL2_SAMPLES = 2000

# ── DEBUG OVERRIDE ───────────────────────────────────────────────────────────
# If you have the exact reference vector from your debug script, paste it here.
# e.g., DEBUG_FL2_REF_VECTOR = np.array([0.985, 0.0, 0.17])
# If None, it computes deterministically from the dataset using seed 42.
DEBUG_FL2_REF_VECTOR = None 

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def read_constants(dataset_path):
    ns = {}
    with open(os.path.join(dataset_path, "constants.py")) as f:
        exec(f.read(), ns)
    return ns


def apply_viewinvariant(x, front_idx, post_idx, index_frame, return_transform=False):
    """
    ViewInvariant: center on barycenter, align main body axis along X.
    x : (T, K, 3)
    Returns x_vi (T, K, 3). If return_transform is True, also returns barycenter and angle.
    """
    T = x.shape[0]
    idx = min(index_frame, T - 1)

    points   = x[idx]
    mask_nan = np.any(np.isnan(points), axis=1)

    if np.all(mask_nan):
        valid = np.where(np.sum(np.isnan(x), axis=(1, 2)) == 0)[0]
        if len(valid) == 0:
            if return_transform:
                return x.copy(), np.zeros(3), 0.0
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

    # Sign disambiguation via back->hip reference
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

    if return_transform:
        return x_prime, barycenter, angle
    return x_prime


def get_back_knee_vector(x, back_indices, knee_indices, index_frame):
    """
    Extract the mean back->knee unit vector at the reference frame.
    Falls back to nearest valid frame if needed.
    x : (T, K, 3)
    Returns unit vector (3,) or None if all NaN.
    """
    T = x.shape[0]

    def mean_point(indices, frame):
        pts = [x[frame, i, :] for i in indices
               if i < x.shape[1] and not np.any(np.isnan(x[frame, i, :]))]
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


def rodrigues_rotation(v_src, v_tgt):
    """
    3x3 rotation matrix R such that R @ v_src aligns with v_tgt (unit vectors).
    """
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
        [       0, -axis[2],  axis[1]],
        [ axis[2],        0, -axis[0]],
        [-axis[1],  axis[0],        0],
    ])
    return np.eye(3) + sin_a * K + (1 - cos_a) * (K @ K)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 – Compute FL2 reference vector (AFTER VI + BEFORE Rodrigues)
# ─────────────────────────────────────────────────────────────────────────────

def compute_fl2_reference_vector(fl2_path, keypoints, front_idx, post_idx,
                                  back_indices, knee_indices, index_frame,
                                  n_samples=N_FL2_SAMPLES):
    print(f"\n── Computing FL2 reference vector (after VI) ──")

    fp          = os.path.join(fl2_path, "train_dataset_w-0-nans.npz")
    data        = np.load(fp)
    X           = data["X"]
    N, T, _     = X.shape
    n_keypoints = len(keypoints)
    indices     = np.random.permutation(N)[:min(n_samples, N)]

    vectors = []
    for i in indices:
        sample = X[i].reshape(T, n_keypoints, 3).astype(np.float64)
        x_vi   = apply_viewinvariant(sample, front_idx, post_idx, index_frame)
        v      = get_back_knee_vector(x_vi, back_indices, knee_indices, index_frame)
        if v is not None:
            vectors.append(v)

    vectors  = np.array(vectors)
    mean_vec = np.mean(vectors, axis=0)
    mean_vec /= np.linalg.norm(mean_vec)

    print(f"  Collected {len(vectors)} valid FL2 vectors out of {len(indices)} samples")
    print(f"  FL2 mean back->knee unit vector (after VI): {mean_vec}")
    print(f"  Z component = {mean_vec[2]:.4f}  (should be small for a horizontal mouse)")

    return mean_vec


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 – Process one CLB sample (VI -> Rodrigues -> InvVI)
#          Returns RAW data, un-centered, un-aligned, but pitch corrected!
# ─────────────────────────────────────────────────────────────────────────────

def process_sample(x_raw, front_idx, post_idx, back_indices, knee_indices,
                   index_frame, fl2_ref_vector):
    """
    1. Apply VI to get stable reference vector and local frame
    2. Extract back->knee vector
    3. Rotate in VI space to match FL2 pitch
    4. INVERT ViewInvariant to return to RAW camera space coordinates
    """
    # Step 1: Apply VI and store inversion parameters (barycenter, angle)
    x_vi, barycenter, angle = apply_viewinvariant(
        x_raw, front_idx, post_idx, index_frame, return_transform=True
    )
    v_clb = get_back_knee_vector(x_vi, back_indices, knee_indices, index_frame)

    if v_clb is None:
        return x_raw.copy()

    # Step 2: Compute rotation matrix (valid in VI space)
    R = rodrigues_rotation(v_clb, fl2_ref_vector)

    # Step 3: Apply Rodrigues rotation to VI-transformed data
    x_flat_vi = x_vi.reshape(-1, 3)
    nan_mask  = np.any(np.isnan(x_flat_vi), axis=1)
    
    x_rot_vi = x_flat_vi.copy()
    x_rot_vi[~nan_mask] = (R @ x_flat_vi[~nan_mask].T).T
    x_rot_vi = x_rot_vi.reshape(x_vi.shape)

    # Step 4: Invert ViewInvariant to go back to RAW space
    x_prime = x_rot_vi.copy()
    cos_inv = np.cos(-angle)
    sin_inv = np.sin(-angle)

    x_prime[:, :, 0] = x_rot_vi[:, :, 0] * cos_inv - x_rot_vi[:, :, 1] * sin_inv
    x_prime[:, :, 1] = x_rot_vi[:, :, 0] * sin_inv + x_rot_vi[:, :, 1] * cos_inv

    x_raw_corrected = x_prime + barycenter

    return x_raw_corrected


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 – Process all CLB splits
# ─────────────────────────────────────────────────────────────────────────────

def process_dataset(clb_path, out_path, keypoints, front_idx, post_idx,
                    back_indices, knee_indices, index_frame, fl2_ref_vector):

    n_keypoints = len(keypoints)

    for nan_name in ["0", "1", "all"]:
        for partition in ["train", "val", "test"]:
            for variant in ["dataset", "fulllength_dataset"]:
                fname  = f"{partition}_{variant}_w-{nan_name}-nans.npz"
                in_fp  = os.path.join(clb_path, fname)
                out_fp = os.path.join(out_path,  fname)

                if not os.path.exists(in_fp):
                    print(f"  [SKIP] {fname}")
                    continue

                print(f"\nProcessing {fname} ...")
                data      = np.load(in_fp, allow_pickle=True)
                extra     = {k: data[k] for k in data.files if k != "X"}
                X         = data["X"]
                N, T, _   = X.shape
                X_out     = np.full_like(X, np.nan)
                n_skipped = 0

                for i in range(N):
                    try:
                        sample = X[i].reshape(T, n_keypoints, 3).astype(np.float64)
                        rotated = process_sample(sample, front_idx, post_idx,
                                                back_indices, knee_indices,
                                                index_frame, fl2_ref_vector)
                        X_out[i] = rotated.reshape(T, -1)
                    except Exception as e:
                        n_skipped += 1
                        if n_skipped <= 5:
                            print(f"    Warning: sample {i} failed: {str(e)[:60]}")

                print(f"  Done — skipped/failed: {n_skipped}/{N}")
                np.savez(out_fp, X=X_out, **extra)
                print(f"  Saved -> {out_fp}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    np.random.seed(42)

    clb_path = os.path.join(ROOT_PATH, "datasets", CLB_DATASET_NAME)
    fl2_path = os.path.join(ROOT_PATH, "datasets", FL2_DATASET_NAME)
    out_path = os.path.join(ROOT_PATH, "datasets", OUT_DATASET_NAME)
    os.makedirs(out_path, exist_ok=True)

    const       = read_constants(clb_path)
    keypoints   = const["KEYPOINTS"]
    divider     = const["DIVIDER"]
    seq_length  = const["SEQ_LENGTH"]
    index_frame = seq_length // 2

    assert divider == 3, f"Expected DIVIDER=3, got {divider}"
    print(f"Keypoints ({len(keypoints)}): {keypoints}")

    front_idx    = keypoints.index("back") if "back" in keypoints else 0
    post_idx     = keypoints.index("hip")  if "hip"  in keypoints else 1
    back_indices = [keypoints.index(k) for k in BACK_KEYPOINTS if k in keypoints]
    knee_indices = [keypoints.index(k) for k in KNEE_KEYPOINTS if k in keypoints]

    if not back_indices:
        raise ValueError(f"None of {BACK_KEYPOINTS} found in {keypoints}")
    if not knee_indices:
        raise ValueError(f"None of {KNEE_KEYPOINTS} found in {keypoints}")

    print(f"Back keypoints : {[keypoints[i] for i in back_indices]}")
    print(f"Knee keypoints : {[keypoints[i] for i in knee_indices]}")

    # Step 1: Resolve FL2 reference vector (Debug Override or Compute)
    if DEBUG_FL2_REF_VECTOR is not None:
        fl2_ref_vector = DEBUG_FL2_REF_VECTOR
        print(f"\n── Using hardcoded FL2 reference vector from debug: {fl2_ref_vector} ──")
    else:
        fl2_ref_vector = compute_fl2_reference_vector(
            fl2_path, keypoints, front_idx, post_idx,
            back_indices, knee_indices, index_frame
        )

    # Step 2: process all CLB splits (Rodrigues only applied locally, then restored to Raw)
    process_dataset(
        clb_path, out_path, keypoints, front_idx, post_idx,
        back_indices, knee_indices, index_frame, fl2_ref_vector
    )

    # Copy auxiliary files
    for fname in ["constants.py", "skeleton.py",
                  "init_proba_missing_indep_keypoints.csv",
                  "init_proba_missing_indep_keypoints.txt",
                  "length_proba_missing_indep_keypoints.csv",
                  "length_proba_missing_set_keypoints.csv"]:
        src = os.path.join(clb_path, fname)
        dst = os.path.join(out_path,  fname)
        if os.path.exists(src):
            shutil.copy(src, dst)
            print(f"Copied {fname}")

    # Annotate constants.py
    with open(os.path.join(out_path, "constants.py"), "a") as f:
        f.write(f"\n# Derived from  : {CLB_DATASET_NAME}\n")
        f.write(f"# FL2 reference : {FL2_DATASET_NAME}\n")
        f.write(f"# Baked transform : Rodrigues pitch rotation ONLY (Raw coordinates maintained)\n")
        f.write(f"# Runtime transforms: VI + NormalizeCube (+ AddMissing, Swap as usual)\n")
        f.write(f"# VI MUST be applied at training time (same as FL2)\n")
        f.write(f"# FL2 ref vector (computed after VI on FL2 data): {fl2_ref_vector.tolist()}\n")

    print(f"\n✅  New dataset written to: {out_path}")
    print("At training time: apply VI + NormalizeCube (+ AddMissing/Swap) as usual.")
    print("This is identical to FL2 runtime transform pipeline.")


if __name__ == "__main__":
    main()