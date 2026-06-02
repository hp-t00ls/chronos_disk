"""
create_rotated_clb_dataset.py

Creates a pitch-corrected version of the CLB dataset so that its orientation
matches FL2 when both are later processed through the standard VI+NormalizeCube
training pipeline.

Per-sample pipeline (what is BAKED INTO the saved .npz):
    raw -> Rodrigues(v_clb_raw, fl2_ref_vector_raw)

At training time, apply as usual:
    stored -> ViewInvariant -> NormalizeCube (+ AddMissing, Swap, etc.)

FL2 reference vector is computed directly on raw FL2 data:
    FL2 raw -> extract back->knee unit vector -> mean over samples

ViewInvariant and NormalizeCube are intentionally NOT included here:
  - they should remain runtime transforms for consistency with FL2

Usage:
    python create_rotated_clb_dataset.py
"""

import os
import shutil
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
ROOT_PATH        = "/home/hippolyte/projects/my_DISK"
CLB_DATASET_NAME = "INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper"
FL2_DATASET_NAME = "INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper"
OUT_DATASET_NAME = "INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_rotated_raw"

BACK_KEYPOINTS = ["left_back",  "right_back"]
KNEE_KEYPOINTS = ["left_knee",  "right_knee"]

N_FL2_SAMPLES = 2000

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def read_constants(dataset_path):
    ns = {}
    with open(os.path.join(dataset_path, "constants.py")) as f:
        exec(f.read(), ns)
    return ns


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
# STEP 1 – Compute FL2 reference vector directly on raw data
# ─────────────────────────────────────────────────────────────────────────────

def compute_fl2_reference_vector(fl2_path, keypoints, back_indices, knee_indices,
                                  index_frame, n_samples=N_FL2_SAMPLES):
    print(f"\n── Computing FL2 reference vector (raw, no VI, no NormalizeCube) ──")

    fp          = os.path.join(fl2_path, "train_dataset_w-0-nans.npz")
    data        = np.load(fp)
    X           = data["X"]
    N, T, _     = X.shape
    n_keypoints = len(keypoints)
    indices     = np.random.permutation(N)[:min(n_samples, N)]

    vectors = []
    for i in indices:
        sample = X[i].reshape(T, n_keypoints, 3).astype(np.float64)
        v      = get_back_knee_vector(sample, back_indices, knee_indices, index_frame)
        if v is not None:
            vectors.append(v)

    vectors  = np.array(vectors)
    mean_vec = np.mean(vectors, axis=0)
    mean_vec /= np.linalg.norm(mean_vec)

    print(f"  Collected {len(vectors)} valid FL2 vectors out of {len(indices)} samples")
    print(f"  FL2 mean back->knee unit vector (raw): {mean_vec}")

    return mean_vec


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 – Process one CLB sample (Rodrigues on raw, no VI)
# ─────────────────────────────────────────────────────────────────────────────

def process_sample(x_raw, back_indices, knee_indices, index_frame, fl2_ref_vector):
    """
    raw -> Rodrigues rotation toward fl2_ref_vector
    VI and NormalizeCube are intentionally left out — applied at training time.
    """
    v_clb = get_back_knee_vector(x_raw, back_indices, knee_indices, index_frame)

    if v_clb is None:
        return x_raw.copy()  # fully NaN – return as-is

    R        = rodrigues_rotation(v_clb, fl2_ref_vector)
    x_flat   = x_raw.reshape(-1, 3)
    nan_mask = np.any(np.isnan(x_flat), axis=1)
    x_rot    = x_flat.copy()
    x_rot[~nan_mask] = (R @ x_flat[~nan_mask].T).T

    return x_rot.reshape(x_raw.shape)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 – Process all CLB splits
# ─────────────────────────────────────────────────────────────────────────────

def process_dataset(clb_path, out_path, keypoints, back_indices, knee_indices,
                    index_frame, fl2_ref_vector):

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
                    sample    = X[i].reshape(T, n_keypoints, 3).astype(np.float64)

                    # Detect fulllength -1 padding
                    is_padded = np.all(sample == -1, axis=(1, 2))
                    valid_T   = int(np.sum(~is_padded))

                    if valid_T == 0:
                        X_out[i] = X[i]
                        n_skipped += 1
                        continue

                    sample_valid = sample[:valid_T].copy()
                    sample_valid[sample_valid == -1] = np.nan

                    try:
                        out_valid = process_sample(
                            sample_valid, back_indices, knee_indices,
                            index_frame, fl2_ref_vector,
                        )
                    except Exception as e:
                        print(f"    [WARN] sample {i}: {e}")
                        out_valid  = sample_valid
                        n_skipped += 1

                    # Restore -1 padding for fulllength files
                    out_padded           = np.full((T, n_keypoints, 3), -1.0)
                    out_padded[:valid_T] = out_valid
                    X_out[i]             = out_padded.reshape(T, n_keypoints * 3)

                    if (i + 1) % 500 == 0:
                        print(f"  {i+1}/{N} done ...")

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

    back_indices = [keypoints.index(k) for k in BACK_KEYPOINTS if k in keypoints]
    knee_indices = [keypoints.index(k) for k in KNEE_KEYPOINTS if k in keypoints]

    if not back_indices:
        raise ValueError(f"None of {BACK_KEYPOINTS} found in {keypoints}")
    if not knee_indices:
        raise ValueError(f"None of {KNEE_KEYPOINTS} found in {keypoints}")

    print(f"Back keypoints : {[keypoints[i] for i in back_indices]}")
    print(f"Knee keypoints : {[keypoints[i] for i in knee_indices]}")

    # Step 1: FL2 reference vector on raw data
    fl2_ref_vector = compute_fl2_reference_vector(
        fl2_path, keypoints, back_indices, knee_indices, index_frame,
    )

    # Step 2: process all CLB splits
    process_dataset(
        clb_path, out_path, keypoints, back_indices, knee_indices,
        index_frame, fl2_ref_vector,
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
        f.write(f"# Baked transforms : Rodrigues pitch rotation on raw coordinates\n")
        f.write(f"# Runtime transforms: ViewInvariant -> NormalizeCube (+ AddMissing, Swap as usual)\n")
        f.write(f"# FL2 ref vector (raw): {fl2_ref_vector.tolist()}\n")

    print(f"\n✅  New dataset written to: {out_path}")
    print("At training time: apply ViewInvariant -> NormalizeCube (+ AddMissing/Swap) as usual.")


if __name__ == "__main__":
    main()