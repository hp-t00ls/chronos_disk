"""
Visualize skeleton joint pairs as line plots across time.
Same as visu_skeleton_trajectories.py but supports the
ViewInvariant + Rodrigues rotation transform from
transforms_fixed_VI_with_rotation.py.

Usage:
    python visu_skeleton_trajectories_with_rotation.py --VI-rot True --NC True
"""

import torch
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
import warnings
import seaborn as sns
import traceback
import logging

warnings.filterwarnings("ignore")

# Configure logging to show INFO level messages
logging.basicConfig(level=logging.INFO, format='%(message)s')

# --- IMPORTS ---
from DISK.utils.dataset_utils import load_datasets
from DISK.utils.utils import read_constant_file
from DISK.utils.transforms import ViewInvariant, NormalizeCube
from DISK.utils.transforms_fixed_VI import ViewInvariant as ViewInvariant_Fixed

# Import the new VI+Rodrigues transform and its R computation helper
from DISK.utils.transforms_fixed_VI_with_rotation import (
    ViewInvariant as ViewInvariant_Rotation,
    compute_rodrigues_R,
    BACK_KEYPOINTS,
    KNEE_KEYPOINTS,
    FL2_DATASET,
)

# ==========================================
# CONFIGURATION
# ==========================================
OUTPUT_DIR      = "/home/hippolyte/projects/my_DISK/results/big_picture/visu_skeleton_trajectories"
ROOT_PATH       = "/home/hippolyte/projects/my_DISK"
DATASETS_BASE_DIR = "/home/hippolyte/projects/my_DISK/datasets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEFAULT_DATASET = "INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper"


# ==========================================
# SKELETON PAIR DETECTION
# ==========================================
def infer_skeleton_pairs(keypoint_names):
    pairs = []
    base_names = set()
    for kp in keypoint_names:
        base = kp.lower().replace('_left','').replace('_right','').replace('left','').replace('right','')
        base_names.add(base)
    for base in base_names:
        lefts  = sorted([kp for kp in keypoint_names if base in kp.lower() and 'left'  in kp.lower()])
        rights = sorted([kp for kp in keypoint_names if base in kp.lower() and 'right' in kp.lower()])
        for l, r in zip(lefts, rights):
            pairs.append((l, r))
    anatomical = [
        ('back','hip'), ('back','head'),
        ('shoulder_left','elbow_left'), ('elbow_left','hand_left'),
        ('shoulder_right','elbow_right'), ('elbow_right','hand_right'),
        ('hip','knee_left'), ('knee_left','ankle_left'),
        ('hip','knee_right'), ('knee_right','ankle_right'),
    ]
    for kp1, kp2 in anatomical:
        if kp1 in keypoint_names and kp2 in keypoint_names:
            if (kp1, kp2) not in pairs and (kp2, kp1) not in pairs:
                pairs.append((kp1, kp2))
    return pairs or None


# ==========================================
# CONSTANTS
# ==========================================
def load_constants(dataset_path):
    return read_constant_file(os.path.join(dataset_path, 'constants.py'))


# ==========================================
# DATA EXTRACTION
# ==========================================
def extract_skeleton_sequence(dataset_path, npz_filename,
                               use_vi=False, use_vi_fixed=False,
                               use_vi_rot=False, use_nc=False, use_clipped=False):
    const        = load_constants(dataset_path)
    dataset_name = dataset_path.split('datasets/')[-1]
    
    # If use_clipped is True, use the clipped training dataset instead of full-length
    if use_clipped:
        npz_filename = npz_filename.replace('fulllength_', '')
    
    npz_path     = os.path.join(dataset_path, npz_filename)

    if not os.path.exists(npz_path):
        print(f"❌ NPZ file not found: {npz_path}")
        return None, None, None, []

    print(f"Loading {dataset_name} from {npz_filename}...")

    front_idx = const.KEYPOINTS.index('back') if 'back' in const.KEYPOINTS else 0
    post_idx  = const.KEYPOINTS.index('hip')  if 'hip'  in const.KEYPOINTS else 1
    index_frame = int(const.SEQ_LENGTH / 2)

    transform_list = []

    if use_vi and use_vi_fixed:
        print("  [WARNING] Both --VI and --VI-fixed requested. Using --VI-fixed.")
        use_vi = False
    if use_vi and use_vi_rot:
        print("  [WARNING] Both --VI and --VI-rot requested. Using --VI-rot.")
        use_vi = False
    if use_vi_fixed and use_vi_rot:
        print("  [WARNING] Both --VI-fixed and --VI-rot requested. Using --VI-rot.")
        use_vi_fixed = False

    if use_vi:
        print("  + Adding ViewInvariant (original)")
        transform_list.append(ViewInvariant(
            proba=1, divider=const.DIVIDER, verbose=0,
            index_frame=index_frame))

    elif use_vi_fixed:
        print("  + Adding ViewInvariant (fixed)")
        transform_list.append(ViewInvariant_Fixed(
            proba=1, divider=const.DIVIDER, verbose=0,
            index_frame=index_frame,
            front_idx=front_idx, post_idx=post_idx, outputdir=None))

    elif use_vi_rot:
        print("  + Adding ViewInvariant + Rodrigues rotation (fixed VI + pitch correction)")
        back_indices = [const.KEYPOINTS.index(k) for k in BACK_KEYPOINTS if k in const.KEYPOINTS]
        knee_indices = [const.KEYPOINTS.index(k) for k in KNEE_KEYPOINTS if k in const.KEYPOINTS]
        fl2_path     = os.path.join(DATASETS_BASE_DIR, FL2_DATASET)
        clb_path     = dataset_path

        rodrigues_R = compute_rodrigues_R(
            fl2_path     = fl2_path,
            clb_path     = clb_path,
            keypoints    = const.KEYPOINTS,
            front_idx    = front_idx,
            post_idx     = post_idx,
            back_indices = back_indices,
            knee_indices = knee_indices,
            index_frame  = index_frame,
        )
        transform_list.append(ViewInvariant_Rotation(
            proba=1, divider=const.DIVIDER, verbose=0,
            index_frame=index_frame,
            front_idx=front_idx, post_idx=post_idx,
            outputdir=None,
            rodrigues_R=rodrigues_R,
        ))

    if use_nc:
        print("  + Adding NormalizeCube")
        transform_list.append(NormalizeCube(
            proba=1, divider=const.DIVIDER, verbose=0, outputdir=None))

    try:
        data         = np.load(npz_path, allow_pickle=True)
        all_data     = data['X']
        print(f"✓ Loaded data with shape: {all_data.shape}")

        # reshape to list of (T, K, 3) samples
        N, T, flat   = all_data.shape
        n_keypoints  = flat // 3
        all_sequences = [all_data[i].reshape(T, n_keypoints, 3) for i in range(N)]

        skeleton_pairs = infer_skeleton_pairs(const.KEYPOINTS)
        if skeleton_pairs:
            print(f"✓ Detected {len(skeleton_pairs)} skeleton joint pairs")

        if transform_list:
            print(f"\n⚙️  Applying {len(transform_list)} transform(s) per sample...")
            transformed = []
            kwargs = {'min_sample': np.zeros(3), 'max_sample': np.ones(3),
                      'verbose_sample': False, 'skeleton_graph': None}
            for i, sample in enumerate(all_sequences):
                s = np.copy(sample)
                for t in transform_list:
                    s, _, kwargs = t(s, x_supp=(), **kwargs)
                transformed.append(s)
                if (i + 1) % 500 == 0:
                    print(f"  ✓ {i+1}/{N}")
            all_sequences = np.concatenate(transformed, axis=0)
        else:
            all_sequences = np.concatenate(all_sequences, axis=0)

        return all_sequences, const.KEYPOINTS, skeleton_pairs, transform_list

    except Exception:
        print("❌ Error loading NPZ file")
        traceback.print_exc()
        return None, None, None, []


# ==========================================
# PLOTTING
# ==========================================
def plot_timeseries_per_axis(data, keypoint_names, skeleton_pairs,
                              dataset_path, frame_start=None, frame_end=None, transform_list=None, use_clipped=False):
    if transform_list is None:
        transform_list = []

    dataset_name = dataset_path.split('datasets/')[-1]
    
    # Handle frame slicing
    if frame_start is None:
        frame_start = 0
    if frame_end is not None:
        data = data[frame_start:frame_end]
    else:
        data = data[frame_start:]

    time_steps  = data.shape[0]
    time_frames = np.arange(time_steps)
    palette     = sns.color_palette("tab10", len(keypoint_names))
    color_map   = {kp: palette[i] for i, kp in enumerate(sorted(keypoint_names))}

    # Determine which transforms were applied
    transform_names = []
    if any(isinstance(t, ViewInvariant_Rotation) for t in transform_list): 
        transform_names.append("VI-Rot")
    elif any(isinstance(t, ViewInvariant_Fixed) for t in transform_list): 
        transform_names.append("VI-Fixed")
    elif any(isinstance(t, ViewInvariant) for t in transform_list): 
        transform_names.append("VI")
    if any(isinstance(t, NormalizeCube) for t in transform_list): 
        transform_names.append("NormCube")
    
    transforms_str = " + ".join(transform_names) if transform_names else "No transforms"

    fig, axes = plt.subplots(3, 1, figsize=(18, 14))

    for ax_idx, (dim, dim_name) in enumerate([(0,'X'), (1,'Y'), (2,'Z')]):
        ax = axes[ax_idx]

        has_any_nan = np.zeros(time_steps, dtype=bool)
        for kp_idx in range(data.shape[1]):
            has_any_nan |= np.isnan(data[:, kp_idx, dim])

        nan_transitions = np.diff(has_any_nan.astype(int))
        nan_starts = np.where(nan_transitions == 1)[0] + 1
        nan_ends   = np.where(nan_transitions == -1)[0] + 1
        if has_any_nan[0]:  nan_starts = np.concatenate([[0], nan_starts])
        if has_any_nan[-1]: nan_ends   = np.concatenate([nan_ends, [time_steps]])

        for start, end in zip(nan_starts, nan_ends):
            ax.axvspan(time_frames[start], time_frames[min(end, time_steps-1)],
                       alpha=0.2, color='red')

        for kp_idx, kp_name in enumerate(keypoint_names):
            ax.plot(time_frames, data[:, kp_idx, dim],
                    color=color_map[kp_name], label=kp_name, linewidth=2.5, alpha=0.85)

        ax.set_xlabel('Time (frames)', fontsize=11)
        ax.set_ylabel(f'{dim_name} Coordinate', fontsize=11)
        ax.set_title(f'{dim_name} Coordinate Across Time (All Samples Concatenated)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

    # Build frame window string
    if frame_end is not None:
        frame_window = f"Frames {frame_start}-{frame_end}"
    else:
        frame_window = f"Frames {frame_start}* (to end)"
    
    plt.suptitle(f"Keypoint Trajectories (Time-Series): {dataset_name}\n"
                 f"Transforms: {transforms_str} | Window: {frame_window} | Total Time Steps: {time_steps}",
                 fontsize=14, y=1.00)
    plt.tight_layout()

    # build filename suffix from transforms
    parts = []
    if any(isinstance(t, ViewInvariant_Rotation) for t in transform_list): parts.append("VI-rot")
    elif any(isinstance(t, ViewInvariant_Fixed)  for t in transform_list): parts.append("VI-fixed")
    elif any(isinstance(t, ViewInvariant)         for t in transform_list): parts.append("VI")
    if any(isinstance(t, NormalizeCube) for t in transform_list): parts.append("NC")
    if use_clipped: parts.append("clipped")
    suffix = "_".join(parts)

    # Build frame range string for filename
    if frame_start == 0 and frame_end is None:
        frame_str = "all_frames"
    elif frame_end is not None:
        frame_str = f"f{frame_start}-{frame_end}"
    else:
        frame_str = f"f{frame_start}_to_end"
    
    fname = f"timeseries_xyz_{suffix}_{dataset_name.replace('/','_')}_{frame_str}.png" if suffix \
            else f"timeseries_xyz_{dataset_name.replace('/','_')}_{frame_str}.png"

    out_file = os.path.join(OUTPUT_DIR, fname)
    plt.savefig(out_file, dpi=150, bbox_inches='tight')
    print(f"✅ Saved to: {os.path.abspath(out_file)}")
    plt.close()


# ==========================================
# FRAME RANGE PARSING
# ==========================================
def parse_frame_range(frame_spec):
    """
    Parse frame specification into (start, end) tuple.
    
    Formats:
      'all'        -> (0, None) for all frames
      '5000'       -> (0, 5000) for first 5000 frames
      '5000-10000' -> (5000, 10000) for frames 5000 to 10000
      '5000*'      -> (5000, None) for frames 5000 to end
    """
    if frame_spec.lower() in ('all', '*'):
        return (0, None)
    
    if '*' in frame_spec:
        # Format: '5000*' means 5000 to end
        if frame_spec.endswith('*'):
            start = int(frame_spec[:-1])
            return (start, None)
        else:
            raise ValueError(f"Invalid frame spec: {frame_spec}")
    
    if '-' in frame_spec:
        # Format: '5000-10000' means 5000 to 10000
        parts = frame_spec.split('-')
        if len(parts) != 2:
            raise ValueError(f"Invalid range format: {frame_spec}")
        start, end = int(parts[0]), int(parts[1])
        return (start, end)
    
    # Simple integer: first N frames
    return (0, int(frame_spec))


# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=DEFAULT_DATASET)
    parser.add_argument('--f', type=str, default='all',
                        help="Frame range: 'all' for all, '5000' for first 5000, '5000-10000' for range, '5000*' for 5000 to end")
    parser.add_argument('--VI',       type=lambda x: x.lower() in ('true','1','yes'), default=False)
    parser.add_argument('--VI-fixed', type=lambda x: x.lower() in ('true','1','yes'), default=False)
    parser.add_argument('--VI-rot',   type=lambda x: x.lower() in ('true','1','yes'), default=False,
                        help="Apply ViewInvariant + Rodrigues pitch correction")
    parser.add_argument('--NC',       type=lambda x: x.lower() in ('true','1','yes'), default=False)
    parser.add_argument('--clipped',  type=lambda x: x.lower() in ('true','1','yes'), default=False,
                        help="Use clipped training dataset instead of full-length raw sequences")
    args = parser.parse_args()

    try:
        frame_start, frame_end = parse_frame_range(args.f)
    except (ValueError, IndexError) as e:
        print(f"❌ Invalid --f value: {args.f}")
        print(f"   {e}")
        exit(1)

    DATASET_PATH    = os.path.join(DATASETS_BASE_DIR, args.dataset)
    DATASET_NPZ     = "train_fulllength_dataset_w-all-nans.npz"

    print("=" * 60)
    print("SKELETON TRAJECTORIES — VI + RODRIGUES ROTATION")
    print("=" * 60)

    data, kp_names, skeleton_pairs, transform_list = extract_skeleton_sequence(
        DATASET_PATH, DATASET_NPZ,
        use_vi      = args.VI,
        use_vi_fixed= args.VI_fixed,
        use_vi_rot  = args.VI_rot,
        use_nc      = args.NC,
        use_clipped = args.clipped,
    )

    if data is None:
        print("❌ Failed to extract skeleton sequence")
    else:
        print(f"\n✓ Data shape     : {data.shape}")
        print(f"✓ Total frames   : {data.shape[0]}")
        print(f"✓ NaN values     : {np.sum(np.isnan(data))}")
        
        # Compute and log mean and std for each axis
        mean_x = np.nanmean(data[:, :, 0])
        mean_y = np.nanmean(data[:, :, 1])
        mean_z = np.nanmean(data[:, :, 2])
        std_x = np.nanstd(data[:, :, 0])
        std_y = np.nanstd(data[:, :, 1])
        std_z = np.nanstd(data[:, :, 2])
        print(f"✓ Mean X         : {mean_x:.6f}")
        print(f"✓ Mean Y         : {mean_y:.6f}")
        print(f"✓ Mean Z         : {mean_z:.6f}")
        print(f"✓ Std dev X      : {std_x:.6f}")
        print(f"✓ Std dev Y      : {std_y:.6f}")
        print(f"✓ Std dev Z      : {std_z:.6f}")

        plot_timeseries_per_axis(
            data, kp_names, skeleton_pairs,
            DATASET_PATH, frame_start=frame_start, frame_end=frame_end,
            transform_list=transform_list, use_clipped=args.clipped,
        )