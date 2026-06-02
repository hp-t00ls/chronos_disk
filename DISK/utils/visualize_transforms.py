import torch
import numpy as np
import os
import argparse
import plotly.graph_objects as go
from omegaconf import OmegaConf
import warnings
import seaborn as sns
import traceback

warnings.filterwarnings("ignore")

# --- IMPORTS ---
from DISK.utils.dataset_utils import load_datasets
from DISK.utils.utils import read_constant_file

# Import Standard Transforms
from DISK.utils.transforms import Normalize, ViewInvariant as StandardVI, NormalizeCube

# Import Fixed Transforms (Aliased to avoid naming conflicts)
from DISK.utils.transforms_fixed_VI import ViewInvariant as FixedVI

# Import VI + Rodrigues Rotation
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
OUTPUT_DIR = "/home/hippolyte/projects/my_DISK/results/big_picture/visu_transforms"
ROOT_PATH = "/home/hippolyte/projects/my_DISK"
DATASETS_BASE_DIR = "/home/hippolyte/projects/my_DISK/datasets"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- [TOGGLE] Visualization Mode ---
# True:  Plot ONE point per keypoint (Mean position across all samples/times) -> "Mean Skeleton"
# False: Plot ALL points from all frames/samples -> "Probability Cloud"
AVERAGE_ACROSS_SAMPLES = False 
REPRESENTATION_MODE = False # If True, compress the vertical axis for better visualization
SELECTED_KEYPOINTS = None # Example: ['Head', 'HandL', 'HandR'] or None for all
# -----------------------------------

# Dataset & Model (Model used only for finding config/constants)
DATASET_PATH = "INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_rotated_no_baked_VI" # Change this to your dataset path

SAMPLES = 50 # Number of trajectories to process

# ==========================================
# EXTRACTION LOGIC
# ==========================================
def load_constants(dataset_path):
    return read_constant_file(os.path.join(dataset_path,'constants.py'))

def extract_points(dataset_path, num_samples, average_mode, use_vi=False, use_vi_fixed=False, use_vi_rot=False, use_nc=False, export_coord=False):
    const = load_constants(dataset_path)
    dataset_name = dataset_path.split('datasets/')[-1]

    transform_list = []

    # Find the indices dynamically to prevent hardcoding errors
    front_idx = const.KEYPOINTS.index('back') if 'back' in const.KEYPOINTS else 0
    post_idx = const.KEYPOINTS.index('hip') if 'hip' in const.KEYPOINTS else 1

    if use_vi and use_vi_fixed:
        print("  [WARNING] Both --VI and --VI-fixed were requested. Defaulting to --VI-fixed.")
        use_vi = False
    if use_vi and use_vi_rot:
        print("  [WARNING] Both --VI and --VI-rot were requested. Defaulting to --VI-rot.")
        use_vi = False
    if use_vi_fixed and use_vi_rot:
        print("  [WARNING] Both --VI-fixed and --VI-rot were requested. Defaulting to --VI-rot.")
        use_vi_fixed = False

    # Add ViewInvariant variants
    if use_vi:
        print(f"  + Adding STANDARD ViewInvariant transform")
        transform_list.append(StandardVI(proba=1, divider=const.DIVIDER, verbose=0,
                                         index_frame=int(const.SEQ_LENGTH/2)))
    elif use_vi_fixed:
        print(f"  + Adding FIXED ViewInvariant transform")
        transform_list.append(FixedVI(proba=1, divider=const.DIVIDER, verbose=0,
                                      index_frame=int(const.SEQ_LENGTH/2),
                                      front_idx=front_idx,
                                      post_idx=post_idx,
                                      outputdir=None))
    elif use_vi_rot:
        print(f"  + Adding ViewInvariant + Rodrigues rotation transform")
        back_indices = [const.KEYPOINTS.index(k) for k in BACK_KEYPOINTS if k in const.KEYPOINTS]
        knee_indices = [const.KEYPOINTS.index(k) for k in KNEE_KEYPOINTS if k in const.KEYPOINTS]
        index_frame = int(const.SEQ_LENGTH / 2)
        
        fl2_path = os.path.join(DATASETS_BASE_DIR, FL2_DATASET)
        clb_path = dataset_path
        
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

    # Add NormalizeCube
    if use_nc:
        print(f"  + Adding NormalizeCube transform")
        transform_list.append(NormalizeCube(proba=1, divider=const.DIVIDER, verbose=0, outputdir=None))
    
    print(f"Loading {dataset_name}...")
    ds, _, _ = load_datasets(dataset_name, const, transform=transform_list, 
                             dataset_type='supervised', suffix='_w-0-nans', root_path=ROOT_PATH)
    
    if len(ds) == 0: return {}, [], transform_list, []

    indices = np.random.permutation(len(ds))[:min(num_samples, len(ds))]
    
    # Store points per keypoint for 3D plot
    kp_data = {kp: [] for kp in const.KEYPOINTS}
    
    # Store rows for TSV export
    tsv_rows = []
    
    print(f"Extracting data from {len(indices)} samples (Mode: Average={average_mode})...")
    print(f"Dataset size: {len(ds)} | Sample keys: {ds[0].keys() if len(ds) > 0 else 'N/A'}")
    
    extracted_count = 0
    
    for idx in indices:
        try:
            sample = ds[idx]
            
            # Extract data: prefer x_supp if available, else use X
            if 'x_supp' in sample and isinstance(sample['x_supp'], (list, tuple)) and len(sample['x_supp']) > 0: 
                x = sample['x_supp'][-1]
            elif 'X' in sample: 
                x = sample['X']
            else: 
                continue
            
            if isinstance(x, torch.Tensor): x = x.detach().cpu().numpy()
            elif isinstance(x, list):
                try:
                    x = np.array(x, dtype=np.float64)
                except ValueError:
                    continue  # skip ragged samples silently
            
            # Ensure proper shape
            if x.ndim == 2:
                # If (T, F) where F = K*3, reshape to (T, K, 3)
                T, F = x.shape
                if F % 3 == 0:
                    K = F // 3
                    x = x.reshape(T, K, 3)
            
            # Skip frame range slicing here - will be applied after concatenation
            if x.shape[0] == 0:
                continue  # Skip if empty
            
            extracted_count += 1
            
            # x shape: (Time, Keypoints, 3)
            if x.ndim != 3 or x.shape[2] != 3:
                print(f"    [Skip] Sample {idx}: invalid shape {x.shape}")
                extracted_count -= 1
                continue
            
            if average_mode:
                # Collapse Time -> (Keypoints, 3)
                x_mean = np.nanmean(x, axis=0) 
                for k, kp_name in enumerate(const.KEYPOINTS):
                    if np.sum(np.abs(x_mean[k])) > 1e-5:
                        kp_data[kp_name].append(x_mean[k])
                        if export_coord:
                            # Format: Sample_ID, Keypoint, X, Y, Z
                            tsv_rows.append(f"{idx}\t{kp_name}\t{x_mean[k][0]:.6f}\t{x_mean[k][1]:.6f}\t{x_mean[k][2]:.6f}")
            else:
                for k, kp_name in enumerate(const.KEYPOINTS):
                    if SELECTED_KEYPOINTS is not None and kp_name not in SELECTED_KEYPOINTS:
                        continue
                    trace = x[:, k, :]
                    valid_mask = np.sum(np.abs(trace), axis=1) > 1e-5
                    valid_points = trace[valid_mask]
                    if len(valid_points) > 0:
                        kp_data[kp_name].append(valid_points)
                    
                    if export_coord:
                        # Format: Sample_ID, Keypoint, Frame, X, Y, Z
                        for frame_idx, is_valid in enumerate(valid_mask):
                            if is_valid:
                                pt = trace[frame_idx]
                                tsv_rows.append(f"{idx}\t{kp_name}\t{frame_idx}\t{pt[0]:.6f}\t{pt[1]:.6f}\t{pt[2]:.6f}")

        except Exception as e:
            traceback.print_exc()
            continue
    
    print(f"✓ Successfully extracted {extracted_count} samples")
    
    # Debug: show what we have
    print(f"  kp_data populated: {sum(1 for v in kp_data.values() if v)} keypoints with data")
    
    # Finalize Data
    final_output = {}
    
    if average_mode:
        for kp, coords_list in kp_data.items():
            if coords_list:
                final_output[kp] = np.mean(np.stack(coords_list), axis=0).reshape(1, 3)
    else:
        for kp, list_of_arrays in kp_data.items():
            if list_of_arrays:
                try:
                    final_output[kp] = np.concatenate(list_of_arrays, axis=0)
                except Exception as e:
                    print(f"  [Warning] Failed to concatenate {kp}: {e}")
                    continue
    
    print(f"  Final output: {len(final_output)} keypoints with concatenated data")
            
    return final_output, const.KEYPOINTS, transform_list, tsv_rows

# ==========================================
# PLOTTING
# ==========================================
def plot_3d(data_dict, keypoint_names, dataset_path, average_mode, transform_list, num_samples):
    mode_str = "Mean Skeleton" if average_mode else "Raw Cloud"
    print(f"Generating Interactive 3D Plot ({mode_str})...")
    
    dataset_name = dataset_path.split('datasets/')[-1]

    fig = go.Figure()

    # Dynamic Color Pairing Logic
    def get_base_name(kp):
        return kp.lower().replace('left', '').replace('right', '').strip('_ ')
        
    unique_bases = sorted(set(get_base_name(kp) for kp in keypoint_names))
    palette = sns.color_palette("turbo", len(unique_bases)).as_hex()
    
    color_map = {}
    for kp in keypoint_names:
        base = get_base_name(kp)
        base_index = unique_bases.index(base)
        color_map[kp] = palette[base_index]
    
    for i, kp in enumerate(keypoint_names):
        if kp not in data_dict: continue
        
        points = data_dict[kp]
        
        if not average_mode and len(points) > 3000:
            indices = np.random.choice(len(points), 3000, replace=False)
            points = points[indices]

        marker_size = 8 if average_mode else 2
        opacity = 1.0 if average_mode else 0.6
        symbol = 'diamond' if average_mode else 'circle'

        fig.add_trace(go.Scatter3d(
            x=points[:, 0], y=points[:, 1], z=points[:, 2],
            mode='markers+text' if average_mode else 'markers',
            name=kp,
            text=[kp] if average_mode else None,
            textposition="top center",
            textfont=dict(size=10, color="black"),
            marker=dict(
                size=marker_size,
                color=color_map[kp],
                symbol=symbol,
                opacity=opacity
            ),
            hovertemplate=f"<b>{kp}</b><br>x: %{{x:.2f}}<br>y: %{{y:.2f}}<br>z: %{{z:.2f}}"
        ))

    scene_settings = dict(
        xaxis_title='X', yaxis_title='Y', zaxis_title='Z',
        xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="lightgray", showbackground=True),
        yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="lightgray", showbackground=True),
        zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="lightgray", showbackground=True),
    )

    if REPRESENTATION_MODE:
        scene_settings.update(dict(
            aspectmode='manual', 
            aspectratio=dict(x=1, y=1, z=3) 
        ))
    else:
        scene_settings.update(dict(aspectmode='data'))

    if average_mode and len(data_dict) > 1:
        all_coords = np.concatenate(list(data_dict.values()), axis=0)
        centroid = np.mean(all_coords, axis=0)
        
        for i, kp in enumerate(keypoint_names):
            if kp in data_dict:
                pt = data_dict[kp][0]
                fig.add_trace(go.Scatter3d(
                    x=[centroid[0], pt[0]], y=[centroid[1], pt[1]], z=[centroid[2], pt[2]],
                    mode='lines',
                    line=dict(color=color_map[kp], width=2),
                    opacity=0.3,
                    showlegend=False,
                    hoverinfo='skip'
                ))

    # Naming Logic Based on Applied Transforms
    if any(isinstance(t, ViewInvariant_Rotation) for t in transform_list):
        mode_str += " + ViewInvariant (Rodrigues Rotation)"
    elif any(isinstance(t, StandardVI) for t in transform_list):
        mode_str += " + ViewInvariant (Standard)"
    elif any(isinstance(t, FixedVI) for t in transform_list):
        mode_str += " + ViewInvariant (Fixed)"
    if any(isinstance(t, NormalizeCube) for t in transform_list):
        mode_str += " + NormalizeCube"

    if SELECTED_KEYPOINTS is not None:
        mode_str += f" (Filtered: {SELECTED_KEYPOINTS})"
    
    fname_parts = []
    if any(isinstance(t, ViewInvariant_Rotation) for t in transform_list):
        fname_parts.append("ViewInvariant_Rodrigues")
    elif any(isinstance(t, StandardVI) for t in transform_list):
        fname_parts.append("ViewInvariant")
    elif any(isinstance(t, FixedVI) for t in transform_list):
        fname_parts.append("Fixed_ViewInvariant")
    if any(isinstance(t, NormalizeCube) for t in transform_list):
        fname_parts.append("NormalizeCube")
        
    fname_suffix = "_".join(fname_parts) if fname_parts else ""
    
    fig.update_layout(
        title=f"{mode_str}: {dataset_name}<br>({num_samples} Samples)",
        scene=scene_settings,
        margin=dict(r=0, b=0, l=0, t=80),
        legend=dict(itemsizing='constant', title="Keypoints", yanchor="top", y=0.9, xanchor="left", x=0.05)
    )
    fname = f"viz_{fname_suffix}_{num_samples}_samples_{'mean' if average_mode else 'cloud'}_{dataset_name.replace('/', '_')}.html" if fname_suffix else f"viz_{num_samples}_samples_{'mean' if average_mode else 'cloud'}_{dataset_name.replace('/', '_')}.html"
    out_file = os.path.join(OUTPUT_DIR, fname)
    fig.write_html(out_file)
    print(f"✅ Saved HTML to: {os.path.abspath(out_file)}")

# ==========================================
# MAIN
# ==========================================
if __name__ == "__main__":
    
    # Helper to support both standalone flags `--VI` and explicit bools `--VI True`
    str2bool = lambda x: str(x).lower() in ('true', '1', 'yes')

    parser = argparse.ArgumentParser(description="Visualize transform effects on skeleton data in 3D")
    parser.add_argument('--dataset', type=str, default=DATASET_PATH,
                       help=f"Dataset path (default: {DATASET_PATH})")
    parser.add_argument('--samples', type=int, default=SAMPLES,
                       help=f"Number of samples to process (default: {SAMPLES})")
    parser.add_argument('--average', action='store_true', default=AVERAGE_ACROSS_SAMPLES,
                       help="Display mean skeleton (default: probability cloud)")
    
    parser.add_argument('--VI', type=str2bool, nargs='?', const=True, default=False,
                       help="Apply standard ViewInvariant transform")
    parser.add_argument('--VI-fixed', type=str2bool, nargs='?', const=True, default=False,
                       help="Apply FIXED ViewInvariant transform")
    parser.add_argument('--VI-rot', type=str2bool, nargs='?', const=True, default=False,
                       help="Apply ViewInvariant + Rodrigues pitch correction")
    parser.add_argument('--NC', type=str2bool, nargs='?', const=True, default=False,
                       help="Apply NormalizeCube transform")
    
    # NEW FLAG FOR TSV COORDINATES EXPORT
    parser.add_argument('--coord', type=str2bool, nargs='?', const=True, default=False,
                       help="Export coordinates for each sample to a TSV file")
    
    args = parser.parse_args()
    
    # --- DATASET BASE DIR INTEGRATION ---
    if not os.path.isabs(args.dataset):
        args.dataset = os.path.join(DATASETS_BASE_DIR, args.dataset)
    # ------------------------------------

    data, kp_names, transform_list, tsv_rows = extract_points(
        args.dataset, 
        args.samples, 
        args.average, 
        use_vi=args.VI, 
        use_vi_fixed=args.VI_fixed,
        use_vi_rot=args.VI_rot,
        use_nc=args.NC,
        export_coord=args.coord
    )
    
    if len(data) == 0:
        print("❌ No data found.")
    else:
        plot_3d(data, kp_names, args.dataset, args.average, transform_list, args.samples)

        # Export TSV if requested
        if args.coord and tsv_rows:
            fname_parts = []
            if args.VI_rot: fname_parts.append("ViewInvariant_Rodrigues")
            elif args.VI: fname_parts.append("ViewInvariant")
            elif args.VI_fixed: fname_parts.append("Fixed_ViewInvariant")
            if args.NC: fname_parts.append("NormalizeCube")
            fname_suffix = "_".join(fname_parts) if fname_parts else "raw"
            
            dataset_name = args.dataset.split('datasets/')[-1].replace('/', '_')
            mode_str = 'mean' if args.average else 'cloud'
            tsv_name = f"coords_{fname_suffix}_{args.samples}_samples_{mode_str}_{dataset_name}.tsv"
            tsv_path = os.path.join(OUTPUT_DIR, tsv_name)
            
            with open(tsv_path, "w") as f:
                # Dynamic header based on mode
                if args.average:
                    f.write("Sample_ID\tKeypoint\tX\tY\tZ\n")
                else:
                    f.write("Sample_ID\tKeypoint\tFrame\tX\tY\tZ\n")
                f.write("\n".join(tsv_rows))
                
            print(f"✅ Saved TSV to: {os.path.abspath(tsv_path)}")