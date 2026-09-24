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
from DISK.utils.utils import read_constant_file, read_constants_from_h5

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
    constants_path = os.path.join(dataset_path, 'constants.py')
    if os.path.exists(constants_path):
        return read_constant_file(constants_path)
    # h5-format datasets store constants as root attrs instead of a constants.py file
    for h5_name in ('dataset_w-all-nans.h5', 'dataset_w-0-nans.h5'):
        h5_path = os.path.join(dataset_path, h5_name)
        if os.path.exists(h5_path):
            return read_constants_from_h5(h5_path)
    raise FileNotFoundError(f'Neither constants.py nor a dataset h5 file found in {dataset_path}')

def list_dataset_configs(dataset_path, root_path=None):
    """
    Returns the list of config names available in a dataset's train split (e.g. ['skeleton_00',
    'skeleton_01', ...] for a multi-skeleton h5 dataset like data_salad). For a legacy npz dataset
    or an h5 dataset with a single config, returns [None] -- a single implicit "config", meaning
    extract_points' legacy pooled path (config_name=None) is safe to use as-is.
    """
    const = load_constants(dataset_path)
    dataset_name = dataset_path.split('datasets/')[-1]
    root_path = root_path if root_path is not None else ROOT_PATH
    result = load_datasets(dataset_name, const, transform=[], dataset_type='supervised',
                           suffix='_w-0-nans', root_path=root_path, return_per_config=True)
    if len(result) != 4:
        return [None]
    train_ds_list = result[3]
    names = []
    for ds in train_ds_list:
        group_name = getattr(ds, 'group_name', None)
        names.append(group_name.split('/')[-1] if group_name else 'unknown_config')
    # de-duplicate while preserving order
    seen = set()
    unique_names = [n for n in names if not (n in seen or seen.add(n))]
    return unique_names if unique_names else [None]

def extract_points(dataset_path, num_samples, average_mode, use_vi=False, use_vi_fixed=False, use_vi_rot=False, use_nc=False, export_coord=False, root_path=None, config_name=None, seed=None):
    const = load_constants(dataset_path)
    dataset_name = dataset_path.split('datasets/')[-1]
    root_path = root_path if root_path is not None else ROOT_PATH
    divider = const.DIVIDER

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
    
    print(f"Loading {dataset_name}" + (f" [config: {config_name}]" if config_name else "") + "...")
    if config_name is not None:
        # Per-config sampling -- REQUIRED for multi-config h5 datasets (e.g. data_salad), where
        # different configs have different keypoint sets/counts/orders. Sampling from a single
        # config's own dataset (rather than the ConcatDataset across all configs) and using that
        # config's own keypoint_names avoids the crash/silent-mislabeling bug that pooling
        # everything under the dataset's global (first-config-only) const.KEYPOINTS caused.
        result = load_datasets(dataset_name, const, transform=transform_list,
                               dataset_type='supervised', suffix='_w-0-nans', root_path=root_path,
                               return_per_config=True)
        train_ds_list = result[3] if len(result) == 4 else []
        matches = [d for d in train_ds_list
                  if (getattr(d, 'group_name', '') or '').split('/')[-1] == config_name]
        if not matches:
            print(f"  [WARNING] Config '{config_name}' not found in {dataset_name}; skipping.")
            return {}, [], transform_list, [], divider
        ds = matches[0]
        keypoint_names = ds.keypoint_names
    else:
        # Legacy pooled path -- only safe for datasets with a single (or no) config, since it
        # labels every sampled point using the dataset's single global keypoint list.
        ds, _, _ = load_datasets(dataset_name, const, transform=transform_list, 
                                 dataset_type='supervised', suffix='_w-0-nans', root_path=root_path)
        keypoint_names = const.KEYPOINTS

    if len(ds) == 0: return {}, [], transform_list, [], divider

    # Local RandomState (not the global np.random state) so this is reproducible when seed is
    # given, without perturbing any other unrelated random draws elsewhere in the process.
    rng = np.random.RandomState(seed) if seed is not None else np.random
    indices = rng.permutation(len(ds))[:min(num_samples, len(ds))]
    
    # Store points per keypoint for 3D plot
    kp_data = {kp: [] for kp in keypoint_names}
    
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
                # If (T, F) where F = K*divider, reshape to (T, K, divider)
                T, F = x.shape
                if F % divider == 0:
                    K = F // divider
                    x = x.reshape(T, K, divider)
            
            # Skip frame range slicing here - will be applied after concatenation
            if x.shape[0] == 0:
                continue  # Skip if empty
            
            extracted_count += 1
            
            # x shape: (Time, Keypoints, divider) -- divider is 2 (x,y) or 3 (x,y,z)
            if x.ndim != 3 or x.shape[2] != divider:
                print(f"    [Skip] Sample {idx}: invalid shape {x.shape}")
                extracted_count -= 1
                continue
            
            if average_mode:
                # Collapse Time -> (Keypoints, divider)
                x_mean = np.nanmean(x, axis=0) 
                for k, kp_name in enumerate(keypoint_names):
                    if np.sum(np.abs(x_mean[k])) > 1e-5:
                        kp_data[kp_name].append(x_mean[k])
                        if export_coord:
                            # Format: Sample_ID, Keypoint, X, Y[, Z]
                            coords_str = "\t".join(f"{v:.6f}" for v in x_mean[k])
                            tsv_rows.append(f"{idx}\t{kp_name}\t{coords_str}")
            else:
                for k, kp_name in enumerate(keypoint_names):
                    if SELECTED_KEYPOINTS is not None and kp_name not in SELECTED_KEYPOINTS:
                        continue
                    trace = x[:, k, :]
                    valid_mask = np.sum(np.abs(trace), axis=1) > 1e-5
                    valid_points = trace[valid_mask]
                    if len(valid_points) > 0:
                        kp_data[kp_name].append(valid_points)
                    
                    if export_coord:
                        # Format: Sample_ID, Keypoint, Frame, X, Y[, Z]
                        for frame_idx, is_valid in enumerate(valid_mask):
                            if is_valid:
                                pt = trace[frame_idx]
                                coords_str = "\t".join(f"{v:.6f}" for v in pt)
                                tsv_rows.append(f"{idx}\t{kp_name}\t{frame_idx}\t{coords_str}")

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
                final_output[kp] = np.mean(np.stack(coords_list), axis=0).reshape(1, divider)
    else:
        for kp, list_of_arrays in kp_data.items():
            if list_of_arrays:
                try:
                    final_output[kp] = np.concatenate(list_of_arrays, axis=0)
                except Exception as e:
                    print(f"  [Warning] Failed to concatenate {kp}: {e}")
                    continue
    
    print(f"  Final output: {len(final_output)} keypoints with concatenated data")
            
    return final_output, keypoint_names, transform_list, tsv_rows, divider

# ==========================================
# PLOTTING
# ==========================================
def plot_3d(data_dict, keypoint_names, dataset_path, average_mode, transform_list, num_samples, divider=3, output_dir=None, config_name=None):
    is_3d = divider >= 3
    output_dir = output_dir if output_dir is not None else OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    mode_str = "Mean Skeleton" if average_mode else "Raw Cloud"
    print(f"Generating Interactive {'3D' if is_3d else '2D'} Plot ({mode_str})...")

    dataset_name = dataset_path.split('datasets/')[-1]
    if config_name:
        # Fold the config into the display/file name so multiple configs' visualizations
        # (e.g. a data_salad dataset) never collide or get confused for one another.
        dataset_name = f"{dataset_name}/{config_name}"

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
        # No subsampling cap: every accumulated point is plotted, regardless of num_samples.
        # Large num_samples values can produce a correspondingly large/slow-to-render HTML file.

        marker_size = 8 if average_mode else 2
        opacity = 1.0 if average_mode else 0.6
        symbol = 'diamond' if average_mode else 'circle'

        trace_kwargs = dict(
            x=points[:, 0], y=points[:, 1],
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
        )
        if is_3d:
            trace_kwargs['z'] = points[:, 2]
            trace_kwargs['hovertemplate'] = f"<b>{kp}</b><br>x: %{{x:.2f}}<br>y: %{{y:.2f}}<br>z: %{{z:.2f}}"
            fig.add_trace(go.Scatter3d(**trace_kwargs))
        else:
            trace_kwargs['hovertemplate'] = f"<b>{kp}</b><br>x: %{{x:.2f}}<br>y: %{{y:.2f}}"
            fig.add_trace(go.Scatter(**trace_kwargs))

    if is_3d:
        scene_settings = dict(
            xaxis_title='X', yaxis_title='Y', zaxis_title='Z',
            xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="lightgray", showbackground=True),
            yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="lightgray", showbackground=True),
            zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor="lightgray", showbackground=True),
        )
        if REPRESENTATION_MODE:
            scene_settings.update(dict(aspectmode='manual', aspectratio=dict(x=1, y=1, z=3)))
        else:
            scene_settings.update(dict(aspectmode='data'))
    else:
        # 2D: plain x/y axes instead of a 3D scene, with equal aspect ratio (a "square", not a "cube")
        axis_2d_settings = dict(
            xaxis=dict(title='X', gridcolor="lightgray"),
            yaxis=dict(title='Y', gridcolor="lightgray", scaleanchor='x', scaleratio=1),
        )

    if average_mode and len(data_dict) > 1:
        all_coords = np.concatenate(list(data_dict.values()), axis=0)
        centroid = np.mean(all_coords, axis=0)
        
        for i, kp in enumerate(keypoint_names):
            if kp in data_dict:
                pt = data_dict[kp][0]
                line_kwargs = dict(
                    x=[centroid[0], pt[0]], y=[centroid[1], pt[1]],
                    mode='lines',
                    line=dict(color=color_map[kp], width=2),
                    opacity=0.3,
                    showlegend=False,
                    hoverinfo='skip'
                )
                if is_3d:
                    line_kwargs['z'] = [centroid[2], pt[2]]
                    fig.add_trace(go.Scatter3d(**line_kwargs))
                else:
                    fig.add_trace(go.Scatter(**line_kwargs))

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

    layout_kwargs = dict(
        title=f"{mode_str}: {dataset_name}<br>({num_samples} Samples)",
        margin=dict(r=0, b=0, l=0, t=80),
        legend=dict(itemsizing='constant', title="Keypoints", yanchor="top", y=0.9, xanchor="left", x=0.05)
    )
    if is_3d:
        layout_kwargs['scene'] = scene_settings
    else:
        layout_kwargs.update(axis_2d_settings)
    fig.update_layout(**layout_kwargs)

    fname = f"viz_{fname_suffix}_{num_samples}_samples_{'mean' if average_mode else 'cloud'}_{dataset_name.replace('/', '_')}.html" if fname_suffix else f"viz_{num_samples}_samples_{'mean' if average_mode else 'cloud'}_{dataset_name.replace('/', '_')}.html"
    out_file = os.path.join(output_dir, fname)
    fig.write_html(out_file)
    print(f"✅ Saved HTML to: {os.path.abspath(out_file)}")
    return out_file

def generate_visualization(dataset_path, transform_names, avg_mode, num_samples=50, root_path=None, output_dir=None, config_name=None, label_config=True, seed=None):
    """
    Programmatic entry point for create_dataset.py's visual_skel integration (as opposed to the
    __main__ CLI below). Builds the same interactive point-cloud/mean-skeleton HTML as the CLI,
    from a plain list of transform name strings instead of individual boolean flags.

    :param transform_names: list of strings among 'VI', 'VI-fixed', 'VI-rot', 'NC'
    :param avg_mode: True for a single mean-skeleton plot, False for a point-cloud of all samples
    :param config_name: for a multi-config h5 dataset, which config to SAMPLE from (see
        list_dataset_configs). Required to be correct/safe whenever a dataset has more than one
        config -- leaving it None pools across configs using only the first config's keypoint
        list, which silently mislabels or crashes on other configs' data.
    :param label_config: whether to also fold config_name into the output filename/title. Set
        False when the dataset only has one config, so single-config datasets (the common case)
        don't get a redundant "_config_00" in every filename -- sampling is still config-aware
        regardless of this flag, only the display/naming is affected.
    :return: path to the generated HTML file, or None if the dataset had no data to plot
    """
    transform_names = [str(t) for t in (transform_names or [])]
    use_vi = 'VI' in transform_names
    use_vi_fixed = 'VI-fixed' in transform_names
    use_vi_rot = 'VI-rot' in transform_names
    use_nc = 'NC' in transform_names

    data, kp_names, transform_list, _, divider = extract_points(
        dataset_path, num_samples, avg_mode,
        use_vi=use_vi, use_vi_fixed=use_vi_fixed, use_vi_rot=use_vi_rot, use_nc=use_nc,
        export_coord=False, root_path=root_path, config_name=config_name, seed=seed,
    )
    if len(data) == 0:
        print(f"[visualize_transforms] No data found for {dataset_path} (config={config_name}), skipping visualization.")
        return None
    return plot_3d(data, kp_names, dataset_path, avg_mode, transform_list, num_samples,
                    divider=divider, output_dir=output_dir,
                    config_name=(config_name if label_config else None))

def generate_all_visualizations(dataset_path, transform_names, avg_mode, num_samples=50, root_path=None, output_dir=None, config_name=None, label_config=True, seed=None):
    """
    Generates one visualization per transform combination: a no-transforms baseline, each
    individual transform alone, and (only if more than one transform is listed) all of them
    combined -- e.g. transform_names=['NC', 'VI'] produces 4 combos: (), ('NC',), ('VI',),
    ('NC', 'VI'). Combos are deduplicated, so a single-transform list produces 2 combos (none +
    that one), not 3.

    Cloud mode (every sample point) is always generated for each combo. If avg_mode is True, the
    mean-skeleton version of each of those same combos is ALSO generated, additively -- not as a
    replacement for the cloud-mode links.

    :return: list of output HTML paths (skipping any combo that produced no data)
    """
    transform_names = list(transform_names or [])

    combos = [()]
    for t in transform_names:
        combos.append((t,))
    if len(transform_names) > 1:
        combos.append(tuple(transform_names))

    seen = set()
    unique_combos = []
    for combo in combos:
        key = tuple(sorted(combo))
        if key not in seen:
            seen.add(key)
            unique_combos.append(combo)

    modes = [False]  # cloud mode is always generated
    if avg_mode:
        modes.append(True)  # avg_mode adds the mean-skeleton versions on top

    out_paths = []
    for combo in unique_combos:
        for mode in modes:
            out = generate_visualization(dataset_path, list(combo), mode, num_samples=num_samples,
                                          root_path=root_path, output_dir=output_dir,
                                          config_name=config_name, label_config=label_config,
                                          seed=seed)
            if out:
                out_paths.append(out)
    return out_paths

def generate_all_visualizations_for_dataset(dataset_path, transform_names, avg_mode, num_samples=50, root_path=None, output_dir=None, seed=None):
    """
    Top-level entry point: discovers every config in the dataset (list_dataset_configs) and
    calls generate_all_visualizations once per config, so multi-config h5 datasets (e.g.
    data_salad) get one clean, correctly-labeled set of links per skeleton instead of one
    combined/mislabeled plot mixing all configs together. For a single-config or npz dataset,
    this is equivalent to calling generate_all_visualizations directly.

    :return: list of all output HTML paths across every config
    """
    configs = list_dataset_configs(dataset_path, root_path=root_path)
    label_config = len(configs) > 1  # only disambiguate filenames when there's actually more than one config
    out_paths = []
    for config_name in configs:
        out_paths.extend(generate_all_visualizations(
            dataset_path, transform_names, avg_mode, num_samples=num_samples,
            root_path=root_path, output_dir=output_dir, config_name=config_name,
            label_config=label_config, seed=seed,
        ))
    return out_paths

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

    data, kp_names, transform_list, tsv_rows, divider = extract_points(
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
        plot_3d(data, kp_names, args.dataset, args.average, transform_list, args.samples, divider=divider)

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
            
            coord_cols = "\t".join(['X', 'Y', 'Z'][:divider])
            with open(tsv_path, "w") as f:
                # Dynamic header based on mode and dimensionality
                if args.average:
                    f.write(f"Sample_ID\tKeypoint\t{coord_cols}\n")
                else:
                    f.write(f"Sample_ID\tKeypoint\tFrame\t{coord_cols}\n")
                f.write("\n".join(tsv_rows))
                
            print(f"✅ Saved TSV to: {os.path.abspath(tsv_path)}")