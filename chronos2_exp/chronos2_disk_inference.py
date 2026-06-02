"""
DISK → Chronos-2 Adapter (Advanced Numpy/Torch API)
Directly converts DISK 3D mocap arrays into the dictionary list format 
required by Chronos2Pipeline.predict_quantiles().

Modes:
- Inference (--default): Fixed context split zero-shot forecasting.
- Imputation (--disk): Cascading autoregressive imputation generating holes dynamically via DISK proba files.
- Imputation No-Reg (--disk-no-reg): Independent imputation without cascading predictions into context.
"""

import numpy as np
import pandas as pd
import sys
import os
import argparse
from pathlib import Path
import importlib.util
from datetime import datetime
import matplotlib.pyplot as plt
import torch

# --- DIRECTORY CONFIGURATION ---
CHRONOS2_OUT_DIR = Path(__file__).parent / "outputs_chronos2_forcast"
TSV_DIR = CHRONOS2_OUT_DIR / "tables"
PLOT_DIR = CHRONOS2_OUT_DIR / "plots"
LOG_DIR = CHRONOS2_OUT_DIR / "logs"

TSV_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
# --------------------------------------------------------

BASE_DATASETS_PATH = Path(__file__).parent.parent / "datasets"

# Try importing Chronos pipelines
try:
    from chronos import Chronos2Pipeline, ChronosPipeline
    CHRONOS_AVAILABLE = True
except ImportError:
    CHRONOS_AVAILABLE = False
    print("⚠️  Chronos pipelines not imported (will skip inference step)")

# Try importing ChronosBoltPipeline (newer models)
try:
    from chronos import ChronosBoltPipeline
    CHRONOS_BOLT_AVAILABLE = True
except ImportError:
    CHRONOS_BOLT_AVAILABLE = False

# Add current directory to path for local imports
sys.path.insert(0, str(Path(__file__).parent))

# Import adapter functions from the dedicated module
from chronos2_disk_adapter import disk_array_to_chronos_inputs, reshape_chronos_output_to_disk


def parse_holes(seq: np.ndarray) -> list:
    T, K, D = seq.shape
    missing_mask = np.isnan(seq).any(axis=2)  # (T, K)
    
    segments = []
    current_missing_set = frozenset()
    start_idx = None
    
    for t in range(T):
        missing_kps = frozenset(np.where(missing_mask[t])[0])
        
        if missing_kps != current_missing_set:
            if current_missing_set: 
                segments.append({
                    'start': start_idx,
                    'end': t,
                    'length': t - start_idx,
                    'missing_kps': list(current_missing_set),
                    'observed_kps': [k for k in range(K) if k not in current_missing_set]
                })
            current_missing_set = missing_kps
            start_idx = t
            
    if current_missing_set:
        segments.append({
            'start': start_idx,
            'end': T,
            'length': T - start_idx,
            'missing_kps': list(current_missing_set),
            'observed_kps': [k for k in range(K) if k not in current_missing_set]
        })
        
    return segments


# ==============================================================================
# Helpers
# ==============================================================================

def load_chronos_model(model_id: str, device_map: str = "cuda"):
    if 'chronos-t5' in model_id:
        print(f"Using ChronosPipeline for T5 model: {model_id}")
        return ChronosPipeline.from_pretrained(model_id, device_map=device_map)

    if 'chronos-bolt' in model_id:
        if not CHRONOS_BOLT_AVAILABLE:
            print("✗ Failed to load model: ChronosBoltPipeline not available")
            sys.exit(1)
        print(f"Using ChronosBoltPipeline for Bolt model: {model_id}")
        return ChronosBoltPipeline.from_pretrained(model_id, device_map=device_map)

    print(f"Using Chronos2Pipeline for: {model_id}")
    return Chronos2Pipeline.from_pretrained(model_id, device_map=device_map)


sys.path.insert(0, str(Path(__file__).parent.parent))
from DISK.utils.transforms import ViewInvariant, NormalizeCube, AddMissing_LengthProba

def preprocess_sequence(seq, seq_len, apply_VI=False, apply_NC=False):
    kwargs = {
        'verbose_sample': False,
        'skeleton_graph':  None,
        'index':           0,
        'min_sample':      np.nanmin(seq, axis=(0, 1)),
        'max_sample':      np.nanmax(seq, axis=(0, 1)),
    }
    if apply_VI:
        vi = ViewInvariant(proba=1, divider=3, verbose=0, index_frame=seq_len // 2, outputdir='')
        seq, _, kwargs = vi(seq, x_supp=(), **kwargs)
    if apply_NC:
        nc = NormalizeCube(proba=1, divider=3, verbose=0, outputdir='')
        seq, _, kwargs = nc(seq, x_supp=(), **kwargs)
    return seq


def load_disk_dataset(dataset_path: Path, variant='w-0-nans',
                      max_sequences=None, apply_VI=False, apply_NC=False):
    spec = importlib.util.spec_from_file_location("constants", dataset_path / "constants.py")
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)

    npz_file = dataset_path / f"test_dataset_{variant}.npz"
    if not npz_file.exists():
        raise FileNotFoundError(f"Dataset not found: {npz_file}")

    print(f"Loading from {npz_file}...")
    data = np.load(npz_file)
    X = data['X']  

    n_keypoints = constants.NUM_FEATURES // constants.DIVIDER
    n_to_load   = max_sequences if max_sequences is not None else X.shape[0]
    seq_len     = X.shape[1]

    disk_sequences = []
    for seq_idx in range(min(n_to_load, X.shape[0])):
        seq_mocap = X[seq_idx].reshape(seq_len, n_keypoints, constants.DIVIDER)
        if apply_VI or apply_NC:
            seq_mocap = preprocess_sequence(seq_mocap, seq_len,
                                            apply_VI=apply_VI, apply_NC=apply_NC)
        disk_sequences.append(seq_mocap)

    return disk_sequences, constants.KEYPOINTS


def resolve_keypoint_split(keypoint_names, covariate_arg, target_arg):
    all_idx = list(range(len(keypoint_names)))

    if covariate_arg is None:
        return all_idx, []

    if covariate_arg == ['all']:
        return all_idx, all_idx

    cov_indices = []
    for name in covariate_arg:
        if name not in keypoint_names:
            print(f"✗ Covariate keypoint '{name}' not found in dataset.")
            sys.exit(1)
        cov_indices.append(keypoint_names.index(name))

    if target_arg is not None:
        tgt_indices = []
        for name in target_arg:
            if name not in keypoint_names:
                print(f"✗ Target keypoint '{name}' not found in dataset.")
                sys.exit(1)
            tgt_indices.append(keypoint_names.index(name))
    else:
        tgt_indices = [i for i in all_idx if i not in cov_indices]

    if not tgt_indices:
        print("✗ No target keypoints remaining after covariate assignment.")
        sys.exit(1)

    return tgt_indices, cov_indices


def compute_metrics(predictions: np.ndarray, ground_truth: np.ndarray,
                    keypoint_names: list = None) -> dict:
    valid_tk = ~(np.isnan(predictions).any(axis=2) |
                 np.isnan(ground_truth).any(axis=2))   

    n_holes = valid_tk.sum() 

    if n_holes == 0:
        return {'RMSE': np.nan, 'MPJPE': np.nan,
                'per_keypoint_mpjpe': {}, 'n_frames_evaluated': 0}

    err_sq = (predictions - ground_truth) ** 2              
    err_sq_xyz = np.sum(err_sq, axis=2)                     
    
    rmse = np.sqrt(err_sq_xyz[valid_tk].sum() / n_holes)

    per_keypoint_mpjpe = {}
    for kp in range(predictions.shape[1]):
        kp_pred = predictions[:, kp, :]                     
        kp_gt   = ground_truth[:, kp, :]
        euclidean = np.sqrt(np.sum((kp_pred - kp_gt) ** 2, axis=1))  
        euclidean = euclidean[valid_tk[:, kp]]               
        kp_name = keypoint_names[kp] if keypoint_names else f"joint_{kp}"
        per_keypoint_mpjpe[kp_name] = np.nanmean(euclidean) if len(euclidean) > 0 else np.nan

    overall_mpjpe = np.nanmean(list(per_keypoint_mpjpe.values()))

    return {
        'RMSE':               rmse,
        'MPJPE':              overall_mpjpe,
        'per_keypoint_mpjpe': per_keypoint_mpjpe,
        'n_frames_evaluated': int(n_holes),
    }

def get_covariate_name(covariate_names):
    if not covariate_names:
        return ""
    if len(covariate_names) == 1:
        return f"cov1_{covariate_names[0]}"
    
    pairs = {}
    for name in covariate_names:
        if name.startswith('left_'):
            joint = name[5:]
            if joint not in pairs: pairs[joint] = {'left': False, 'right': False}
            pairs[joint]['left'] = True
        elif name.startswith('right_'):
            joint = name[6:]
            if joint not in pairs: pairs[joint] = {'left': False, 'right': False}
            pairs[joint]['right'] = True
    
    symmetric_joints = [j for j, sides in pairs.items() if sides['left'] and sides['right']]
    if len(symmetric_joints) == len(covariate_names) // 2:
        joint_str = '_'.join(symmetric_joints)
        return f"cov{len(covariate_names)}_{joint_str}"
    
    return f"cov{len(covariate_names)}_" + '_'.join(covariate_names)


# ==============================================================================
# Ranking & Experiments
# ==============================================================================

def log_result(model, dataset, context_length, context_pct, mode, covariates, 
               covariate_name, rmse, mpjpe, per_keypoint_mpjpe, out_tsv, apply_VI, apply_NC, pad_before=None):
    path = TSV_DIR / Path(out_tsv).name 
    
    new_row = pd.DataFrame({
        'Model': [model.replace('amazon/', '').replace('autogluon/', '')],
        'Dataset': [dataset],
        'Context': [context_length],
        'Context%': [context_pct],
        'Mode': [mode],
        'PadBefore': [pad_before if pad_before is not None else "N/A"],
        'Covariates': [covariate_name if covariate_name else "none"],
        'RMSE': [round(rmse, 6)],
        'MPJPE': [round(mpjpe, 6)],
        'Transforms': [('VI' if apply_VI else '') + ('+NC' if apply_NC else '') or 'raw']
    })
    
    if path.exists():
        df = pd.read_csv(path, sep='\t')
        df = pd.concat([df, new_row], ignore_index=True)
    else:
        df = new_row
        
    df['RMSE'] = pd.to_numeric(df['RMSE'])
    df = df.sort_values(by='RMSE').reset_index(drop=True)
    df.to_csv(path, index=False, sep='\t')


def print_ranking_table(out_tsv='chronos2_ranking.tsv'):
    tsv_path = TSV_DIR / Path(out_tsv).name 
    if not tsv_path.exists():
        return
    
    df = pd.read_csv(tsv_path, sep='\t')
    df['RMSE'] = pd.to_numeric(df['RMSE'])
    df_sorted = df.sort_values(by='RMSE').reset_index(drop=True)
    
    print("\n" + "="*120)
    print("RANKING TABLE (sorted by RMSE — lower is better)")
    print("="*120)
    print(df_sorted.to_string(index=False))
    print("="*120)
    print(f"✓ Ranking saved to {tsv_path}\n")


def run_experiments_from_file(experiments_file, out_tsv='chronos2_ranking.tsv'):
    exp_path = Path(experiments_file)
    if not exp_path.exists():
        print(f"✗ Experiments file not found: {exp_path}")
        sys.exit(1)
    
    with open(exp_path) as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    
    print(f"\n{'='*70}")
    print(f"Running {len(lines)} experiments from {exp_path.name}")
    print(f"{'='*70}\n")
    
    target_tsv_path = TSV_DIR / Path(out_tsv).name
    if target_tsv_path.exists():
        target_tsv_path.unlink()
        print(f"🗑️  Wiped old table to start fresh batch: {target_tsv_path.name}\n")

    for exp_idx, exp_args in enumerate(lines, 1):
        print(f"\n[EXPERIMENT {exp_idx}/{len(lines)}] {exp_args[:60]}...")
        print("-" * 70)
        
        exp_argv = ['chronos2_disk_inference.py'] + exp_args.split()
        parser_exp = create_arg_parser()
        args_exp = parser_exp.parse_args(exp_argv[1:])
        args_exp.out_tsv = out_tsv
        
        try:
            if getattr(args_exp, 'disk', False) or getattr(args_exp, 'disk_no_reg', False):
                main_imputation(args_exp)
            else:
                main_inference(args_exp)
        except SystemExit as e:
            if e.code != 0:
                print(f"⚠️  Experiment failed with exit code {e.code}")
        except Exception as e:
            print(f"⚠️  Experiment failed: {e}")
            import traceback
            traceback.print_exc()
    
    print_ranking_table(out_tsv)

def plot_missingness_bars(corrupted_seqs, keypoint_names, dataset_name, output_path):
    """
    Generates bar plots showing dataset missingness diagnostics.
    Includes the dataset name and sequence count in the main title.
    """
    import seaborn as sns
    import matplotlib.pyplot as plt
    import numpy as np

    # Stack all sequences into a single boolean mask: (N_seqs, Time, K_kps)
    mask = np.stack([np.isnan(seq).any(axis=2) for seq in corrupted_seqs])
    n_seqs, seq_len, n_kps = mask.shape
    
    # ---------------------------------------------------------
    # Metric 1: Number of distinct hole segments per sequence
    # ---------------------------------------------------------
    seq_mask = mask.any(axis=2)
    holes_per_seq = (np.diff(seq_mask.astype(int), axis=1, prepend=0) == 1).sum(axis=1)
    
    # ---------------------------------------------------------
    # Metric 2: Total number of holes per keypoint
    # ---------------------------------------------------------
    holes_per_kp = (np.diff(mask.astype(int), axis=1, prepend=0) == 1).sum(axis=1).sum(axis=0)
    
    # ---------------------------------------------------------
    # Metric 3: Simultaneous holes (how many KPs missing at once?)
    # ---------------------------------------------------------
    simultaneous_kps = mask.sum(axis=2).flatten()
    simultaneous_kps = simultaneous_kps[simultaneous_kps > 0]

    # ---------------------------------------------------------
    # Metric 4: Average Hole Length per Keypoint
    # ---------------------------------------------------------
    avg_hole_len_per_kp = []
    for k in range(n_kps):
        kp_mask = mask[:, :, k]  # Shape: (N_seqs, Time)
        lengths = []
        for seq_idx in range(n_seqs):
            # Pad with 0s to easily find the start (+1) and end (-1) of contiguous 1 blocks
            padded = np.pad(kp_mask[seq_idx].astype(int), (1, 1), 'constant')
            diffs = np.diff(padded)
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            lengths.extend(ends - starts)
        
        # Calculate mean, default to 0 if this keypoint is never missing
        avg_len = np.mean(lengths) if len(lengths) > 0 else 0
        avg_hole_len_per_kp.append(avg_len)

    # --- PLOTTING ---
    sns.set_theme(style="whitegrid")
    
    # Switched to a 2x2 grid so the 4th plot fits cleanly
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Dynamic Title with dataset name and number of sequences
    main_title = f"Dataset: {dataset_name}\nMissingness Diagnostics ({n_seqs} Sequences Evaluated)"
    fig.suptitle(main_title, fontsize=16, y=0.98, fontweight='bold')

    # [Top Left] Plot 1: Holes per Sequence
    sns.countplot(x=holes_per_seq, ax=axes[0, 0], palette="viridis")
    axes[0, 0].set_title("Hole Segments per Sequence", fontsize=13)
    axes[0, 0].set_xlabel("Number of Holes in a Sequence", fontsize=11)
    axes[0, 0].set_ylabel("Count of Sequences", fontsize=11)

    # [Top Right] Plot 2: Holes per Keypoint
    sns.barplot(x=keypoint_names, y=holes_per_kp, ax=axes[0, 1], palette="magma")
    axes[0, 1].set_title("Total Occurrences of Holes per Keypoint", fontsize=13)
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Total Occurrences Across Dataset", fontsize=11)
    axes[0, 1].tick_params(axis='x', rotation=45)

    # [Bottom Left] Plot 3: Simultaneous Keypoints
    if len(simultaneous_kps) > 0:
        sns.countplot(x=simultaneous_kps, ax=axes[1, 0], palette="mako")
    axes[1, 0].set_title("Simultaneous Missing Keypoints", fontsize=13)
    axes[1, 0].set_xlabel("Number of Keypoints Missing Simultaneously", fontsize=11)
    axes[1, 0].set_ylabel("Count of Frames", fontsize=11)

    # [Bottom Right] Plot 4: Average Length of Hole per Keypoint
    sns.barplot(x=keypoint_names, y=avg_hole_len_per_kp, ax=axes[1, 1], palette="crest")
    axes[1, 1].set_title("Average Hole Length per Keypoint", fontsize=13)
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("Average Length (Frames)", fontsize=11)
    axes[1, 1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"📊 Bar plot diagnostics saved to: {output_path}")
    plt.close()

def create_arg_parser():
    parser = argparse.ArgumentParser(
        description='DISK → Chronos-2 Zero-Shot Motion Forecasting & Imputation',
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument('--VI', action='store_true', default=False, help='Apply ViewInvariant transform before forecasting')
    parser.add_argument('--NC', action='store_true', default=False, help='Apply NormalizeCube transform before forecasting')
    parser.add_argument('--dataset', type=str, default='INH2B_FL2_300_stride150_300Hz', help='Dataset directory name under BASE_DATASETS_PATH')
    parser.add_argument('--context-length', type=float, default=0.8, help='Context length as a fraction of sequence length (0 < x < 1)')
    parser.add_argument('--model', type=str, default='amazon/chronos-2', help='Model ID to use (default: amazon/chronos-2)')
    parser.add_argument('--variant', type=str, default='w-0-nans', choices=['w-0-nans', 'w-1-nans', 'w-all-nans'], help='Dataset variant (default: w-0-nans)')
    parser.add_argument('--max-sequences', type=int, default=None, help='Max sequences to load (default: None = all)')
    parser.add_argument('--multivariate', action='store_true', default=False, help='Forecasting mode (default: true).')
    parser.add_argument('--per-keypoint', action='store_true', default=False, help='Multivariate mode where x/y/z of each keypoint share a group_id. Requires --multivariate true.')
    parser.add_argument('--per-axis', action='store_true', default=False, help='Multivariate mode: group_id per axis (x/y/z) per keypoint.')
    parser.add_argument('--covariate-keypoints', type=str, nargs='+', default=None, metavar='KEYPOINT', help='Keypoint names to use as covariates.')
    parser.add_argument('--target-keypoints', type=str, nargs='+', default=None, metavar='KEYPOINT', help='Keypoint names to forecast.')
    parser.add_argument('--experiments-file', type=str, default=None, help='Path to text file with experiment command lines.')
    parser.add_argument('--out-tsv', type=str, default='chronos2_ranking.tsv', help='Output TSV filename for ranking table')
    
    # NEW IMPUTATION FLAGS
    parser.add_argument('--disk', action='store_true', default=False, help='Enable cascading autoregressive imputation generated dynamically via proba files')
    parser.add_argument('--disk-no-reg', action='store_true', default=False, help='Disable autoregression (use original corrupted sequence as context for all holes)')
    parser.add_argument('--missing-files', type=str, nargs='+', default=['proba_missing.csv', 'proba_missing_length.csv'], help='List of files in dataset folder: [init_proba, length_proba, optional: n_missing]')
    parser.add_argument('--pad-before', type=int, default=20, help='Clean frames guaranteed at sequence start')
    parser.add_argument('--pad-after', type=int, default=1, help='Clean frames guaranteed at sequence end')
    parser.add_argument('--no-log', action='store_true', default=False, help='Skip cascade log generation (useful for parameter sweeps)')

    return parser


# ==============================================================================
# Execution Branch: Imputation (--disk or --disk-no-reg)
# ==============================================================================

def main_imputation(args):
    """NEW: Cascading autoregressive imputation generating holes dynamically via DISK proba files."""

    seed = 0
    np.random.seed(seed)
    import random
    random.seed(seed)

    dataset_arg  = Path(args.dataset)
    dataset_path = dataset_arg if dataset_arg.is_absolute() else BASE_DATASETS_PATH / args.dataset

    if not args.per_keypoint and not args.per_axis:
        args.multivariate = True

    multivariate_mode = args.multivariate or args.per_keypoint or args.per_axis

    print("\n" + "="*70)
    if args.disk_no_reg:
        print("MODE: INDEPENDENT IMPUTATION (--disk-no-reg)")
    else:
        print("MODE: CASCADING IMPUTATION (--disk)")
    print("="*70)
    
    print("\nLoading clean data (ground truth)...")
    clean_seqs, keypoint_names = load_disk_dataset(
        dataset_path, variant='w-0-nans', max_sequences=args.max_sequences,
        apply_VI=args.VI, apply_NC=args.NC,
    )
    
    print(f"Applying DISK probability files to generate dynamic holes...")
    if len(args.missing_files) < 2:
        print("✗ ERROR: --missing-files requires at least 2 files (init_proba and length_proba).")
        sys.exit(1)

    file_init = dataset_path / args.missing_files[0]
    file_len = dataset_path / args.missing_files[1]
    
    if not file_init.exists() or not file_len.exists():
        print(f"✗ ERROR: Missing probability files not found in {dataset_path}")
        print(f"  Searched for: {file_init.name} and {file_len.name}")
        sys.exit(1)
        
    length_proba_df = pd.read_csv(file_len)
    if 'length' not in length_proba_df.columns:
        raise ValueError(f'No "length" column in file {file_len.name}.')
    length_proba_df['length'] = length_proba_df['length'].astype('int')
    length_proba_df['keypoint'] = length_proba_df['keypoint'].astype('str')

    if file_init.name.endswith('.txt'):
        init_proba = np.loadtxt(file_init)
        init_proba_df = pd.DataFrame(columns=('keypoint',), data=keypoint_names)
        init_proba_df.loc[:, 'proba'] = init_proba
    elif file_init.name.endswith('.csv'):
        init_proba_df = pd.read_csv(file_init, dtype={'keypoint': str})
    else:
        raise ValueError('First missing file should be a txt file or a csv file.')

    indep_keypoints = False if 'set_keypoint' in file_len.name else True

    proba_n_missing = None
    if len(args.missing_files) > 2:
        file_n = dataset_path / args.missing_files[2]
        if file_n.exists():
            proba_n_missing = np.loadtxt(file_n)

    spec = importlib.util.spec_from_file_location("constants", dataset_path / "constants.py")
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)

    add_missing_transform = AddMissing_LengthProba(
        length_proba_df=length_proba_df,
        list_keypoints=keypoint_names,
        init_proba_df=init_proba_df,
        indep_keypoints=indep_keypoints,
        proba_n_missing=proba_n_missing,
        pad=(args.pad_before, args.pad_after),
        verbose=0, 
        proba=1,
        divider=constants.DIVIDER
    )
    
    corrupted_seqs = []
    for seq in clean_seqs:
        x_holes, _, _ = add_missing_transform(np.copy(seq), x_supp=())
        corrupted_seqs.append(x_holes)

    dataset_name = "INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper"
    overview_path = PLOT_DIR / f"dataset_missingness_bars_{dataset_name}.png"
    
    plot_missingness_bars(
        corrupted_seqs=corrupted_seqs, 
        keypoint_names=keypoint_names, 
        dataset_name=dataset_name, 
        output_path=overview_path
    )

    pipeline = load_chronos_model(args.model, device_map="cuda") if CHRONOS_AVAILABLE else None
    if not pipeline: return

    # Build log filename with parameter info
    transforms_str = ('VI' if args.VI else '') + ('+NC' if args.NC else '') or 'raw'
    
    # Determine mode string
    if args.disk or args.disk_no_reg:
        mode_str = 'disk_no_reg' if args.disk_no_reg else 'disk'
        pb_str = f"pb{args.pad_before}"
    else:
        if args.per_axis:
            mode_str = 'mv_per_axis'
        elif args.per_keypoint:
            mode_str = 'mv_per_keypoint'
        elif multivariate_mode:
            mode_str = 'mv'
        else:
            mode_str = 'uv'
        pb_str = ""  # pad_before only applies to disk modes
    
    log_filename = None
    log_path = None
    if not args.no_log:
        log_filename = f"cascade_log_{dataset_path.name}_{transforms_str}_{pb_str}_{mode_str}.tsv".replace('__', '_').replace('_.tsv', '.tsv')
        log_path = LOG_DIR / log_filename
        log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Prepare TSV writer
    log_columns = ['seq_idx', 'hole_idx', 'h_start', 'h_end', 'h_len', 'n_targets', 'n_covars', 
                   'ctx_imp_sameKP', 'ctx_imp_anyKP', 'RMSE', 'MPJPE']
    log_data = []

    all_metrics = {'rmse_values': [], 'mpjpe_values': [], 'n_frames_total': 0, 'per_keypoint_mpjpe': {kp: [] for kp in keypoint_names}}
    first_artefacts = {}
    

    print(f"\n[START] Iterating over {len(corrupted_seqs)} sequences...")
    for seq_idx, (corrupted_array, clean_array) in enumerate(zip(corrupted_seqs, clean_seqs)):
        
        current_filled_seq = np.copy(corrupted_array)
        orig_missing_mask = np.isnan(corrupted_array)
        
        # 1. Parse chronological holes
        hole_segments = parse_holes(current_filled_seq)
        
        # Only flood the console for the first couple of sequences to prevent massive logs
        show_debug = seq_idx < 2 
        
        if show_debug:
            print(f"\n➔ Sequence {seq_idx}: Found {len(hole_segments)} distinct hole segments.")

        # 2. Imputation Loop
        for hole_idx, hole in enumerate(hole_segments):
            h_start = hole['start']
            h_end   = hole['end']
            h_len   = hole['length']
            targets = hole['missing_kps']
            covars  = hole['observed_kps']
            
            tgt_names = [keypoint_names[t] for t in targets]
            
            if show_debug:
                print(f"    [Hole {hole_idx+1}/{len(hole_segments)}] Frames: {h_start} to {h_end} (Length: {h_len})")
                print(f"      ↳ Missing Keypoints (Targets): {tgt_names}")
                print(f"      ↳ Context available: {h_start} historical frames")

            if h_start == 0:
                if show_debug:
                    print(f"      ⚠️ Skipping hole at t=0 (No past context available for Chronos).")
                continue

            # Check context source: Use the actively filled sequence OR the raw corrupted one
            context_src = corrupted_array if args.disk_no_reg else current_filled_seq

            # Slice context up to the end of the hole.
            target_array = context_src[:h_end, targets, :]
            covariate_array = context_src[:h_end, covars, :] if covars else None
            
            chronos_inputs, _, _ = disk_array_to_chronos_inputs(
                target_array=target_array,
                context_length=h_start,
                multivariate=multivariate_mode,
                per_keypoint=args.per_keypoint,
                per_axis=args.per_axis,
                covariate_array=covariate_array,
                covariate_names=[keypoint_names[c] for c in covars],
                sequence_id=f"seq_{seq_idx}_hole_{h_start}"
            )
            
            # Predict precisely the hole length
            quantiles, _ = pipeline.predict_quantiles(
                inputs=chronos_inputs,
                prediction_length=h_len,
                quantile_levels=[0.1, 0.5, 0.9]
            )
            
            pred_mocap, unc = reshape_chronos_output_to_disk(
                quantiles_list=quantiles,
                K_tgt=len(targets),
                per_axis=args.per_axis
            )
            
            # Inject predictions back into the sequence context
            current_filled_seq[h_start:h_end, targets, :] = pred_mocap
            
            if show_debug:
                print(f"      ✓ Successfully imputed frames {h_start}:{h_end}.")
            
            hole_pred = current_filled_seq[h_start:h_end, targets, :]
            hole_gt   = clean_array[h_start:h_end, targets, :]
            hole_metrics = compute_metrics(hole_pred, hole_gt,
                                           keypoint_names=[keypoint_names[t] for t in targets])
            ctx_has_imputed_sameKP = bool(np.any(
                np.isnan(corrupted_array[:h_start, targets, :]) &
                ~np.isnan(current_filled_seq[:h_start, targets, :])
            ))

            ctx_has_imputed_anyKP = bool(np.any(
                np.isnan(corrupted_array[:h_start, :, :]) &
                ~np.isnan(current_filled_seq[:h_start, :, :])
            ))
            
            if not args.no_log:
                log_data.append({
                    'seq_idx': seq_idx,
                    'hole_idx': hole_idx,
                    'h_start': h_start,
                    'h_end': h_end,
                    'h_len': h_len,
                    'n_targets': len(targets),
                    'n_covars': len(covars),
                    'ctx_imp_sameKP': ctx_has_imputed_sameKP,
                    'ctx_imp_anyKP': ctx_has_imputed_anyKP,
                    'RMSE': hole_metrics['RMSE'],
                    'MPJPE': hole_metrics['MPJPE']
                })

            if seq_idx == 0 and hole_idx == 0:
                first_artefacts['uncertainty'] = unc  
                first_artefacts['first_hole'] = hole

        # 3. Mask Evaluation to STRICTLY the imputed frames
        eval_pred = np.copy(current_filled_seq)
        eval_pred[~orig_missing_mask] = np.nan
        
        eval_gt = np.copy(clean_array)
        eval_gt[~orig_missing_mask] = np.nan
        
        seq_metrics = compute_metrics(eval_pred, eval_gt, keypoint_names=keypoint_names)
        
        all_metrics['rmse_values'].append(seq_metrics['RMSE'])
        all_metrics['mpjpe_values'].append(seq_metrics['MPJPE'])
        for kp_name, mpjpe in seq_metrics['per_keypoint_mpjpe'].items():
            all_metrics['per_keypoint_mpjpe'][kp_name].append(mpjpe)
        all_metrics['n_frames_total'] += seq_metrics['n_frames_evaluated']

        if show_debug:
            print(f"  ✓ Sequence {seq_idx} Metrics -> RMSE: {seq_metrics['RMSE']:.6f} | MPJPE: {seq_metrics['MPJPE']:.6f}")
        elif (seq_idx + 1) % max(1, len(corrupted_seqs) // 5) == 0 or seq_idx + 1 == len(corrupted_seqs):
            print(f"  Processed {seq_idx + 1}/{len(corrupted_seqs)} sequences...")

        if seq_idx == 0:
            first_artefacts.update({
                'corrupted_mocap': corrupted_array,
                'filled_mocap':    current_filled_seq,
                'clean_mocap':     clean_array,
                'holes':           hole_segments
            })
    
    # Save log data as TSV
    if not args.no_log and log_data:
        log_df = pd.DataFrame(log_data)
        log_df.to_csv(log_path, sep='\t', index=False)
        print(f"📋 Cascade log saved to: {log_path}")

    # 4. Reporting & Logging
    avg_rmse = np.nanmean(all_metrics['rmse_values'])
    avg_mpjpe = np.nanmean(all_metrics['mpjpe_values'])
    print(f"\n[STEP 4] Aggregated Imputation Metrics:\n    RMSE:  {avg_rmse:.6f} | MPJPE: {avg_mpjpe:.6f}")

    base_mode = f"disk_{'pa' if args.per_axis else 'pk' if args.per_keypoint else 'mv' if multivariate_mode else 'uv'}"
    if args.disk_no_reg:
        base_mode += "_noreg"

    log_result(
        model=args.model, dataset=dataset_path.name, context_length="Dynamic", context_pct="N/A",
        mode=base_mode,
        covariates=[], covariate_name="Dynamic_Covariates",
        rmse=avg_rmse, mpjpe=avg_mpjpe,
        per_keypoint_mpjpe={kp: np.nanmean(all_metrics['per_keypoint_mpjpe'][kp]) for kp in keypoint_names},
        out_tsv=args.out_tsv, apply_VI=args.VI, apply_NC=args.NC, pad_before=args.pad_before
    )

    # 5. Visualization
    print("\n[STEP 5] Plotting first sequence imputation...")
    try:
        fa = first_artefacts
        corr_mocap = fa['corrupted_mocap']
        fill_mocap = fa['filled_mocap']
        cln_mocap  = fa['clean_mocap']
        holes      = fa['holes']
        
        n_kp, n_dims = corr_mocap.shape[1], 3
        fig, axes = plt.subplots(n_kp, n_dims, figsize=(max(corr_mocap.shape[0]//10, 21), n_kp*3), sharex='all', sharey='col')
        if n_kp == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()
        
        fig.suptitle(f"Cascading Imputation | RMSE: {avg_rmse:.4f} | MPJPE: {avg_mpjpe:.4f}\nModel: {args.model}", fontsize=13)
        t_all = np.arange(corr_mocap.shape[0])
        
        for kp_idx, kp_name in enumerate(keypoint_names):
            for dim_idx in range(n_dims):
                ax = axes[n_dims * kp_idx + dim_idx]
                
                ax.plot(t_all, cln_mocap[:, kp_idx, dim_idx], color='green', alpha=0.3, label='Ground Truth')
                ax.plot(t_all, fill_mocap[:, kp_idx, dim_idx], color='blue', alpha=0.8, label='Filled/Observed')
                
                for h in holes:
                    if kp_idx in h['missing_kps']:
                        ax.axvspan(h['start'], h['end'], color='red', alpha=0.15, label='Imputed Region' if h==holes[0] else "")

                ax.grid(True, alpha=0.3)
                if dim_idx == 0: ax.set_ylabel(kp_name, fontsize=10)
                if kp_idx == 0: ax.set_title(['X', 'Y', 'Z'][dim_idx], fontsize=11)

        handles, labels = axes[0].get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        axes[0].legend(by_label.values(), by_label.keys(), fontsize=8)
        
        plt.tight_layout(rect=[0, 0, 1, 0.97])
        model_slug = args.model.replace('/', '_')
        plot_path = PLOT_DIR / f"chronos2_imputation_{dataset_path.name}_{model_slug}.png"
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        print(f"📊 Visualization saved to: {plot_path}")
        plt.close(fig)
        
    except Exception as e:
        print(f"  ⚠️  Visualization failed: {e}")


# ==============================================================================
# Execution Branch: Inference (--default)
# ==============================================================================

def main_inference(args):

    # --------------------------------------------------------------------------
    # Resolve dataset path
    # --------------------------------------------------------------------------
    dataset_arg  = Path(args.dataset)
    dataset_path = dataset_arg if dataset_arg.is_absolute() else BASE_DATASETS_PATH / args.dataset

    if not dataset_path.exists():
        print(f"✗ Dataset path not found: {dataset_path}")
        sys.exit(1)

    multivariate_mode = args.multivariate
    per_keypoint = args.per_keypoint

    if per_keypoint and not multivariate_mode:
        print("⚠️  --per-keypoint requires --multivariate true. Enabling it automatically.")
        multivariate_mode = True
    
    if args.per_axis:
        per_keypoint = True
        multivariate_mode = True

    print("\n" + "="*70)
    print("DISK → Chronos-2 Zero-Shot Motion Forecasting (Fixed Context API)")
    print("="*70)
    print(f"Dataset:       {dataset_path}")
    print(f"Model:         {args.model}")
    print(f"Variant:       {args.variant}")
    if args.per_axis:
        print(f"Mode:          MULTIVARIATE (per-axis: x/y/z grouped independently)")
    else:
        print(f"Mode:          {'MULTIVARIATE (per-keypoint)' if per_keypoint else 'MULTIVARIATE (all)' if multivariate_mode else 'UNIVARIATE'}")
    print("="*70)

    # --------------------------------------------------------------------------
    # STEP 1: Load mocap data
    # --------------------------------------------------------------------------
    print("\nLoading disk data...")
    disk_sequences, keypoint_names = load_disk_dataset(
        dataset_path, variant=args.variant, max_sequences=args.max_sequences,
        apply_VI=args.VI, apply_NC=args.NC,
    )

    target_indices, covariate_indices = resolve_keypoint_split(
        keypoint_names, args.covariate_keypoints, args.target_keypoints,
    )
    target_names    = [keypoint_names[i] for i in target_indices]
    covariate_names = [keypoint_names[i] for i in covariate_indices]

    seq_len = disk_sequences[0].shape[0]
    context_length = int(args.context_length * seq_len) if args.context_length < 1.0 else int(args.context_length)
    prediction_length = seq_len - context_length

    actual_context_pct = f"{context_length/seq_len:.0%}"

    print(f"\nContext length:    {context_length} frames")
    print(f"Prediction length: {prediction_length} frames")

    # --------------------------------------------------------------------------
    # STEP 2: Initialise metric accumulators
    # --------------------------------------------------------------------------
    all_metrics = {
        'rmse_values':        [],
        'mpjpe_values':       [],
        'per_keypoint_mpjpe': {kp: [] for kp in target_names},
        'n_frames_total':     0,
    }

    # --------------------------------------------------------------------------
    # STEP 3: Load model
    # --------------------------------------------------------------------------
    if not CHRONOS_AVAILABLE:
        print("\nSkipping Chronos-2 inference (model not loaded)")
        return

    print("\n[STEP 3] Running Chronos-2 inference on all sequences...")
    pipeline = load_chronos_model(args.model, device_map="cuda")
    
    first_artefacts = {}

    # --------------------------------------------------------------------------
    # Inference loop
    # --------------------------------------------------------------------------
    for seq_idx, disk_array in enumerate(disk_sequences):

        target_array    = disk_array[:, target_indices, :]
        covariate_array = disk_array[:, covariate_indices, :] if covariate_indices else None

        chronos_inputs, ground_truth_mocap, group_ids = disk_array_to_chronos_inputs(
            target_array=target_array,
            context_length=context_length,
            multivariate=multivariate_mode,
            per_keypoint=per_keypoint,
            per_axis=args.per_axis,
            covariate_array=covariate_array,
            covariate_names=covariate_names if covariate_indices else None,
            sequence_id=seq_idx
        )

        if seq_idx == 0:  
            if isinstance(chronos_inputs, list):
                print(f"  ✓ Multiple input dicts: {len(chronos_inputs)} groups")
                for group_idx, inp in enumerate(chronos_inputs):
                    n_vars = inp['target'].shape[0]
                    ctx_len = inp['target'].shape[1]
                    group_id = group_ids[group_idx] if group_idx < len(group_ids) else "?"
                    print(f"    Group {group_idx} ({group_id}): {n_vars} variables × {ctx_len} context frames")
                print(f"  ✓ Total: {len(group_ids)} groups")
            else:
                n_vars = chronos_inputs['target'].shape[0]
                ctx_len = chronos_inputs['target'].shape[1]
                print(f"  ✓ Single input dict: {n_vars} variables × {ctx_len} context frames")
                print(f"    Total coordinates: {n_vars * 1} (univariate would be {len(target_indices) * 3})")
                print(f"    Mode check: Multivariate" if n_vars > 1 else "    Mode check: Univariate!")
                print(f"  ✓ Group ID: {group_ids}")
        
        quantiles, mean = pipeline.predict_quantiles(
            inputs=chronos_inputs,
            prediction_length=prediction_length,
            quantile_levels=[0.1, 0.5, 0.9]
        )
        
        if seq_idx == 0:
            if isinstance(quantiles, list):
                print(f"  ✓ Output: {len(quantiles)} quantile tensor(s)")
                for group_idx, q_tensor in enumerate(quantiles):
                    if q_tensor.ndim == 3:
                        n_vars, pred_len, n_quantiles = q_tensor.shape
                        print(f"    Group {group_idx}: {n_vars} variables × {pred_len} pred frames × {n_quantiles} quantiles")
                    else:
                        print(f"    Group {group_idx}: shape {q_tensor.shape}")
            else:
                if quantiles.ndim == 3:
                    n_vars, pred_len, n_quantiles = quantiles.shape
                    print(f"  ✓ Single output tensor: {n_vars} variables × {pred_len} pred frames × {n_quantiles} quantiles")
                    is_multivar = n_vars > 1
                    print(f"    Multivariate check: {is_multivar} (expected {len(target_indices)} variables)")
                else:
                    print(f"  ✓ Output tensor shape: {quantiles.shape}")

        predicted_mocap, uncertainty = reshape_chronos_output_to_disk(
            quantiles_list=quantiles,
            K_tgt=len(target_indices),
            per_axis=args.per_axis
        )

        seq_metrics = compute_metrics(predicted_mocap, ground_truth_mocap, keypoint_names=target_names)

        all_metrics['rmse_values'].append(seq_metrics['RMSE'])
        all_metrics['mpjpe_values'].append(seq_metrics['MPJPE'])
        for kp_name, mpjpe in seq_metrics['per_keypoint_mpjpe'].items():
            all_metrics['per_keypoint_mpjpe'][kp_name].append(mpjpe)
        all_metrics['n_frames_total'] += seq_metrics['n_frames_evaluated']

        if seq_idx == 0:
            first_artefacts = {
                'predicted_mocap':    predicted_mocap,
                'ground_truth_mocap': ground_truth_mocap,
                'uncertainty':        uncertainty,
                'metrics':            seq_metrics,
                'target_array':       target_array,
            }

        if (seq_idx + 1) % max(1, len(disk_sequences) // 10) == 0 or seq_idx + 1 == len(disk_sequences):
            print(f"  Processed {seq_idx + 1}/{len(disk_sequences)} sequences")

    print(f"\n✓ Completed inference on {len(disk_sequences)} sequences")

    # --------------------------------------------------------------------------
    # STEP 4: Report aggregated metrics
    # --------------------------------------------------------------------------
    avg_rmse  = np.mean(all_metrics['rmse_values'])
    avg_mpjpe = np.mean(all_metrics['mpjpe_values'])

    print("\n[STEP 4] Aggregated Metrics:")
    print(f"    RMSE:  {avg_rmse:.6f} | MPJPE: {avg_mpjpe:.6f}")

    try:
        log_result(
            model=args.model,
            dataset=dataset_path.name,
            context_length=context_length,
            context_pct=actual_context_pct,
            mode='per_axis' if args.per_axis else ('per_keypoint' if per_keypoint else ('multivariate' if multivariate_mode else 'univariate')),
            covariates=covariate_names if covariate_indices else [],
            covariate_name=get_covariate_name(covariate_names if covariate_indices else []),
            rmse=avg_rmse,
            mpjpe=avg_mpjpe,
            per_keypoint_mpjpe={kp: np.mean(all_metrics['per_keypoint_mpjpe'][kp]) for kp in target_names},
            out_tsv=args.out_tsv,
            apply_VI=args.VI,
            apply_NC=args.NC
        )
    except Exception as e:
        print(f"⚠️  Failed to log result: {e}")

    # --------------------------------------------------------------------------
    # STEP 5: Visualisation
    # --------------------------------------------------------------------------
    print("\n[STEP 5] Plotting first sequence...")

    try:
        fa         = first_artefacts
        target_arr = fa['target_array']
        pred_mocap = fa['predicted_mocap']
        gt_mocap   = fa['ground_truth_mocap']
        unc        = fa['uncertainty']

        n_kp   = target_arr.shape[1]
        n_dims = 3

        fig_width  = max(seq_len // 10, n_dims * 7)
        fig_height = n_kp * 3

        fig, axes = plt.subplots(n_kp, n_dims,
                                 figsize=(fig_width, fig_height),
                                 sharex='all', sharey='col')
        if n_kp == 1:
            axes = axes.reshape(1, -1)
        axes = axes.flatten()

        cov_str = (f"Covariates: {covariate_names}" if covariate_names
                   else "Covariates: none")
        title = (
            f"RMSE: {avg_rmse:.4f} | MPJPE: {avg_mpjpe:.4f}\n"
            f"Model: {args.model} | Context: {context_length} frames "
            f"({context_length/seq_len:.0%}) | Prediction: {pred_mocap.shape[0]} frames\n"
            f"Dataset: {dataset_path.name} | Sequences: {len(disk_sequences)} | "
            f"Mode: {'MULTIVARIATE per-keypoint' if per_keypoint else 'MULTIVARIATE' if multivariate_mode else 'UNIVARIATE'}"
        )
        fig.suptitle(title, fontsize=13, y=0.98)

        t_ctx  = np.arange(0, context_length)
        t_pred = np.arange(context_length, context_length + pred_mocap.shape[0])
        dim_names = ['X', 'Y', 'Z']

        for kp_idx, kp_name in enumerate(target_names):
            for dim_idx in range(n_dims):
                ax     = axes[n_dims * kp_idx + dim_idx]
                ctx_d  = target_arr[:context_length, kp_idx, dim_idx]
                gt_d   = gt_mocap[:, kp_idx, dim_idx]
                pred_d = pred_mocap[:, kp_idx, dim_idx]
                unc_d  = unc[:, kp_idx, dim_idx]

                ax.plot(t_ctx,  ctx_d,  'o-', markersize=3, linewidth=1, label='context')
                ax.plot(t_pred, gt_d,   'o-', markersize=3, linewidth=1, label='ground truth')
                pl = ax.plot(t_pred, pred_d, 'o', markersize=4, label='prediction')

                if unc_d is not None and not np.all(np.isnan(unc_d)):
                    ax.fill_between(t_pred,
                                    pred_d - 3 * unc_d,
                                    pred_d + 3 * unc_d,
                                    color=pl[0].get_color(), alpha=0.2)

                ax.grid(True, alpha=0.3)
                if dim_idx == 0:
                    ax.set_ylabel(kp_name, fontsize=10)
                if kp_idx == 0:
                    ax.set_title(dim_names[dim_idx], fontsize=11)
                if kp_idx == n_kp - 1:
                    ax.set_xlabel('Frame')

            axes[n_dims * kp_idx].legend(fontsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.97])

        model_slug  = args.model.replace('/', '_')
        mode_suffix = '_mv_pa' if args.per_axis else ('_mv_pk' if per_keypoint else ('_mv' if multivariate_mode else '_uv'))
        covariate_name_str = get_covariate_name(covariate_names if covariate_indices else [])
        cov_suffix  = f"_{covariate_name_str}" if covariate_name_str else ''
        
        plot_filename = (
            f"chronos2_forecast_{dataset_path.name}_{model_slug}"
            f"_{context_length}{mode_suffix}{cov_suffix}.png"
        )
        
        plot_path = PLOT_DIR / plot_filename
        
        plt.savefig(plot_path, dpi=100, bbox_inches='tight')
        print(f"📊 Visualization saved to: {plot_path}")
        plt.close(fig)

    except Exception as e:
        print(f"  ⚠️  Visualization failed: {e}")


# ==============================================================================
# Main Entry Point
# ==============================================================================

def main():
    parser = create_arg_parser()
    args = parser.parse_args()
    
    if args.experiments_file is not None:
        run_experiments_from_file(args.experiments_file, args.out_tsv)
    elif args.disk or args.disk_no_reg:
        main_imputation(args)
        print_ranking_table(args.out_tsv)
    else:
        main_inference(args)
        print_ranking_table(args.out_tsv)

if __name__ == "__main__":
    main()