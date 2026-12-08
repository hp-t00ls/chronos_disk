"""
Evaluation entry point: python DISK/test_fillmissing.py (Hydra, DISK/conf/conf_test.yaml).

evaluate() loads each checkpoint of evaluate.checkpoints with its own training config, draws holes on the test
windows of dataset.name (hole seed feed_data.transforms.add_missing.seed, evaluate.n_repeat draws), scores the
models against linear / cubic / PCHIP interpolation, and writes the tables to the run folder:
mean_metrics_<n>_repeats.tsv (RMSE, MPJPE, PCK), per keypoint, per hole length, per window
(total_metrics_repeat-<i>.tsv) and, for mu_sigma / quantile models, uncertainty scores
(correlation_metrics_<n>_repeats.tsv). Options: realistic test (evaluate.real_gaps), window length,
smaller skeletons (evaluate.keep_keypoints), saved windows for figures (evaluate.save_windows).
"""
import os, sys
from glob import glob
from pathlib import Path
import logging
import json
import re

import tqdm
from scipy.stats import pearsonr, norm
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import gc
import hydra
from omegaconf import DictConfig, OmegaConf
import h5py

from DISK.utils.dataset_utils import load_datasets, chronos_collate_fn, _leaf_datasets
from DISK.utils.utils import read_constant_file, plot_save, compute_interp, find_holes, read_constants_from_h5, load_proba_from_h5, \
    load_checkpoint, create_model_ranking, compare_model_training, compute_present_timepoints_pct, get_group_max_divider, \
    get_checkpoint_model_divider
from DISK.utils.transforms import init_transforms, reconstruct_before_normalization, dataset_extent
from DISK.utils.train_fillmissing import construct_NN_model, feed_forward_list, _rmse, _to_rows
from DISK.models.transformer import resolve_group_attn_mode
from DISK.utils.coordinates_utils import plot_sequence
from DISK.models.graph import Graph

import torch


def window_rmse(output, full_data, mask_holes):
    """Per-window RMSE (batch,) from the SAME implementation training and eval use (_rmse): the
    per-keypoint Euclidean RMSE over the window's missing keypoints. output, full_data, mask_holes:
    numpy (batch, time, keypoints, coordinates), the mask repeated on every coordinate. The
    per-hole rows of the results keep their own pooling (one hole at a time) -- same squared error
    per keypoint, finer breakdown."""
    # A window with nothing scored (evaluate.real_gaps: a window inside a stretch where every keypoint is missing)
    # gets NaN instead of stopping the test; otherwise every window has holes, as before.
    scored = mask_holes.reshape(mask_holes.shape[0], -1).sum(axis=1) > 0
    out = np.full(full_data.shape[0], np.nan)
    if scored.any():
        tensors = [_to_rows(torch.from_numpy(np.ascontiguousarray(a[scored]))) for a in (full_data, output, mask_holes)]
        B, K = int(scored.sum()), full_data.shape[2]
        rmse, _ = _rmse(*tensors, torch.arange(B).repeat_interleave(K))
        out[scored] = rmse.numpy()
    return out
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


def method_param_legend(order):
    """The one layout for every model-comparison plot (hue='method_param'): seaborn's own
    legend, full method_param labels, left-aligned under the figure. Inside the axes, the long
    labels overflow the canvas and get cut off, and cover the data. Call it last in the plot
    function. seaborn's axes legend is taken out before tight_layout (which would otherwise
    reserve room for its overflow) and put back as a figure legend hanging below the axes;
    plot_save's bbox_inches='tight' then grows the saved image to include it.
    :param order: method_param values in legend order (shared_model_colors' keys), so every plot
        lists the models the same way whatever order seaborn met them in the data."""
    legend = plt.gca().get_legend()
    entries = sorted(zip(legend.legend_handles, [t.get_text() for t in legend.get_texts()]),
                     key=lambda e: order.index(e[1]))
    handles, labels = zip(*entries)
    legend.remove()
    plt.tight_layout()
    plt.gcf().legend(handles, labels, title='method_param', loc='upper left', bbox_to_anchor=(0, 0), frameon=True)

# =========================================================================================
# DIAGNOSTIC PLOTTING FUNCTION
# =========================================================================================
def plot_missingness_bars(mask, keypoint_names, dataset_name, output_path):
    """
    Generates bar plots showing dataset missingness diagnostics from a binary mask.
    mask shape: (N_seqs, Time, K_kps) OR (N_seqs, Time) where 1/True indicates a missing frame.
    """
    mask = mask.astype(bool)

    # HANDLE 2D OR 3D MASKS AUTOMATICALLY
    if mask.ndim == 2:
        # If shape is (N_seqs, Time), expand it across keypoints so downstream logic still works
        n_seqs, seq_len = mask.shape
        n_kps = len(keypoint_names)
        # Broadcast the same mask across all keypoints: (N_seqs, Time, K_kps)
        mask = np.repeat(mask[:, :, np.newaxis], n_kps, axis=2)
    elif mask.ndim == 3:
        n_seqs, seq_len, n_kps = mask.shape
    else:
        raise ValueError(f"Expected mask to be 2D or 3D, got shape {mask.shape}")

    # 1. Number of distinct hole segments per sequence
    seq_mask = mask.any(axis=2)
    holes_per_seq = (
        np.diff(seq_mask.astype(int), axis=1, prepend=0) == 1
    ).sum(axis=1)

    # 2. Total number of holes per keypoint
    holes_per_kp = (
        (np.diff(mask.astype(int), axis=1, prepend=0) == 1).sum(axis=1).sum(axis=0)
    )

    # 3. Simultaneous holes (how many KPs missing at once?)
    simultaneous_kps = mask.sum(axis=2).flatten()
    simultaneous_kps = simultaneous_kps[simultaneous_kps > 0]

    # 4. Average Hole Length per Keypoint
    avg_hole_len_per_kp = []
    for k in range(n_kps):
        kp_mask = mask[:, :, k]  # Shape: (N_seqs, Time)
        lengths = []
        for seq_idx in range(n_seqs):
            padded = np.pad(kp_mask[seq_idx].astype(int), (1, 1), "constant")
            diffs = np.diff(padded)
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            lengths.extend(ends - starts)
        avg_len = np.mean(lengths) if len(lengths) > 0 else 0
        avg_hole_len_per_kp.append(avg_len)

    # --- PLOTTING ---
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    main_title = f"Dataset: {dataset_name}\nMissingness Diagnostics ({n_seqs} Sequences Evaluated)"
    fig.suptitle(main_title, fontsize=16, y=0.98, fontweight="bold")

    sns.countplot(x=holes_per_seq, ax=axes[0, 0], palette="viridis")
    axes[0, 0].set_title("Hole Segments per Sequence", fontsize=13)
    axes[0, 0].set_xlabel("Number of Holes in a Sequence", fontsize=11)
    axes[0, 0].set_ylabel("Count of Sequences", fontsize=11)

    sns.barplot(x=keypoint_names, y=holes_per_kp, ax=axes[0, 1], palette="magma")
    axes[0, 1].set_title("Total Occurrences of Holes per Keypoint", fontsize=13)
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Total Occurrences Across Dataset", fontsize=11)
    axes[0, 1].tick_params(axis="x", rotation=45)

    if len(simultaneous_kps) > 0:
        sns.countplot(x=simultaneous_kps, ax=axes[1, 0], palette="mako")
    axes[1, 0].set_title("Simultaneous Missing Keypoints", fontsize=13)
    axes[1, 0].set_xlabel("Number of Keypoints Missing Simultaneously", fontsize=11)
    axes[1, 0].set_ylabel("Count of Frames", fontsize=11)

    sns.barplot(
        x=keypoint_names, y=avg_hole_len_per_kp, ax=axes[1, 1], palette="crest"
    )
    axes[1, 1].set_title("Average Hole Length per Keypoint", fontsize=13)
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("Average Length (Frames)", fontsize=11)
    axes[1, 1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def get_data_paths(basedir, name_or_path):
    import glob
    """
    Resolves absolute/relative paths and dynamically checks if the target 
    is an HDF5 or NPZ file.
    """
    if os.path.isabs(name_or_path):
        target = name_or_path
    else:
        target = os.path.join(basedir, 'datasets', name_or_path)

    if os.path.isfile(target):
        data_file = target
        data_dir = os.path.dirname(target)
        ext = os.path.splitext(target)[1][1:] 
    else:
        data_dir = target
        if os.path.exists(os.path.join(data_dir, 'dataset_w-all-nans.h5')):
            data_file = os.path.join(data_dir, 'dataset_w-all-nans.h5')
            ext = 'h5'
        else:
            npz_files = glob.glob(os.path.join(data_dir, '*.npz'))
            if len(npz_files) > 0:
                data_file = npz_files[0]
                ext = 'npz'
            else:
                data_file = os.path.join(data_dir, 'dataset_w-all-nans.h5')
                ext = 'h5'

    constant_file = os.path.join(data_dir, 'constants.py')
    return data_dir, data_file, constant_file, ext

# central interval a quantile model's Gaussian sigma is read from (q0.1 and q0.9)
CENTRAL_LEVEL = 0.8
# Chronos-2's 21-level grid: the levels a mu_sigma model's quantiles are computed at (mu + sigma * Phi^-1(q))
GRID_21 = [0.01, 0.05] + [round(0.05 * i, 2) for i in range(2, 19)] + [0.95, 0.99]
# probabilistic scores, read from each model's own quantiles (no Gaussian assumption for quantile models):
# - quantile loss on Chronos' WQL levels 0.1 ... 0.9 (every quantile grid used here contains them)
# - coverage and mean width of the central intervals of these nominal levels, when the model has both ends
#   (9-level grid 0.1 ... 0.9: 20-80 %; 21-level grid and mu_sigma: all)
QLOSS_LEVELS = [round(0.1 * i, 1) for i in range(1, 10)]
COVERAGE_LEVELS = [0.2, 0.4, 0.6, 0.8, 0.9, 0.98]


def gives_sigma(cfg_model):
    """True if the model gives an uncertainty: a Gaussian head (training.mu_sigma) or quantiles."""
    return bool(cfg_model.training.get('mu_sigma', False)) or cfg_model.training.loss.get('type') == 'quantile'


def predictive_interval(unc, de_out, cfg_model, n_dim):
    """
    The interval a model's uncertainty gives around each prediction, in the model's (normalised) units, and its
    width in Gaussian standard deviations: (low, high, n_sigmas), low/high (batch, time, keypoints, n_dim).
    mu_sigma: mu -/+ sigma (2 sigmas wide). Quantiles: the central CENTRAL_LEVEL interval (q0.1 and q0.9: a
    Gaussian with the same spread has sigma = (q0.9 - q0.1) / 2.563). Untransforming low and high (instead of sigma itself)
    puts sigma in the prediction's own coordinates whatever the normalisation (offsets cancel, scales apply).
    """
    if cfg_model.training.get('mu_sigma', False):
        sigma = unc[..., :n_dim]
        return de_out - sigma, de_out + sigma, 2.
    levels = [round(float(level), 6) for level in cfg_model.training.loss.quantile_levels]
    q = unc.reshape(*unc.shape[:3], len(levels), -1)[..., :n_dim]   # (batch, time, keypoints, Q, n_dim)
    lo_level, hi_level = round((1 - CENTRAL_LEVEL) / 2, 6), round((1 + CENTRAL_LEVEL) / 2, 6)
    if lo_level not in levels or hi_level not in levels:
        raise ValueError(f'the uncertainty test needs quantile levels {lo_level} and {hi_level}; '
                         f'training.loss.quantile_levels is {levels}')
    return (q[..., levels.index(lo_level), :], q[..., levels.index(hi_level), :],
            float(norm.ppf(hi_level) - norm.ppf(lo_level)))


def predictive_quantiles(unc, x_output, sigma, cfg_model, n_dim, untransform):
    """
    A model's predictive quantiles in the coordinates of its scored prediction x_output: (levels, values), values
    (batch, time, keypoints, Q, n_dim), sorted along Q.
    mu_sigma: mu + sigma * Phi^-1(q) on GRID_21 (sigma already in x_output's coordinates).
    Quantiles: the model's own levels, each untransformed (untransform: array -> array, identity when the
    predictions stay normalised); sorting puts them back in order if an untransform flips an axis (q -> 1 - q)
    and repairs crossed quantiles (monotone rearrangement).
    """
    if cfg_model.training.get('mu_sigma', False):
        z = norm.ppf(GRID_21)[:, None]
        return GRID_21, x_output[..., None, :] + sigma[..., None, :] * z
    levels = [round(float(level), 6) for level in cfg_model.training.loss.quantile_levels]
    q = unc.reshape(*unc.shape[:3], len(levels), -1)[..., :n_dim]
    q = np.stack([untransform(q[..., k, :]) for k in range(len(levels))], axis=-2)
    return levels, np.sort(q, axis=-2)


# =========================================================================================
# MAIN EVALUATION
# =========================================================================================


@hydra.main(version_base=None, config_path="conf", config_name="conf_test")
def evaluate(_cfg: DictConfig) -> None:
    """Hydra entry point: test every checkpoint of evaluate.checkpoints on dataset.name (see the module
    docstring for what is written)."""
    import random
    seed = 0
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    outputdir = os.getcwd()
    basedir = hydra.utils.get_original_cwd()
    logging.info(f'[BASEDIR] {basedir}')
    logging.info(f'[OUTPUT DIR] {outputdir}')
    
    if _cfg.evaluate.n_repeat == 0:
        _cfg.evaluate.n_repeat = 1

    logging.info(f'{_cfg}')

    # 1. LOAD MODEL CONFIGS FIRST (To infer dataset name if missing)
    paths_to_models = []
    model_configs = []
    for cf in _cfg.evaluate.checkpoints:
        cf_abs = cf if os.path.isabs(cf) else os.path.join(basedir, cf)
        config_file = os.path.join(cf_abs, '.hydra', 'config.yaml')
        if os.path.isfile(cf_abs):
            # A checkpoint file rather than a run dir, e.g. a model_reached_<factor>x_epoch<N> kept
            # by training.comparison.save_reached; its run's config sits next to it.
            logging.info(f'Found model at path {cf_abs}')
            paths_to_models.append(cf_abs)
            cfg_model = OmegaConf.load(os.path.join(os.path.dirname(cf_abs), '.hydra', 'config.yaml'))
            if not cfg_model.training.get('mu_sigma'):
                cfg_model.training['mu_sigma'] = False
            model_configs.append(cfg_model)
        elif os.path.exists(config_file):
            cfg_model = OmegaConf.load(config_file)
            logging.info(f'Found model at path {cf_abs}')
            model_path = glob(os.path.join(cf_abs, 'model_epoch*'))[0] 
            paths_to_models.append(model_path)
            if not cfg_model.training.get('mu_sigma'):
                cfg_model.training['mu_sigma'] = False
            model_configs.append(cfg_model)
        else:
            for path in Path(cf_abs).rglob('model_epoch*'):
                logging.info(f'Found model at path {str(path)}')
                paths_to_models.append(str(path))
                config_file = os.path.join(os.path.dirname(path), '.hydra', 'config.yaml')
                cfg_model = OmegaConf.load(config_file)
                if not cfg_model.training.get('mu_sigma'):
                    cfg_model.training['mu_sigma'] = False
                model_configs.append(cfg_model)

    n_models = len(paths_to_models)
    logging.info(f'Number of compared models: {n_models}')
    if n_models == 0:
        sys.exit('No files found.')

    # Infer dataset name if missing
    if not _cfg.dataset.name:
        if model_configs:
            inferred_dataset_name = model_configs[0].dataset.name
            logging.info(f'dataset.name was empty, inferred from checkpoint: {inferred_dataset_name}')
            _cfg.dataset.name = inferred_dataset_name
        else:
            raise ValueError('dataset.name is empty and no checkpoints were loaded')

    # 2. DETERMINE MULTI-SKELETON CAPABILITY
    net_type = model_configs[0].network.type.lower()
    group_attn_mode = resolve_group_attn_mode(model_configs[0].network) if 'chronos_disk' in net_type else None
    
    if hasattr(_cfg.dataset, 'group') and _cfg.dataset.group:
        yaml_dataset_group = list(_cfg.dataset.group)
    else:
        yaml_dataset_group = [_cfg.dataset.name]

    # Only a model whose group attention can take several skeletons (multivariate / univariate) is
    # evaluated on every dataset of dataset.group at once; any other model gets the first one only.
    if group_attn_mode in ('multivariate', 'univariate'):
        eval_dataset_group = yaml_dataset_group
    else:
        eval_dataset_group = [yaml_dataset_group[0]]

    primary_dataset_name = eval_dataset_group[0]

    # 3. RESOLVE PRIMARY DATASET PATHS (Needed to init the model)
    _, primary_data_file, primary_const_file, primary_ext = get_data_paths(basedir, primary_dataset_name)

    if os.path.exists(primary_const_file):
        dataset_constants = read_constant_file(primary_const_file)
    elif primary_ext == 'h5' and os.path.exists(primary_data_file):
        dataset_constants = read_constants_from_h5(primary_data_file)
    else:
        raise ValueError(f'Neither constants.py nor valid dataset found for {primary_dataset_name}')
    if _cfg.evaluate.get('window_length', None):   # evaluate.window_length: test windows of this length
        dataset_constants.SEQ_LENGTH = int(_cfg.evaluate.window_length)

    if _cfg.dataset.skeleton_file is not None:
        skeleton_file_path = os.path.join(basedir, 'datasets', _cfg.dataset.skeleton_file)
        skeleton_graph = Graph(file=skeleton_file_path)
        if not os.path.exists(skeleton_file_path):
            raise ValueError(f'no skeleton file found in', skeleton_file_path)
    else:
        skeleton_graph = None
        skeleton_file_path = None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info("Device: {}".format(device))

    # 4. INITIALIZE MODELS
    logging.info('Loading prediction model...')
    models = []
    model_dividers = []
    model_name = []
    for imodel, model_cfg in enumerate(model_configs):
        model_net_type = model_cfg.network.type.lower()
        if 'chronos_disk' in model_net_type:
            # This checkpoint's real channel width may differ from the dataset being evaluated
            # here (e.g. a model trained on a mixed 2D+3D group, evaluated against just the 2D
            # dataset). Its own weights say what that width is; fall back to its training
            # group's max DIVIDER only if they cannot be read.
            model_divider = get_checkpoint_model_divider(paths_to_models[imodel], device='cpu')
            if model_divider is None:
                if hasattr(model_cfg.dataset, 'group') and model_cfg.dataset.group:
                    model_dataset_group = list(model_cfg.dataset.group)
                else:
                    model_dataset_group = [model_cfg.dataset.name]
                model_divider = get_group_max_divider(basedir, model_dataset_group, get_data_paths)
        else:
            model_divider = None
        model_dividers.append(model_divider)
        models.append(construct_NN_model(model_cfg, dataset_constants, skeleton_file_path, device, model_divider=model_divider))
        full_name = ''
        for ini, name_item in enumerate(_cfg.evaluate.name_items):
            val = model_cfg[name_item[0]]
            for item in name_item[1:]:
                val = val[item]
            if ini == 0:
                full_name = f'{name_item[-1]}-{val}'
            else:
                full_name += f'_{name_item[-1]}-{val}'
        
        checkpoint_dir = os.path.dirname(paths_to_models[imodel])
        checkpoint_id = os.path.basename(checkpoint_dir)
        full_name += f'_{checkpoint_id}'
        if not os.path.basename(paths_to_models[imodel]).startswith('model_epoch'):
            # another checkpoint of a run (e.g. model_reached_1.00x_epoch12) -- keep it apart from the run's best
            full_name += f'_{os.path.basename(paths_to_models[imodel])}'
        
        model_name.append(full_name)
        logging.info(f'Network {full_name} constructed')

    # One color per model, shared by every plot this test run makes (the per-repeat
    # lineplot_length/lineplot_all_length/barplot_RMSE_keypoint below, and the aggregated
    # keypoint_metrics/length_hole_metrics plots after the n_repeat loop) -- keyed on the raw
    # method_param string, since that's the one identifier every plot already carries. Without
    # this, each plot picked its own colors independently (sns.lineplot's own default hue
    # assignment, or a separately-computed husl palette per function), so the same checkpoint
    # could render in a different color from one plot to the next. Sorted alphabetically (not by
    # evaluate.checkpoints order) so the mapping doesn't reshuffle if the config list is reordered.
    # The no-training baselines are pinned to greys.
    _sorted_model_names = sorted(model_name)
    _shared_palette = sns.color_palette('deep', n_colors=max(len(_sorted_model_names), 8))
    shared_model_colors = {name: _shared_palette[i] for i, name in enumerate(_sorted_model_names)}
    shared_model_colors['linear_interp'] = '#808080'
    shared_model_colors['cubic_spline'] = '#B0B0B0'
    shared_model_colors['pchip_spline'] = '#5A5A5A'

    for path, model in zip(paths_to_models, models):
        load_checkpoint(model, None, path, device)
        model.eval()

    # 5. LOAD DATASETS (Looping over all permitted configs)
    test_ds_list = []
    primary_train_dataset = None  # We need to save the first train set to access its metadata (like PCK thresholds) later

    logging.info(f'Loading datasets for evaluation ({len(eval_dataset_group)} dataset(s))...')
    for name in eval_dataset_group:
        
        # Sanitize config to prevent NoneType errors inside transforms.py
        from omegaconf import open_dict
        with open_dict(_cfg):
            _cfg.dataset.name = os.path.basename(name)
            if hasattr(_cfg.feed_data.transforms.add_missing, 'files') and _cfg.feed_data.transforms.add_missing.files is None:
                del _cfg.feed_data.transforms.add_missing['files']

        data_dir, data_file, constant_file_path, ext = get_data_paths(basedir, name)
        
        # Reload constants specifically for this dataset iteration (in case kps vary)
        if os.path.exists(constant_file_path):
            ds_constants = read_constant_file(constant_file_path)
        elif ext == 'h5' and os.path.exists(data_file):
            ds_constants = read_constants_from_h5(data_file)
        else:
            ds_constants = dataset_constants
        if _cfg.evaluate.get('window_length', None):
            ds_constants.SEQ_LENGTH = int(_cfg.evaluate.window_length)

        if ext == 'h5' and os.path.exists(data_file):
            with h5py.File(data_file, 'r') as h5f:
                if 'metadata' in h5f:
                    available_configs = list(h5f['metadata'].keys())
                    target_config = available_configs[0] if available_configs else 'skeleton_00'
                else:
                    target_config = 'skeleton_00'
            proba_df, length_proba_df = load_proba_from_h5(data_file, config_name=target_config)
        else:
            indep = _cfg.feed_data.transforms.add_missing.get('indep_keypoints', True)
            suffix = '' if indep else '_set_keypoints'
            
            p_missing_path = os.path.join(data_dir, f'proba_missing{suffix}.csv')
            p_length_path = os.path.join(data_dir, f'proba_missing_length{suffix}.csv')
            
            if os.path.exists(p_missing_path) and os.path.exists(p_length_path):
                proba_df = pd.read_csv(p_missing_path)
                length_proba_df = pd.read_csv(p_length_path)
            else:
                proba_df, length_proba_df = None, None

        whole_frame_proba = float(_cfg.evaluate.get('whole_frame_proba', 0))
        if whole_frame_proba > 0:
            # evaluate.whole_frame_proba: test windows also get, with this probability, one gap where every keypoint
            # is missing at once (whole_frame_length frames), on top of the usual holes -- full tracking dropouts
            from omegaconf import open_dict
            with open_dict(_cfg):
                _cfg.feed_data.transforms.add_missing.whole_frame_proba = whole_frame_proba
                _cfg.feed_data.transforms.add_missing.whole_frame_length = list(
                    _cfg.evaluate.get('whole_frame_length', [4, 12]))
                _cfg.feed_data.transforms.add_missing.whole_frame_train_only = False

        keep_keypoints = _cfg.evaluate.get('keep_keypoints', None)
        if keep_keypoints:
            # evaluate.keep_keypoints: every test window keeps only this many keypoints (those with a hole + random
            # others), removed before normalisation, as if the dataset had a smaller skeleton (SubsetKeypoints)
            from omegaconf import open_dict
            with open_dict(_cfg):
                _cfg.feed_data.transforms.subset_keypoints = int(keep_keypoints)

        gap_scale = float(_cfg.evaluate.get('gap_scale', 1))
        if gap_scale != 1 and length_proba_df is not None:
            # evaluate.gap_scale: every hole length x gap_scale (the gaps between holes unchanged): long dropouts
            length_proba_df = length_proba_df.copy()
            holes = length_proba_df['keypoint'].astype(str) != 'non_missing'
            length_proba_df.loc[holes, 'length'] = (length_proba_df.loc[holes, 'length'].astype(float)
                                                    * gap_scale).round().astype(int)

        transforms, _ = init_transforms(
            _cfg, 
            ds_constants.KEYPOINTS, 
            ds_constants.DIVIDER,
            ds_constants.SEQ_LENGTH, 
            basedir, 
            outputdir,
            dataset_name=name,
            init_proba_df=proba_df,          
            length_proba_df=length_proba_df  
        )

        dataset_outputs = load_datasets(
            dataset_name=name,
            dataset_constants=ds_constants,
            transform=transforms,
            dataset_type='full_length',
            # evaluate.real_gaps: test windows cut from the recordings WITH their real missing values
            suffix='_w-all-nans' if _cfg.evaluate.get('real_gaps', False) else '_w-0-nans',
            root_path=basedir,
            outputdir=outputdir,
            label_type=None,
            verbose=_cfg.feed_data.verbose,
            keypoints_bool=True,
            skeleton_file=skeleton_file_path,
            stride=_cfg.dataset.stride,
            length_sample=ds_constants.SEQ_LENGTH,
            freq=ds_constants.FREQ,
            return_per_config=True,
        )

        # Safely unpack and aggregate testing sets
        if len(dataset_outputs) == 4:
            tr_ds, val_dataset, test_dataset, local_test_ds_list = dataset_outputs
            if primary_train_dataset is None:
                primary_train_dataset = tr_ds
            test_ds_list.extend(local_test_ds_list)
        else:
            tr_ds, val_dataset, test_dataset = dataset_outputs
            if primary_train_dataset is None:
                primary_train_dataset = tr_ds
            if test_dataset is not None:
                test_dataset.group_name = name
                test_ds_list.append(test_dataset)

    # evaluate.max_windows: test on at most that many windows per test set, evenly spaced over the set (every
    # recording keeps its share; the same windows every run), for test sets too large to score whole
    def windows_to_test(ds):
        max_windows = _cfg.evaluate.get('max_windows', None)
        if max_windows is None or len(ds) <= max_windows:
            return ds
        logging.info(f'evaluate.max_windows: {max_windows} of {len(ds)} windows')
        return Subset(ds, np.linspace(0, len(ds) - 1, int(max_windows)).round().astype(int).tolist())

    test_loaders = [
        DataLoader(windows_to_test(ds), batch_size=_cfg.evaluate.batch_size, shuffle=False,
                num_workers=_cfg.evaluate.n_cpus)
        for ds in test_ds_list
    ]

    # evaluate.clip_to_arena: imputed coordinates are clipped to the box the dataset's recorded keypoints
    # never leave, a stand-in for the walls and floor of its arena (dataset_extent).
    arena = {}
    if _cfg.evaluate.get('clip_to_arena', False):
        if not _cfg.evaluate.original_coordinates:
            raise ValueError('evaluate.clip_to_arena needs evaluate.original_coordinates=true: the box is in recorded units')
        for name in {leaf.dataset_origin.split('__')[0] for ds in test_ds_list for leaf in _leaf_datasets(ds)}:
            arena[name] = dataset_extent(basedir, name, dataset_constants.DIVIDER)
        logging.info(f'Clipping imputed coordinates to the arena: {arena}')

    if _cfg.evaluate.original_coordinates:
        # max_dist_bw_keypoints of the first training dataset we loaded; an h5 dataset is a
        # ConcatDataset of one dataset per skeleton config, each with its own -- the dataset's is the largest
        if primary_train_dataset is not None:
            max_dist = max(ds.kwargs['max_dist_bw_keypoints'] for ds in _leaf_datasets(primary_train_dataset))
            pck_final_threshold = max_dist * _cfg.evaluate.threshold_pck
        else:
            logging.warning("No training dataset found to extract max_dist_bw_keypoints. Defaulting to fallback PCK threshold.")
            pck_final_threshold = 2 * np.sqrt(dataset_constants.DIVIDER) * _cfg.evaluate.threshold_pck
    else:
        # when normalized coordinates, approximation of the PCK score from the furthest away points could be (1, 1, 1) and (-1, -1, -1)
        # divider should be 2 in 2D and 3 in 3D
        pck_final_threshold = 2 * np.sqrt(dataset_constants.DIVIDER) * _cfg.evaluate.threshold_pck
        
    pck_name = f'PCK@{_cfg.evaluate.threshold_pck}'

    criterion_seq = nn.L1Loss(reduction='none')

    logging.info("\n" + "="*70)
    logging.info("TEST SET PRESENT TIMEPOINTS ANALYSIS")
    logging.info("="*70)

    total_elements = 0
    total_present = 0
    logging.info("Dataset configs:")
    for ds, test_loader in zip(test_ds_list, test_loaders):
        group_name = getattr(ds, 'group_name', None)
        config_label = group_name.split('/')[-1] if group_name else 'unknown_config'
        kps = getattr(ds, 'keypoint_names', dataset_constants.KEYPOINTS)
        logging.info(f"  [{config_label}] {len(kps)} keypoints: {', '.join(str(k) for k in kps)}")
        for data_dict in test_loader:
            mask = data_dict['mask_holes'].numpy()
            total_elements += mask.size
            total_present += np.sum(mask == 0)

    pct = (total_present / total_elements) * 100 if total_elements > 0 else 0
    logging.info(f"Test set total evaluated keypoint-time series rows: {total_elements // dataset_constants.SEQ_LENGTH}")
    logging.info(f"Overall Present Timepoints: {pct:.2f}%")
    logging.info("="*70 + "\n")

    plots_dir = os.path.join(outputdir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    visualize_val_outputdir = os.path.join(outputdir, 'visualize_prediction')
    os.makedirs(visualize_val_outputdir, exist_ok=True)

    mean_RMSE = []
    all_thresholding = []  # per-repeat thresholding_df, tagged with 'repeat' -- saved whether or
                            # not evaluate.plots.uncertainty_thresholding draws it
    all_correlation = []   # per-repeat (model, pearson r, p-value) -- saved whether or not
                            # evaluate.plots.uncertainty_correlation draws it
    id_sample = 0
    for i_repeat in range(_cfg.evaluate.n_repeat):
        suffix = _cfg.evaluate.suffix + f'_repeat-{i_repeat}'
        # Each repeat draws its own holes (seeded holes depend on (seed, epoch, sample index), so a
        # constant epoch made every repeat identical). Repeat 0 keeps the holes and windows of a single test.
        for leaf in (leaf for ds in test_ds_list for leaf in _leaf_datasets(ds)):
            leaf.set_epoch(i_repeat)
            if _cfg.evaluate.shift_windows:
                leaf.set_window_offset(i_repeat * leaf.stride // _cfg.evaluate.n_repeat)
        """RMSE computation"""
        # per model with an uncertainty: holes within 2 sigma, Gaussian NLL, over the repeat
        # and, from the model's own quantiles, quantile loss and central-interval coverage / width per nominal level
        calib = {i_model: dict(in_2sigma=0., n_values=0., nll=[], qloss=0.,
                               inside={c: 0. for c in COVERAGE_LEVELS}, width={c: 0. for c in COVERAGE_LEVELS},
                               has_level={c: False for c in COVERAGE_LEVELS})
                 for i_model in range(n_models)}
        total_rmse = {'id_sample': [], 'id_hole':[], 'keypoint':[], 'method':[], 'method_param':[],
                      'RMSE':[], 'MPJPE':[], pck_name:[], 'mean_uncertainty':[], 'length_hole':[],
                      'swap_kp_id': [], 'swap_length': [], 'average_dist_bw_swap_kp': []
                      }
    
        recording_of_sample = {}  # id_sample -> '<skeleton config>/<file>': windows of one recording are not independent
        n_clipped = n_imputed = 0  # clip_to_arena: imputed coordinates moved, out of all of them
        n_plots = 0
        """Visualization 3D, one timepoint each"""

        with torch.no_grad():
            logging.info(f'Starting evaluation...')
            # With shifted windows id_sample keeps counting across repeats: repeat 1's window k is
            # not repeat 0's, and consumers average per id_sample over repeats (paired_test_difference).
            if not _cfg.evaluate.shift_windows:
                id_sample = 0
            saved_windows = {}
            for ds, test_loader in zip(test_ds_list, test_loaders):
                config_label = ds.group_name.split('/')[-1] if ds.group_name else 'unknown_config'
                # This dataset's own keypoint list, not the global/primary dataset_constants.KEYPOINTS:
                # bogna_*_flatten_z is heterogeneous, so each config_XX sub-dataset can carry a
                # different keypoint set/count (see dataset_utils.py's per-group 'keypoints' attr).
                # Using the global list here made find_holes() fall back to placeholder names like
                # 'kp_9' for any keypoint past index len(dataset_constants.KEYPOINTS), which then
                # failed the .index() lookup below.
                ds_keypoints = list(getattr(ds, 'keypoint_names', dataset_constants.KEYPOINTS))
                for ind, data_dict in tqdm.tqdm(enumerate(test_loader),
                                                desc=f'Iterating on batch [{config_label}]',
                                                total=len(test_loader)):
                    """Compute the prediction from networks"""

                    data_with_holes = data_dict['X'].to(device)  # shape (timepoints, n_keypoints, 2 or 3 or 4)
                    data_full = data_dict['x_supp'].to(device)
                    mask_holes = data_dict['mask_holes'].to(device)
                    data_swapped_np = data_dict['x_swap'].detach().cpu().numpy() if 'x_swap' in data_dict \
                                    else np.zeros((_cfg.evaluate.batch_size, data_dict['X'].shape[1], len(ds_keypoints), dataset_constants.DIVIDER)) * np.nan
                    swap_bool = True if 'x_swap' in data_dict else False
                    assert not torch.any(torch.isnan(data_with_holes))
                    # evaluate.real_gaps: a real missing value is masked in the input like a hole but has no ground
                    # truth: it is never scored (score mask below); its NaN target is set to 0, never read.
                    target_valid_np = None
                    if _cfg.evaluate.get('real_gaps', False):
                        target_valid_np = (~torch.isnan(data_full).any(dim=-1)).cpu().numpy()
                        data_full = torch.nan_to_num(data_full, nan=0.0)
                    assert not torch.any(torch.isnan(data_full))

            
                    extra_kwargs = {}
                    
                    # Retrieve group_ids if provided by a loader (not applicable for heterogeneous evaluation)
                    if 'group_ids' in data_dict:
                        extra_kwargs['group_ids'] = data_dict['group_ids'].to(device)

                    # Retrieve attention_mask if present
                    if 'attention_mask' in data_dict:
                        extra_kwargs['attention_mask'] = data_dict['attention_mask'].to(device)
                    if 'location' in data_dict:
                        extra_kwargs['location'] = data_dict['location'].to(device)
                    if 'frame_rate' in data_dict:
                        extra_kwargs['frame_rate'] = data_dict['frame_rate'].to(device)
                        model_rate = _cfg.evaluate.get('model_frame_rate', None)
                        if model_rate is not None:   # the rate the MODEL is told (network.rate_aware_time); the data keeps its own
                            extra_kwargs['frame_rate'] = torch.full_like(extra_kwargs['frame_rate'], float(model_rate))
                        extra_kwargs['location_datasets'] = list(data_dict['dataset_origin'])  # one per window

                    # Forward pass (train_fillmissing.py will handle dynamic group_ids and flattening natively!)
                    de_outs, uncertainty_estimates, _, _, _ = feed_forward_list(
                        data_with_holes, mask_holes,
                        dataset_constants.DIVIDER, models,
                        model_configs, data_full=data_full,
                        criterion_seq=criterion_seq,
                        model_dividers=model_dividers,
                        **extra_kwargs
                    )
                    # A model trained on a mixed-dimensionality group outputs its group's max
                    # DIVIDER worth of channels, which may exceed this dataset's own DIVIDER --
                    # drop the extra (padded, meaningless for this dataset) channels now so every
                    # downstream metric/plot below operates on exactly dataset_constants.DIVIDER
                    # channels, as it already assumes.
                    de_outs = [de_out[..., :dataset_constants.DIVIDER] for de_out in de_outs]

                    full_data_np = data_full.detach().cpu().clone().numpy()
                    data_with_holes_np = data_with_holes.detach().cpu().numpy()

                    if _cfg.evaluate.original_coordinates:
                        full_data_np = reconstruct_before_normalization(full_data_np, data_dict, transforms)
                        data_with_holes_np = reconstruct_before_normalization(data_with_holes_np, data_dict, transforms)
                        if swap_bool:
                            data_swapped_np = reconstruct_before_normalization(data_swapped_np, data_dict, transforms)

                    """Linear interpolation"""
                    mask_holes_np = mask_holes.detach().cpu().numpy()
                    input_mask_np = mask_holes_np   # what the model and the interpolation baselines see as missing
                    if target_valid_np is not None:  # scored: only the holes on observed values
                        mask_holes_np = mask_holes_np * target_valid_np.astype(mask_holes_np.dtype)

                    ### put everything we need in numpy
                    indices_sample = data_dict['index'].detach().cpu().numpy()

                    reshaped_mask_holes = np.repeat(mask_holes_np, dataset_constants.DIVIDER, axis=-1).reshape(full_data_np.shape)
                    # gives the total number of missing values in a sample (can be from multiple keypoints):
                    n_missing = np.sum(mask_holes_np, axis=(1, 2))  ## (batch,)

                    x_outputs_np = [out.detach().cpu().numpy() for out in de_outs]
                    if _cfg.evaluate.original_coordinates:
                        x_outputs_np = [reconstruct_before_normalization(out, data_dict, transforms)
                                for out in x_outputs_np]
                    if arena:
                        low, high = arena[ds.dataset_origin.split('__')[0]]
                        clipped = [np.clip(out, low, high) for out in x_outputs_np]
                        n_clipped += sum(int(((new != out) & (reshaped_mask_holes > 0)).sum())
                                         for new, out in zip(clipped, x_outputs_np))
                        n_imputed += len(clipped) * int(reshaped_mask_holes.sum())
                        x_outputs_np = clipped

                    # sigmas_np: per model, a Gaussian sigma (batch, time, keypoints, n_dim) in the same coordinates
                    # as x_outputs_np (see predictive_interval), or None for a model without uncertainty
                    # qpreds_np: per model, its predictive quantiles (levels, values) in the same coordinates
                    # (see predictive_quantiles), or None
                    if _cfg.evaluate.original_coordinates:
                        untransform = lambda arr: reconstruct_before_normalization(arr, data_dict, transforms)
                    else:
                        untransform = lambda arr: arr
                    sigmas_np, qpreds_np = [], []
                    for i_model, unc in enumerate(uncertainty_estimates):
                        if unc is None or not gives_sigma(model_configs[i_model]):
                            sigmas_np.append(None)
                            qpreds_np.append(None)
                            continue
                        unc_np = unc.detach().cpu().numpy()
                        low, high, n_sigmas = predictive_interval(unc_np, de_outs[i_model].detach().cpu().numpy(),
                                                                  model_configs[i_model], dataset_constants.DIVIDER)
                        sigmas_np.append(np.abs(untransform(high) - untransform(low)) / n_sigmas)
                        qpreds_np.append(predictive_quantiles(unc_np, x_outputs_np[i_model], sigmas_np[-1],
                                                              model_configs[i_model], dataset_constants.DIVIDER,
                                                              untransform))
                    # per point: sum of sigma over the XYZ dimension on the holes, shape (batch, time, keypoint)
                    uncertainty = [None if sig is None else np.sum(sig * reshaped_mask_holes, axis=3) for sig in sigmas_np]

                    # de_out : model output, pytorch tensor of shape (batch, time, keypoints, n_dim)
                    euclidean_distance = [np.sqrt(np.sum(((out - full_data_np) ** 2) * reshaped_mask_holes, axis=3))
                                        for out in x_outputs_np]  # sum on the XYZ dimension, output shape (batch, time, keypoint)
                    pck = [euc <= pck_final_threshold for euc in euclidean_distance]
                    rmse = [np.sum(((out - full_data_np) ** 2) * reshaped_mask_holes, axis=3)
                                        for out in x_outputs_np]  # sum on the XYZ dimension, output shape (batch, time, keypoint)
                    # Whole-window RMSE, one per sample and model: the shared training/eval implementation.
                    window_rmse_models = [window_rmse(out, full_data_np, reshaped_mask_holes) for out in x_outputs_np]
                    # evaluate.save_windows: N > 0 saves the raw arrays of the first N windows of each config (for figures)
                    n_save = int(_cfg.evaluate.get('save_windows', 0) or 0)
                    saved = saved_windows.setdefault(config_label, 0)
                    if n_save and saved < n_save:
                        k = min(n_save - saved, full_data_np.shape[0])
                        np.savez(os.path.join(outputdir, f'windows_{config_label}_{saved}.npz'),
                                 full=full_data_np[:k], input_mask=input_mask_np[:k], scored_mask=mask_holes_np[:k],
                                 target_valid=(target_valid_np[:k] if target_valid_np is not None
                                               else np.ones(mask_holes_np[:k].shape, bool)),
                                 outputs=np.stack([o[:k] for o in x_outputs_np]), models=np.array(model_name),
                                 keypoints=np.array(ds_keypoints), frame_rate=float(dataset_constants.FREQ))
                        saved_windows[config_label] = saved + k

                    # No-training baselines, scored like the models: each fills the holes from the keypoint's own
                    # observed frames (see compute_interp). They need a frame on both sides of every hole, so
                    # only run with add_missing.pad > 0 on both sides.
                    baselines = {}
                    if np.min(_cfg.feed_data.transforms.add_missing.pad) > 0:
                        for baseline_name, kind in (('linear_interp', 'linear'), ('cubic_spline', 'cubic'),
                                                    ('pchip_spline', 'pchip')):
                            filled = compute_interp(data_with_holes_np, input_mask_np, ds_keypoints,
                                                    dataset_constants.DIVIDER, kind=kind)
                            sq_err = np.sum(((filled - full_data_np) ** 2) * reshaped_mask_holes, axis=3)  # (batch, time, keypoint)
                            baselines[baseline_name] = dict(data=filled, sq_err=sq_err, euclidean=np.sqrt(sq_err),
                                                            pck=np.sqrt(sq_err) <= pck_final_threshold,
                                                            window_rmse=window_rmse(filled, full_data_np, reshaped_mask_holes))
                        linear_interp_data = baselines['linear_interp']['data']  # the sample plots draw linear interpolation
                        window_rmse_linear = baselines['linear_interp']['window_rmse']
                        euclidean_distance_linear_interp = baselines['linear_interp']['euclidean']

                    # calibration on the scored holes: share of coordinates within 2 sigma (95.4 % for a calibrated
                    # Gaussian) and the Gaussian NLL per missing keypoint (summed over its coordinates)
                    scored = mask_holes_np > 0   # (batch, time, keypoint)
                    for i_model, sig in enumerate(sigmas_np):
                        if sig is None:
                            continue
                        err, sig_h = np.abs(x_outputs_np[i_model] - full_data_np)[scored], sig[scored]   # (n_points, n_dim)
                        c = calib[i_model]
                        c['in_2sigma'] += float(np.sum(err <= 2 * sig_h))
                        c['n_values'] += float(err.size)
                        c['nll'].append(np.sum(0.5 * np.log(2 * np.pi) + np.log(sig_h)
                                               + 0.5 * (err / sig_h) ** 2, axis=-1))
                        levels, values = qpreds_np[i_model]
                        y, v = full_data_np[scored], values[scored]   # (n_points, n_dim), (n_points, Q, n_dim)
                        for q in QLOSS_LEVELS:
                            e = y - v[:, levels.index(q)]
                            c['qloss'] += float(np.sum(np.maximum(q * e, (q - 1) * e)))
                        for cov in COVERAGE_LEVELS:
                            lo, hi = round((1 - cov) / 2, 6), round((1 + cov) / 2, 6)
                            if lo in levels and hi in levels:
                                v_lo, v_hi = v[:, levels.index(lo)], v[:, levels.index(hi)]
                                c['has_level'][cov] = True
                                c['inside'][cov] += float(np.sum((y >= v_lo) & (y <= v_hi)))
                                c['width'][cov] += float(np.sum(v_hi - v_lo))

                    for i_sample_in_batch in range(data_with_holes_np.shape[0]):
                        if n_missing[i_sample_in_batch] == 0:   # evaluate.real_gaps: a window with nothing to score
                            continue
                        swapped_kp_ids = np.unique(
                            np.where(data_swapped_np[i_sample_in_batch, ..., 0] != full_data_np[i_sample_in_batch, ..., 0])[
                                1])
                        swap_times = np.unique(
                            np.where(data_swapped_np[i_sample_in_batch, ..., 0] != full_data_np[i_sample_in_batch, ..., 0])[
                                0])
                        if len(swap_times) == 0:   # nothing differs from the swap reference (no swap in this window)
                            swap_length, swap_dist = 0, np.nan
                        else:
                            swap_length = np.max(swap_times) - np.min(swap_times) + 1
                            # euclidean distance between keypoints that are swapped during the swap
                            swap_dist = np.mean(np.sqrt(np.sum((data_swapped_np[i_sample_in_batch, swap_times][:,
                                                                swapped_kp_ids] - full_data_np[i_sample_in_batch, swap_times][:,
                                                                                swapped_kp_ids]) ** 2, axis=-1)))

                        ## gives the length of a hole, one keypoint at a time, a sample can have multiple holes one after the other:
                        id_hole = 0
                        out = find_holes(mask_holes_np[i_sample_in_batch], ds_keypoints, indep=False)
                        for o in out:  # (start, length, keypoint_name)
                            slice_ = tuple([i_sample_in_batch, slice(o[0], o[0] + o[1], 1), [ds_keypoints.index(kp) for kp in o[2].split(' ')]])
                            for i_model in range(n_models):
                                mean_euclidean = np.mean(euclidean_distance[i_model][slice_])
                                mean_rmse = np.sqrt(np.mean(rmse[i_model][slice_]))
                                mean_pck = np.sum(pck[i_model][slice_] * mask_holes_np[slice_])/ np.sum(mask_holes_np[slice_])
                                total_rmse['id_sample'].append(id_sample)
                                total_rmse['id_hole'].append(id_hole)
                                total_rmse['keypoint'].append(o[2])
                                total_rmse['method'].append(model_configs[i_model].network.type)
                                total_rmse['method_param'].append(model_name[i_model])
                                total_rmse['RMSE'].append(mean_rmse)
                                total_rmse['MPJPE'].append(mean_euclidean)
                                total_rmse[pck_name].append(mean_pck)
                                total_rmse['mean_uncertainty'].append(np.nan)
                                total_rmse['length_hole'].append(o[1])
                                total_rmse['swap_kp_id'].append(tuple(swapped_kp_ids))
                                total_rmse['swap_length'].append(swap_length)
                                total_rmse['average_dist_bw_swap_kp'].append(swap_dist)

                            for baseline_name, b in baselines.items():
                                total_rmse['id_sample'].append(id_sample)
                                total_rmse['id_hole'].append(id_hole)
                                total_rmse['keypoint'].append(o[2])
                                total_rmse['method'].append(baseline_name)
                                total_rmse['method_param'].append(baseline_name)
                                total_rmse['RMSE'].append(np.sqrt(np.mean(b['sq_err'][slice_])))
                                total_rmse['MPJPE'].append(np.mean(b['euclidean'][slice_]))
                                total_rmse[pck_name].append(np.sum(b['pck'][slice_] * mask_holes_np[slice_])
                                                            / np.sum(mask_holes_np[slice_]))
                                total_rmse['mean_uncertainty'].append(np.nan)
                                total_rmse['length_hole'].append(o[1])
                                total_rmse['swap_kp_id'].append(tuple(swapped_kp_ids))
                                total_rmse['swap_length'].append(swap_length)
                                total_rmse['average_dist_bw_swap_kp'].append(swap_dist)
                            id_hole += 1

                        ## the sample as a whole, not hole by hole
                        for baseline_name, b in baselines.items():
                            total_rmse['id_sample'].append(id_sample)
                            total_rmse['id_hole'].append(-1)
                            total_rmse['keypoint'].append('all')
                            total_rmse['method'].append(baseline_name)
                            total_rmse['method_param'].append(baseline_name)
                            total_rmse['RMSE'].append(b['window_rmse'][i_sample_in_batch])
                            total_rmse['MPJPE'].append(np.sum(b['euclidean'][i_sample_in_batch]) / n_missing[i_sample_in_batch])
                            total_rmse[pck_name].append(
                                np.sum(b['pck'][i_sample_in_batch] * mask_holes_np[i_sample_in_batch]) /
                                n_missing[i_sample_in_batch])
                            total_rmse['mean_uncertainty'].append(np.nan)
                            total_rmse['length_hole'].append(n_missing[i_sample_in_batch])
                            total_rmse['swap_kp_id'].append(tuple(swapped_kp_ids))
                            total_rmse['swap_length'].append(swap_length)
                            total_rmse['average_dist_bw_swap_kp'].append(swap_dist)
                        for i_model in range(n_models):
                            if uncertainty[i_model] is not None:
                                mean_uncertainty_model = np.sum(uncertainty[i_model][i_sample_in_batch]) / n_missing[i_sample_in_batch]
                            else:
                                mean_uncertainty_model = np.nan
                            total_rmse['id_sample'].append(id_sample)
                            total_rmse['id_hole'].append(-1)
                            total_rmse['keypoint'].append('all')
                            total_rmse['method'].append(model_configs[i_model].network.type)
                            total_rmse['method_param'].append(model_name[i_model])
                            total_rmse['RMSE'].append(window_rmse_models[i_model][i_sample_in_batch])
                            total_rmse['MPJPE'].append(np.sum(euclidean_distance[i_model][i_sample_in_batch]) / n_missing[i_sample_in_batch])
                            total_rmse[pck_name].append(
                                np.sum(pck[i_model][i_sample_in_batch] * mask_holes_np[i_sample_in_batch]) / n_missing[
                                    i_sample_in_batch])
                            total_rmse['mean_uncertainty'].append(mean_uncertainty_model)
                            total_rmse['length_hole'].append(n_missing[i_sample_in_batch])
                            total_rmse['swap_kp_id'].append(tuple(swapped_kp_ids))
                            total_rmse['swap_length'].append(swap_length)
                            total_rmse['average_dist_bw_swap_kp'].append(swap_dist)
                        recording_of_sample[id_sample] = f"{config_label}/{int(data_dict['indices_file'][i_sample_in_batch])}"
                        id_sample += 1

                    """VISUALIZATION, only first batch"""
                    if _cfg.evaluate.plots.get('sample_reconstruction', True) and n_plots < _cfg.evaluate.n_plots:
                        logging.info(f'Plotting sample: {n_plots} / {_cfg.evaluate.n_plots}')
                        potential_indices = np.where(n_missing > 0)[0]
                        np.random.seed(0)
                        for i in np.random.choice(potential_indices,  #full_data_np.shape[0],
                                                min(len(potential_indices), _cfg.evaluate.n_plots),
                                                replace=False):
                            if skeleton_graph is not None:
                                for i_model, xo in enumerate(x_outputs_np):
                                    plot_sequence(full_data_np[i, 1:], xo[i, 1:], mask_holes_np[i, 1:], skeleton_graph, nplots=15,
                                                save_path=os.path.join(visualize_val_outputdir,
                                                                        f'traj3D_{indices_sample[i][0]}{model_name[i_model]}{suffix}'),
                                                size=_cfg.evaluate.size, azim=_cfg.evaluate.azim,
                                                normalized_coordinates=(not _cfg.evaluate.original_coordinates))

                            title = '(swap) ' if swap_bool else ''
                            title += f'RMSE & MPJPE'
                            title += ' -  '.join(
                                [f'{i_model}: {window_rmse_models[i_model][i]:.3f} & {np.mean(euclidean_distance[i_model][i]):.3f}' for i_model in range(n_models)])
                            if np.min(_cfg.feed_data.transforms.add_missing.pad) > 0:
                                title += f'; linear: {window_rmse_linear[i]:.3f} & {np.mean(euclidean_distance_linear_interp[i]):.3f}'
                            def make_xyz_plot():
                                fig, axes = plt.subplots(len(ds_keypoints), dataset_constants.DIVIDER,
                                                        figsize=(max(dataset_constants.SEQ_LENGTH // 10,
                                                                    dataset_constants.DIVIDER * 7),
                                                                dataset_constants.NUM_FEATURES),
                                                        sharex='all', sharey='col')
                                axes = axes.flatten()
                                t_vect = np.arange(1, dataset_constants.SEQ_LENGTH) / dataset_constants.FREQ

                                for j in range(len(ds_keypoints)):
                                    if _cfg.evaluate.only_holes:
                                        t_mask = (mask_holes_np[i, 1:, j] == 1)
                                        t_mask_holes = (mask_holes_np[i, 1:, j] == 1)
                                    else:
                                        t_mask = np.ones_like(mask_holes_np[i, 1:, j]).astype(bool)
                                        t_mask_holes = (mask_holes_np[i, 1:, j] == 1)
                                    for i_dim in range(dataset_constants.DIVIDER):
                                        axes[dataset_constants.DIVIDER * j + i_dim].plot(t_vect, data_swapped_np[i, 1:, j, i_dim], 'o-', color='grey', ms=1, label='swap')
                                        axes[dataset_constants.DIVIDER * j + i_dim].plot(t_vect, full_data_np[i, 1:, j, i_dim], 'o-')
                                        if np.sum(t_mask) > 0:
                                            for i_model, xo in enumerate(x_outputs_np):
                                                plot_ = axes[dataset_constants.DIVIDER * j + i_dim].plot(t_vect[t_mask], xo[i, 1:, j, i_dim][t_mask], 'o',
                                                                label=model_name[i_model], )
                                                if sigmas_np[i_model] is not None:
                                                    # 3 * std otherwise 1/ we do not see anything,
                                                    # 2/ because the underlying distribution is supposed to be Gaussian
                                                    axes[dataset_constants.DIVIDER * j + i_dim]\
                                                        .fill_between(t_vect[t_mask], xo[i, 1:, j, i_dim][t_mask]
                                                                            - 3 * sigmas_np[i_model][i, 1:, j, i_dim][t_mask],
                                                                            xo[i, 1:, j, i_dim][t_mask]
                                                                            + 3 * sigmas_np[i_model][i, 1:, j, i_dim][t_mask],
                                                                            color=plot_[0].get_color(), alpha=0.2)
                                                assert not np.any(np.isnan(xo))

                                        out = find_holes(np.array(t_mask_holes).reshape(dataset_constants.SEQ_LENGTH - 1, 1).astype(int), ['0'], indep=True)
                                        if np.min(_cfg.feed_data.transforms.add_missing.pad) > 0:
                                            for o in out:
                                                axes[dataset_constants.DIVIDER * j + i_dim].plot(t_vect[o[0]:o[0]+o[1]],
                                                                                        linear_interp_data[i, 1:, j, i_dim][o[0]:o[0]+o[1]], 'r-',
                                                        label='linear interp 1D')

                                        if not _cfg.evaluate.original_coordinates:
                                            axes[dataset_constants.DIVIDER * j + i_dim].set_ylim(-1.2, 1.2)

                                    if np.any(t_mask_holes):
                                        axes[dataset_constants.DIVIDER * j].legend()
                                        axes[dataset_constants.DIVIDER * j + 1].set_title(title)

                                    axes[dataset_constants.DIVIDER * j].set_ylabel(ds_keypoints[j])
                                axes[0].set_title('X')
                                axes[1].set_title('Y')
                                if dataset_constants.DIVIDER >= 3:
                                    axes[2].set_title('Z')

                                return

                            plot_save(make_xyz_plot,
                                    title=f'RMSE_reconstruction_xyz_{indices_sample[i][0]}{suffix}',
                                    only_png=False,
                                    outputdir=visualize_val_outputdir)



                            n_plots += 1

                        logging.info(f'Done with sample plot {n_plots}')

                    for _ in range(3):
                        torch.cuda.empty_cache()
                        gc.collect()

        logging.info(f'Finished with iterating the dataset')
        if arena:
            logging.info(f'clip_to_arena: {n_clipped} of {n_imputed} imputed coordinates were outside the arena '
                         f'({100 * n_clipped / max(n_imputed, 1):.3f}%)')
        total_rmse = pd.DataFrame.from_dict(total_rmse)
        if _cfg.evaluate.save_recording_id:
            total_rmse['recording'] = total_rmse['id_sample'].map(recording_of_sample)
        total_rmse = total_rmse.reset_index().convert_dtypes()
        logging.info(f'n lines in result df: {total_rmse.shape[0]}')
        logging.info(f"RMSE per sample averaged: \n"
                     f"{total_rmse[(total_rmse['keypoint'] == 'all')].groupby(['method_param'])[[pck_name, 'RMSE', 'MPJPE']].agg('mean')}")
        tmp = total_rmse[(total_rmse['keypoint'] == 'all')].groupby(['method', 'method_param'])[[pck_name, 'RMSE', 'MPJPE']].agg('mean').reset_index()
        tmp['repeat'] = i_repeat
        tmp['dataset'] = _cfg.dataset.name
        mean_RMSE.append(tmp)

        plt.close('all')

        def get_short_label(name):
            """Extract short model name from method_param"""
            for baseline_name in ('linear_interp', 'cubic_spline', 'pchip_spline'):
                if baseline_name in name:
                    return baseline_name
            for model_type in ['chronos_disk', 'transformer', 'gru']:
                idx = name.rfind(model_type)
                if idx != -1:
                    remainder = name[idx:]
                    dataset_match = re.search(r'_([A-Z][A-Z0-9]*)_', remainder)
                    if dataset_match:
                        return remainder[:dataset_match.start()]
                    else:
                        return remainder
            return name

        def barplot_RMSE_keypoint():
            # Aggregate per-sample metrics - same as stored metrics in model_ranking.tsv
            mask = (total_rmse['keypoint'] == 'all')
            agg_data = total_rmse.loc[mask, :].groupby('method_param')[[metric]].mean().reset_index()
            # Vertical bars, model identity in the legend -- like every other plot in this file,
            # not spelled out as long axis category labels (that squeezes the actual bars into a
            # sliver; rotating them doesn't fix it, it only relocates the same problem). There's no
            # second axis to put method_param on here (unlike keypoint/length_hole), so every row
            # gets the same dummy x position and hue alone produces the grouped bars + legend.
            agg_data['_x'] = ''
            sns.barplot(data=agg_data, x='_x', y=metric, hue='method_param', palette=shared_model_colors)
            plt.xlabel(''); plt.xticks([])
            plt.title(f'{metric} - Overall Comparison, repeat {i_repeat}')
            method_param_legend(list(shared_model_colors))

        if _cfg.evaluate.plots.get('barplot_overall', True):
            for metric in [pck_name, 'RMSE', 'MPJPE']:
                plot_save(barplot_RMSE_keypoint,
                          title=f'barplot_comparison_{metric}{suffix}', only_png=False,
                          outputdir=plots_dir)
                plt.close('all')

        # No per-repeat length-hole plot here anymore: comparison_length_hole_vs_<metric>_<n>_repeats
        # (post-loop, below) is strictly more informative than any single repeat's version was --
        # mean across every repeat instead of one, with an honest repeat-to-repeat std band instead
        # of a bootstrap CI over one repeat's individual holes -- so the n_repeat per-repeat copies
        # (doubled again by the kp_vs/all_vs pair, which were identical functions) added no
        # information the aggregated one doesn't already have, just n_repeat*2*3 extra files.

        # Per-keypoint sibling of barplot_RMSE_keypoint above: mean metric per keypoint, this
        # repeat's own total_rmse, one grouped-bar chart per repeat. Plain sns.barplot(hue=
        # 'method_param') -- no (n=, mean=) legend annotation like the aggregated version has,
        # since that number isn't final until every repeat has run.
        def barplot_keypoint_per_repeat():
            mask = (total_rmse['keypoint'] != 'all')
            sns.barplot(data=total_rmse.loc[mask, :], x='keypoint', y=metric,
                        hue='method_param', palette=shared_model_colors)
            plt.xticks(rotation=45, ha='right')
            plt.title(f'Mean {metric} per Keypoint, repeat {i_repeat}', loc='left')
            method_param_legend(list(shared_model_colors))

        if _cfg.evaluate.plots.get('keypoint_metrics', True):
            for metric in [pck_name, 'RMSE', 'MPJPE']:
                plot_save(barplot_keypoint_per_repeat,
                          title=f'comparison_keypoint_vs_{metric}{suffix}', only_png=False,
                          outputdir=plots_dir)
            plt.close('all')

        total_rmse.to_csv(os.path.join(outputdir, f'total_metrics{suffix}.tsv'), sep='\t', index=False)
    
        thresholding_df = pd.DataFrame(columns=['th', 'RMSE', 'RMSE_std', 'MPJPE', 'MPJPE_std', pck_name, f'{pck_name}_std', 'count', 'method'])
        for i_model in range(n_models):
            # Uncertainty vs error (correlation, calibration, thresholding curve): models with a sigma, i.e.
            # mu_sigma models and quantile models (Gaussian sigma from their spread, see predictive_interval).
            if gives_sigma(model_configs[i_model]):
                # pivot_df only for one method
                mask = (total_rmse['keypoint'] == 'all') * (total_rmse['method_param'] == model_name[i_model])
                pcoeff, ppval = pearsonr(total_rmse.loc[mask, 'RMSE'].values, total_rmse.loc[mask, 'mean_uncertainty'])
                c = calib[i_model]
                coverage_2sigma, nll = c['in_2sigma'] / c['n_values'], np.concatenate(c['nll'])
                # quantile_loss: Chronos' WQL without its division by sum |y| (coordinates have an arbitrary origin):
                # 2 x mean pinball loss over QLOSS_LEVELS, per coordinate, in the data's units (~ the CRPS)
                quantile_loss = 2 * c['qloss'] / (c['n_values'] * len(QLOSS_LEVELS))
                row = {'repeat': i_repeat, 'method_param': model_name[i_model],
                       'pearson_r': pcoeff, 'p_value': ppval, 'coverage_2sigma': coverage_2sigma,
                       'nll_mean': np.mean(nll), 'nll_median': np.median(nll), 'quantile_loss': quantile_loss}
                for cov in COVERAGE_LEVELS:   # NaN where the model has no quantiles for that interval
                    has = c['has_level'][cov]
                    row[f'coverage_{round(100 * cov)}'] = c['inside'][cov] / c['n_values'] if has else np.nan
                    row[f'width_{round(100 * cov)}'] = c['width'][cov] / c['n_values'] if has else np.nan
                logging.info(f'Model {model_name[i_model]}: PEARSONR COEFF w RMSE {pcoeff}, PVAL {ppval}, '
                             f'2-sigma coverage {coverage_2sigma:.4f}, Gaussian NLL mean {np.mean(nll):.4f} '
                             f'median {np.median(nll):.4f}, quantile loss {quantile_loss:.4f}, coverage '
                             + ', '.join(f'{round(100 * cov)}%: {row[f"coverage_{round(100 * cov)}"]:.4f}'
                                         for cov in COVERAGE_LEVELS))
                all_correlation.append(row)

                def corr_plot():
                    total_rmse['mean_uncertainty'] = total_rmse['mean_uncertainty'].astype(float)
                    total_rmse['RMSE'] = total_rmse['RMSE'].astype(float)
                    sns.histplot(data=total_rmse.loc[mask, :], x=metric, y='mean_uncertainty')
                    sns.kdeplot(data=total_rmse.loc[mask, :], x=metric, y='mean_uncertainty')
                    top = total_rmse.loc[mask, [metric, 'mean_uncertainty']].max().max()   # this model's windows only
                    plt.plot([0, top], [0, top], 'r--')
                    plt.title(f'Pearson coeff: {pcoeff:.3f}')

                metric = 'RMSE'
                if _cfg.evaluate.plots.get('uncertainty_correlation', True):
                    plot_save(corr_plot,
                              title=f'corrplot-model-{metric}-{model_name[i_model]}{suffix}', only_png=False,
                              outputdir=plots_dir)
                    plt.close('all')

                th_vals = np.unique(total_rmse.loc[mask, 'mean_uncertainty'])[10:]
                th_vals = th_vals[::len(th_vals) // 10]
                for th in th_vals:
                    filtered_id_samples = total_rmse.loc[(total_rmse[metric] <= th) *
                        (total_rmse['keypoint'] == 'all') * (total_rmse['method_param'] == model_name[i_model]),
                        'id_sample'].values
                    if len(filtered_id_samples) == 0:
                        continue
                    vals_RMSE = total_rmse[(total_rmse['keypoint'] == 'all') *
                                      (total_rmse['method_param'] == model_name[i_model]) *
                                      (total_rmse['id_sample'].isin(filtered_id_samples))]['RMSE'].agg(['mean', 'std', 'count'])
                    vals_MPJPE = total_rmse[(total_rmse['keypoint'] == 'all') *
                                           (total_rmse['method_param'] == model_name[i_model]) *
                                           (total_rmse['id_sample'].isin(filtered_id_samples))]['MPJPE'].agg(
                        ['mean', 'std', 'count'])
                    vals_pck = total_rmse[(total_rmse['keypoint'] == 'all') *
                                           (total_rmse['method_param'] == model_name[i_model]) *
                                           (total_rmse['id_sample'].isin(filtered_id_samples))][pck_name].agg(
                        ['mean', 'std', 'count'])
                    ## add values in thresholding_df which holds the results for all uncertainty methods
                    thresholding_df.loc[thresholding_df.shape[0], :] = [th, vals_RMSE['mean'], vals_RMSE['std'],
                                                                        vals_MPJPE['mean'], vals_MPJPE['std'],
                                                                        vals_pck['mean'], vals_pck['std'],
                                                                        vals_RMSE['count'], model_name[i_model]]

        # thresholding_df is kept (tagged with this repeat) whether or not
        # evaluate.plots.uncertainty_thresholding draws it, so disabling the plot keeps the numbers.
        if len(thresholding_df):
            all_thresholding.append(thresholding_df.assign(repeat=i_repeat))

        if np.any([unc is not None for unc in uncertainty_estimates]) and _cfg.evaluate.plots.get('uncertainty_thresholding', True):
            def plot_thresholding():
                fig, ax1 = plt.subplots(1, 1)
                for i_model in range(n_models):
                    if not gives_sigma(model_configs[i_model]):
                        continue
                    m = model_name[i_model]
                    count = thresholding_df.loc[thresholding_df['method'] == m, 'count'].astype(int)
                    rmse = thresholding_df.loc[thresholding_df['method'] == m, metric].astype(float)
                    rmse_std = thresholding_df.loc[thresholding_df['method'] == m, f'{metric}_std'].astype(float)
                    pl = ax1.plot(count, rmse, '+-', label=m)
                    ax1.fill_between(x=count, y1=rmse - rmse_std, y2=rmse + rmse_std, label=m, color=pl[0].get_color(), alpha=0.5)
                ax1.legend()
                ax1.set_ylabel(f'Mean {metric}')
                ax1.set_xlabel('Remaining samples')

            for metric in [pck_name, 'RMSE', 'MPJPE']:
                plot_save(plot_thresholding,
                          title=f'thresholding_curve_{metric}{suffix}', only_png=False,
                          outputdir=plots_dir)
                plt.close('all')

    # save main metrics across repeats
    mean_metrics_df = pd.concat(mean_RMSE)
    #mean_metrics_df.to_csv(os.path.join(outputdir, f'mean_metrics_{_cfg.evaluate.n_repeat}_repeats.tsv'), sep='\t', index=False)
    # save mean metrics across repeats for each model separately
    all_mean_metrics_df = mean_metrics_df.groupby(['method', 'method_param'])[[pck_name, 'RMSE', 'MPJPE']].mean().reset_index()
    all_mean_metrics_df.to_csv(os.path.join(outputdir, f'mean_metrics_{_cfg.evaluate.n_repeat}_repeats.tsv'), sep='\t', index=False)
    # Aggregated-across-repeats counterpart to barplot_RMSE_keypoint above -- same family, same
    # plain sns.barplot(hue=x, palette=shared_model_colors, legend=False) design, one more "repeat"
    # value (named '_<n>_repeats', matching every other aggregated plot/table's own suffix), fed
    # all_mean_metrics_df (the same whole-test-set number already saved to mean_metrics_<n>_repeats.tsv)
    # instead of this-repeat's own total_rmse.
    def barplot_RMSE_mean():
        # Same dummy-x + hue + legend approach as barplot_RMSE_keypoint, above.
        agg_data = all_mean_metrics_df.copy()
        agg_data['_x'] = ''
        sns.barplot(data=agg_data, x='_x', y=metric, hue='method_param', palette=shared_model_colors)
        plt.xlabel(''); plt.xticks([])
        plt.title(f'{metric} - Overall Comparison, {_cfg.evaluate.n_repeat} repeats', fontsize=9)
        method_param_legend(list(shared_model_colors))

    if _cfg.evaluate.plots.get('barplot_overall', True):
        for metric in [pck_name, 'RMSE', 'MPJPE']:
            plot_save(barplot_RMSE_mean, title=f'barplot_comparison_{metric}_{_cfg.evaluate.n_repeat}_repeats',
                      only_png=False, outputdir=plots_dir)
            plt.close('all')

    # Uncertainty-calibration metrics (models with a sigma: mu_sigma or quantiles), saved regardless of the
    # uncertainty_correlation/uncertainty_thresholding plot flags -- see where they're
    # accumulated, above.
    if all_correlation:
        pd.DataFrame(all_correlation).to_csv(
            os.path.join(outputdir, f'correlation_metrics_{_cfg.evaluate.n_repeat}_repeats.tsv'), sep='\t', index=False)
    if all_thresholding:
        pd.concat(all_thresholding).to_csv(
            os.path.join(outputdir, f'thresholding_metrics_{_cfg.evaluate.n_repeat}_repeats.tsv'), sep='\t', index=False)

    # Metrics binned by hole length, pooled across all repeats: one mean value's summary
    # (all_mean_metrics_df, above) hides whether a model specifically struggles on long holes vs
    # short ones -- imputation difficulty scales with gap length, and total_rmse already tracks
    # length_hole per row, and this saves it as a table. Re-reads the
    # per-repeat files rather than the (overwritten every repeat) in-loop total_rmse, same as
    # create_model_ranking's per-keypoint columns do. keypoint != 'all' excludes the whole-window
    # rows (id_hole == -1, where length_hole means something else: the window's total missing
    # count, not one hole's length) -- the same filter the length_hole plots above already use.
    total_metrics_files = sorted(Path(outputdir).glob('total_metrics_repeat-*.tsv'))
    if total_metrics_files:
        df_by_hole = pd.concat([pd.read_csv(f, sep='\t') for f in total_metrics_files])
        df_by_hole = df_by_hole[df_by_hole['keypoint'] != 'all']

        # length_hole_metrics_df is built two-stage (per repeat, then across repeats) rather than
        # pooling every repeat's raw hole-rows in one groupby: pooling gives a std of individual
        # HOLE outcomes, which shrinks or grows with how many holes of that length a repeat
        # happened to draw and says nothing about whether the aggregated line itself is stable.
        # Computing one mean per repeat first, then mean/std ACROSS those n_repeat numbers, is the
        # same paired-repeat idea create_model_ranking's *_diff_vs_best_std already uses, applied
        # per length_hole bin -- it answers "does this bin's line move if you rerun with different
        # holes", which is what its shaded band (in lineplot_length_mean) is for.
        per_repeat_by_hole = [df.groupby(['method', 'method_param', 'length_hole'])[[pck_name, 'RMSE', 'MPJPE']].mean().reset_index()
                               for df in (pd.read_csv(f, sep='\t').pipe(lambda d: d[d['keypoint'] != 'all']) for f in total_metrics_files)]
        per_repeat_by_hole_df = pd.concat(per_repeat_by_hole)  # one row per (method_param, length_hole, repeat);
                                                                # feeds the comparison_length_hole_*_<n>_repeats plot below
        length_hole_metrics_df = (per_repeat_by_hole_df.groupby(['method', 'method_param', 'length_hole'])
                                   [[pck_name, 'RMSE', 'MPJPE']].agg(['mean', 'std', 'count']))
        length_hole_metrics_df.columns = ['_'.join(c) for c in length_hole_metrics_df.columns]
        length_hole_metrics_df = length_hole_metrics_df.rename(
            columns={f'{m}_count': f'{m}_n_repeats' for m in (pck_name, 'RMSE', 'MPJPE')})
        length_hole_metrics_df = length_hole_metrics_df.reset_index()
        # Pooled count of individual holes too (sample size behind each per-repeat mean, distinct
        # from n_repeats = how many repeats had at least one hole of that length at all).
        n_holes_pooled = df_by_hole.groupby(['method_param', 'length_hole']).size().rename('n_holes_pooled').reset_index()
        length_hole_metrics_df = length_hole_metrics_df.merge(n_holes_pooled, on=['method_param', 'length_hole'], how='left')
        length_hole_metrics_df.to_csv(os.path.join(outputdir, f'length_hole_metrics_{_cfg.evaluate.n_repeat}_repeats.tsv'),
                                       sep='\t', index=False)

        # Per-keypoint metrics, pooled across all repeats -- long-format companion to the wide
        # <keypoint>_<metric> columns create_model_ranking pivots into model_ranking.tsv, kept
        # around on its own so it can be plotted without un-pivoting that table.
        keypoint_metrics_df = (df_by_hole.groupby(['method', 'method_param', 'keypoint'])
                                [[pck_name, 'RMSE', 'MPJPE']].agg(['mean', 'count']))
        keypoint_metrics_df.columns = ['_'.join(c) for c in keypoint_metrics_df.columns]
        keypoint_metrics_df = keypoint_metrics_df.reset_index()
        keypoint_metrics_df.to_csv(os.path.join(outputdir, f'keypoint_metrics_{_cfg.evaluate.n_repeat}_repeats.tsv'),
                                    sep='\t', index=False)

        # Aggregated-across-repeats counterpart to barplot_keypoint_per_repeat above -- same family,
        # same plain sns.barplot(hue='method_param', palette=shared_model_colors) design, one more
        # "repeat" value (named '_<n>_repeats', matching keypoint_metrics_<n>_repeats.tsv's own
        # suffix, instead of '_repeat-{i}'), fed keypoint_metrics_df's already-averaged {metric}_mean
        # column instead of this-repeat's raw total_rmse. No (n=, mean=) legend annotation: n_repeat
        # is already in the title, and the numbers are in keypoint_metrics_<n>_repeats.tsv.
        for metric in [pck_name, 'RMSE', 'MPJPE'] if _cfg.evaluate.plots.get('keypoint_metrics', True) else []:
            def barplot_keypoint_agg(metric=metric):
                sns.barplot(data=keypoint_metrics_df, x='keypoint', y=f'{metric}_mean',
                            hue='method_param', palette=shared_model_colors)
                plt.xticks(rotation=45, ha='right')
                plt.title(f'Mean {metric} per Keypoint, {_cfg.evaluate.n_repeat} repeats', loc='left')
                method_param_legend(list(shared_model_colors))

            plot_save(barplot_keypoint_agg, title=f'comparison_keypoint_vs_{metric}_{_cfg.evaluate.n_repeat}_repeats',
                      only_png=False, outputdir=plots_dir)
            plt.close('all')

        # The one length-hole plot: literally the same sns.lineplot(hue='method_param',
        # palette=shared_model_colors) call the old per-repeat lineplot_length/lineplot_all_length
        # used, just fed per_repeat_by_hole_df (one row per method_param/length_hole/repeat, not one
        # row per individual hole) with errorbar='sd', so seaborn's own line+band computation
        # naturally produces mean-of-repeat-means and std-across-repeat-means instead of a bootstrap
        # CI over one repeat's pooled individual holes -- the title note says which one it is.
        def lineplot_length_mean():
            sns.lineplot(data=per_repeat_by_hole_df, x='length_hole', y=metric,
                         hue='method_param', palette=shared_model_colors, errorbar='sd')
            plt.title(f'Mean {metric} vs Hole Length, {_cfg.evaluate.n_repeat} repeats'
                      f' -- shaded: std across repeat means (not a bootstrap CI)', loc='left')
            method_param_legend(list(shared_model_colors))

        if _cfg.evaluate.plots.get('length_hole_metrics', True):
            for metric in [pck_name, 'RMSE', 'MPJPE']:
                plot_save(lineplot_length_mean,
                          title=f'comparison_length_hole_kp_vs_{metric}_{_cfg.evaluate.n_repeat}_repeats',
                          only_png=False, outputdir=plots_dir)
                plot_save(lineplot_length_mean,
                          title=f'comparison_length_hole_all_vs_{metric}_{_cfg.evaluate.n_repeat}_repeats',
                          only_png=False, outputdir=plots_dir)
            plt.close('all')

    # Create model ranking: rank by RMSE, show all 3 metrics, include per-keypoint RMSE and MPJPE
    if len(_cfg.evaluate.checkpoints) > 1: # Only create ranking if we have multiple models to compare
        ranking_df = create_model_ranking(
            mean_metrics_df, 
            checkpoint_paths=_cfg.evaluate.checkpoints,
            # could also rank according to keypoints metrics...
            metric='RMSE',  # Rank by RMSE, change to 'PCK@0.01' or 'MPJPE' if desired
            results_dir=outputdir,
            keypoint_metrics=['RMSE']  # Which per-keypoint metrics to include, can be ['RMSE'], ['RMSE', 'MPJPE'], etc.
        )
        ranking_df.to_csv(os.path.join(outputdir, f'model_ranking{_cfg.evaluate.suffix}.tsv'), sep='\t', index=False)
        # Log only non-keypoint columns
        ranking_df_display = ranking_df[[c for c in ranking_df.columns if not c.endswith(('_RMSE', '_MPJPE', '_PCK@0.01'))]]
        logging.info(f'\nModel Ranking (by {_cfg.evaluate.checkpoints if _cfg.evaluate.checkpoints else "default"}):\n{ranking_df_display.to_string(index=False)}')
    
    # Compare training metrics across models
    logging.info('Creating training comparison plots...')
    # Convert checkpoint paths to absolute paths
    checkpoint_paths_abs = [cf if os.path.isabs(cf) else os.path.join(basedir, cf) for cf in _cfg.evaluate.checkpoints]
    # Get print_every from first model config (already loaded)
    print_every = model_configs[0].training.print_every if model_configs else 1
    
    # Create comparison plots with dark background style
    with plt.style.context('dark_background'):
        compare_model_training(
            checkpoint_paths=checkpoint_paths_abs,
            model_names=model_name,
            outputdir=plots_dir,
            offset=10,
            plot_per_keypoint=True,
            keypoints=dataset_constants.KEYPOINTS,
            print_every=print_every,
            suffix='_dark'
        )
    
    # Create comparison plots with seaborn style
    style_name = 'seaborn' if 'seaborn' in plt.style.available else 'seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default'
    with plt.style.context(style_name):
        compare_model_training(
            checkpoint_paths=checkpoint_paths_abs,
            model_names=model_name,
            outputdir=plots_dir,
            offset=10,
            plot_per_keypoint=True,
            keypoints=dataset_constants.KEYPOINTS,
            print_every=print_every,
            suffix=''
        )

if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG,
                        format=f'[%(levelname)s][%(asctime)s] %(message)s',
                        datefmt='%d-%b-%y %H:%M:%S',
                        )
    logger = logging.getLogger(__name__)

    evaluate()