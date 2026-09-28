import os, sys
from glob import glob
from pathlib import Path
import logging
import json
import re

import tqdm
from scipy.stats import pearsonr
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

from DISK.utils.dataset_utils import load_datasets, chronos_collate_fn
from DISK.utils.utils import read_constant_file, plot_save, compute_interp, find_holes, read_constants_from_h5, load_proba_from_h5, \
    load_checkpoint, create_model_ranking, compare_model_training, compute_present_timepoints_pct, get_group_max_divider, \
    get_checkpoint_model_divider
from DISK.utils.transforms import init_transforms, reconstruct_before_normalization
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
    tensors = [_to_rows(torch.from_numpy(np.ascontiguousarray(a))) for a in (full_data, output, mask_holes)]
    B, K = full_data.shape[0], full_data.shape[2]
    rmse, _ = _rmse(*tensors, torch.arange(B).repeat_interleave(K))
    return rmse.numpy()
import torch.nn as nn
from torch.utils.data import DataLoader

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

# =========================================================================================
# MAIN EVALUATION
# =========================================================================================

@hydra.main(version_base=None, config_path="conf", config_name="conf_test")
def evaluate(_cfg: DictConfig) -> None:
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
        if os.path.exists(config_file):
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
    # linear_interp is always pinned to grey, matching the convention barplot_RMSE_keypoint
    # already used before this.
    _sorted_model_names = sorted(model_name)
    _shared_palette = sns.color_palette('deep', n_colors=max(len(_sorted_model_names), 8))
    shared_model_colors = {name: _shared_palette[i] for i, name in enumerate(_sorted_model_names)}
    shared_model_colors['linear_interp'] = '#808080'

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
            suffix='_w-0-nans',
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

    test_loaders = [
        DataLoader(ds, batch_size=_cfg.evaluate.batch_size, shuffle=False,
                num_workers=_cfg.evaluate.n_cpus)
        for ds in test_ds_list
    ]

    if _cfg.evaluate.original_coordinates:
        # Pull the max_dist_bw_keypoints from the first valid training dataset we loaded
        if primary_train_dataset is not None:
            pck_final_threshold = primary_train_dataset.kwargs['max_dist_bw_keypoints'] * _cfg.evaluate.threshold_pck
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
    all_thresholding = []  # per-repeat thresholding_df, tagged with 'repeat' -- saved regardless
                            # of evaluate.plots.uncertainty_thresholding, since thresholding_df
                            # itself was never persisted before, only plotted.
    all_correlation = []   # per-repeat (model, pearson r, p-value) -- likewise saved regardless
                            # of evaluate.plots.uncertainty_correlation; previously only logged.
    for i_repeat in range(_cfg.evaluate.n_repeat):
        suffix = _cfg.evaluate.suffix + f'_repeat-{i_repeat}'
        """RMSE computation"""
        total_rmse = {'id_sample': [], 'id_hole':[], 'keypoint':[], 'method':[], 'method_param':[],
                      'RMSE':[], 'MPJPE':[], pck_name:[], 'mean_uncertainty':[], 'length_hole':[],
                      'swap_kp_id': [], 'swap_length': [], 'average_dist_bw_swap_kp': []
                      }
    
        n_plots = 0
        """Visualization 3D, one timepoint each"""

        with torch.no_grad():
            logging.info(f'Starting evaluation...')
            id_sample = 0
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
                    assert not torch.any(torch.isnan(data_full))

            
                    extra_kwargs = {}
                    
                    # Retrieve group_ids if provided by a loader (not applicable for heterogeneous evaluation)
                    if 'group_ids' in data_dict:
                        extra_kwargs['group_ids'] = data_dict['group_ids'].to(device)

                    # Retrieve attention_mask if present
                    if 'attention_mask' in data_dict:
                        extra_kwargs['attention_mask'] = data_dict['attention_mask'].to(device)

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

                    ### put everything we need in numpy
                    indices_sample = data_dict['index'].detach().cpu().numpy()

                    reshaped_mask_holes = np.repeat(mask_holes_np, dataset_constants.DIVIDER, axis=-1).reshape(full_data_np.shape)
                    # gives the total number of missing values in a sample (can be from multiple keypoints):
                    n_missing = np.sum(mask_holes_np, axis=(1, 2))  ## (batch,)

                    x_outputs_np = [out.detach().cpu().numpy() for out in de_outs]
                    if _cfg.evaluate.original_coordinates:
                        x_outputs_np = [reconstruct_before_normalization(out, data_dict, transforms)
                                for out in x_outputs_np]

                    # List(number of models) of tensors of size (batch, time, keypoints, 3D) if mu_sigma GRU or transformer model
                    ## TODO: need to scale this in case of original coordinates!!
                    uncertainty_estimates_np = [unc if unc is None else unc.detach().cpu().numpy() for unc in uncertainty_estimates]
                    # This per-point summary (sum of sqrt(unc^2 * mask) over the XYZ axis) is only
                    # ever read below for a mu_sigma model (its uncertainty_estimate is a per-point
                    # sigma, shaped like de_out/reshaped_mask_holes); every other model's
                    # uncertainty[i_model] is discarded in favor of np.nan there regardless of what
                    # it contains. A quantile model's uncertainty_estimate is the full (Q, D)
                    # quantile tensor, NOT (D,)-shaped like reshaped_mask_holes expects, so
                    # computing this for it would just crash on a shape mismatch for a value nothing
                    # reads -- skip it (pass the raw tensor through unused) for any non-mu_sigma model.
                    uncertainty = [unc if (unc is None or not model_configs[i_model].training.mu_sigma)
                                  else np.sum(np.sqrt((unc ** 2) * reshaped_mask_holes), axis=3)
                                  for i_model, unc in enumerate(uncertainty_estimates_np)]  # sum on the XYZ dimension, output shape (batch, time, keypoint)

                    # de_out : model output, pytorch tensor of shape (batch, time, keypoints, n_dim)
                    euclidean_distance = [np.sqrt(np.sum(((out - full_data_np) ** 2) * reshaped_mask_holes, axis=3))
                                        for out in x_outputs_np]  # sum on the XYZ dimension, output shape (batch, time, keypoint)
                    pck = [euc <= pck_final_threshold for euc in euclidean_distance]
                    rmse = [np.sum(((out - full_data_np) ** 2) * reshaped_mask_holes, axis=3)
                                        for out in x_outputs_np]  # sum on the XYZ dimension, output shape (batch, time, keypoint)
                    # Whole-window RMSE, one per sample and model: the shared training/eval implementation.
                    window_rmse_models = [window_rmse(out, full_data_np, reshaped_mask_holes) for out in x_outputs_np]

                    if np.min(_cfg.feed_data.transforms.add_missing.pad) > 0:
                        linear_interp_data = compute_interp(data_with_holes_np, mask_holes_np, ds_keypoints,
                                                            dataset_constants.DIVIDER)
                        rmse_linear_interp = np.sum(((linear_interp_data - full_data_np) ** 2) * reshaped_mask_holes,
                                                    axis=3)  # sum on the XYZ dimension, output shape (batch, time, keypoint)
                        window_rmse_linear = window_rmse(linear_interp_data, full_data_np, reshaped_mask_holes)
                        euclidean_distance_linear_interp = np.sqrt(np.sum(((linear_interp_data - full_data_np) ** 2) * reshaped_mask_holes,
                                                    axis=3))  # sum on the XYZ dimension, output shape (batch, time, keypoint)
                        pck_linear_interpolation = euclidean_distance_linear_interp <= pck_final_threshold

                    coverage = [[]] * n_models
                    bandexcess = [[]] * n_models

                    for i_model in range(n_models):
                        if model_configs[i_model].training.mu_sigma:
                            factor = 2
                            in_ = np.sum((full_data_np <= x_outputs_np[i_model] + uncertainty_estimates_np[i_model] * factor) *
                                        (full_data_np >= x_outputs_np[i_model] - uncertainty_estimates_np[i_model] * factor) *
                                        reshaped_mask_holes,
                                        axis=(1, 2, 3))
                            out_ = np.sum(((full_data_np > x_outputs_np[i_model] + uncertainty_estimates_np[i_model] * factor) +
                                        (full_data_np < x_outputs_np[i_model] - uncertainty_estimates_np[i_model] * factor)) *
                                        reshaped_mask_holes,
                                        axis=(1, 2, 3))
                            coverage[i_model] = in_ / (in_ + out_)

                            be = np.sum(
                                np.abs(np.abs(x_outputs_np[i_model] - full_data_np) - uncertainty_estimates_np[i_model] * factor) * reshaped_mask_holes,
                                axis=(1, 2, 3))
                            bandexcess[i_model] = be[n_missing > 0] / be[n_missing > 0]

                    for i_sample_in_batch in range(data_with_holes_np.shape[0]):
                        swapped_kp_ids = np.unique(
                            np.where(data_swapped_np[i_sample_in_batch, ..., 0] != full_data_np[i_sample_in_batch, ..., 0])[
                                1])
                        swap_times = np.unique(
                            np.where(data_swapped_np[i_sample_in_batch, ..., 0] != full_data_np[i_sample_in_batch, ..., 0])[
                                0])
                        swap_length = np.max(swap_times) - np.min(swap_times) + 1
                        # euclidean distance between keypoints that are swapped during the swap
                        logging.debug(
                            f'[DEBUG] {data_swapped_np[i_sample_in_batch, swap_times][:, swapped_kp_ids].shape} should be (Tbis, 2, 3) -- ')
                        swap_dist = np.mean(np.sqrt(np.sum((data_swapped_np[i_sample_in_batch, swap_times][:,
                                                            swapped_kp_ids] - full_data_np[i_sample_in_batch, swap_times][:,
                                                                            swapped_kp_ids]) ** 2, axis=-1)))
                        logging.debug(
                            f'{np.sum((data_swapped_np[i_sample_in_batch, swap_times][:, swapped_kp_ids] - full_data_np[i_sample_in_batch, swap_times][:, swapped_kp_ids])**2, axis=-1).shape} should be (T, 2)')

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

                            if np.min(_cfg.feed_data.transforms.add_missing.pad) > 0:
                                mean_rmse_linear = np.sqrt(np.mean(rmse_linear_interp[slice_]))
                                mean_euclidean_linear = np.mean(euclidean_distance_linear_interp[slice_])
                                mean_pck_linear = np.sum(pck_linear_interpolation[slice_] * mask_holes_np[slice_])\
                                                / np.sum(mask_holes_np[slice_])
                                total_rmse['id_sample'].append(id_sample)
                                total_rmse['id_hole'].append(id_hole)
                                total_rmse['keypoint'].append(o[2])
                                total_rmse['method'].append('linear_interp')
                                total_rmse['method_param'].append('linear_interp')
                                total_rmse['RMSE'].append(mean_rmse_linear)
                                total_rmse['MPJPE'].append(mean_euclidean_linear)
                                total_rmse[pck_name].append(mean_pck_linear)
                                total_rmse['mean_uncertainty'].append(np.nan)
                                total_rmse['length_hole'].append(o[1])
                                total_rmse['swap_kp_id'].append(tuple(swapped_kp_ids))
                                total_rmse['swap_length'].append(swap_length)
                                total_rmse['average_dist_bw_swap_kp'].append(swap_dist)
                            id_hole += 1

                        ## the sample as a whole, not hole by hole
                        if np.min(_cfg.feed_data.transforms.add_missing.pad) > 0:
                            total_rmse['id_sample'].append(id_sample)
                            total_rmse['id_hole'].append(-1)
                            total_rmse['keypoint'].append('all')
                            total_rmse['method'].append('linear_interp')
                            total_rmse['method_param'].append('linear_interp')
                            total_rmse['RMSE'].append(window_rmse_linear[i_sample_in_batch])
                            total_rmse['MPJPE'].append(np.sum(euclidean_distance_linear_interp[i_sample_in_batch]) / n_missing[i_sample_in_batch])
                            total_rmse[pck_name].append(
                                np.sum(pck_linear_interpolation[i_sample_in_batch] * mask_holes_np[i_sample_in_batch]) /
                                n_missing[i_sample_in_batch])
                            total_rmse['mean_uncertainty'].append(np.nan)
                            total_rmse['length_hole'].append(n_missing[i_sample_in_batch])
                            total_rmse['swap_kp_id'].append(tuple(swapped_kp_ids))
                            total_rmse['swap_length'].append(swap_length)
                            total_rmse['average_dist_bw_swap_kp'].append(swap_dist)
                        for i_model in range(n_models):
                            if model_configs[i_model].training.mu_sigma:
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
                                                if model_configs[i_model].training.mu_sigma:
                                                    # 3 * std otherwise 1/ we do not see anything,
                                                    # 2/ because the underlying distribution is supposed to be Gaussian
                                                    axes[dataset_constants.DIVIDER * j + i_dim]\
                                                        .fill_between(t_vect[t_mask], xo[i, 1:, j, i_dim][t_mask]
                                                                            - 3 * uncertainty_estimates_np[i_model][i, 1:, j, i_dim][t_mask],
                                                                            xo[i, 1:, j, i_dim][t_mask]
                                                                            + 3 * uncertainty_estimates_np[i_model][i, 1:, j, i_dim][t_mask],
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
        total_rmse = pd.DataFrame.from_dict(total_rmse)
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
            if 'linear_interp' in name:
                return 'linear_interp'
            for model_type in ['hierarchical_disk', 'chronos_disk', 'transformer', 'pk_encoder', 'gru']:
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

            # Raw method_param as the label -- same style comparison_length_hole_*/lineplot_length
            # already use (hue='method_param', no shortening), rather than this plot's own
            # previous get_short_label-based text.
            agg_data['sort_order'] = agg_data['method_param'].apply(lambda m: ('0', '') if m == 'linear_interp' else ('1', m))
            agg_data = agg_data.sort_values('sort_order').drop('sort_order', axis=1)

            # Color from the same shared_model_colors every other plot in this test run uses.
            unique_labels = agg_data['method_param'].unique()
            label_to_color = {label: shared_model_colors[label] for label in unique_labels}
            final_colors = [label_to_color[label] for label in unique_labels]

            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(data=agg_data, x='method_param', y=metric, ax=ax, palette=final_colors)
            ax.set_title(f'{metric} - Overall Comparison across All Keypoints', fontsize=14)
            ax.set_ylabel(metric, fontsize=12)
            ax.set_xlabel(_cfg.dataset.name, fontsize=12)
            ax.set_xticklabels([])  # Hide x-axis labels

            # Add legend with color mapping
            from matplotlib.patches import Patch
            legend_elements = [Patch(facecolor=label_to_color[label], label=label)
                             for label in unique_labels]
            ax.legend(handles=legend_elements, loc='best', fontsize=9, title='method_param', title_fontsize=10,
                     frameon=True, framealpha=0.6)

            plt.tight_layout()

        if _cfg.evaluate.plots.get('barplot_overall', True):
            for metric in [pck_name, 'RMSE', 'MPJPE']:
                plot_save(barplot_RMSE_keypoint,
                          title=f'barplot_comparison_{metric}{suffix}', only_png=False,
                          outputdir=plots_dir)
                plt.close('all')

        def lineplot_length():
            mask = (total_rmse['keypoint'] != 'all')
            total_rmse['length_hole'] = total_rmse.loc[:, 'length_hole'].astype('float')
            sns.lineplot(data=total_rmse.loc[mask, :], x='length_hole', y=metric,
                         hue='method_param', palette=shared_model_colors)
            plt.tight_layout()

        def lineplot_all_length():
            mask = (total_rmse['keypoint'] != 'all')
            total_rmse.loc[:, 'length_hole'] = total_rmse.loc[:, 'length_hole'].astype('float')
            sns.lineplot(data=total_rmse.loc[mask, :], x='length_hole', y=metric,
                         hue='method_param', palette=shared_model_colors)
            plt.tight_layout()

        if _cfg.evaluate.plots.get('length_hole_per_repeat', True):
            for metric in [pck_name, 'RMSE', 'MPJPE']:
                plot_save(lineplot_length,
                      title=f'comparison_length_hole_kp_vs_{metric}{suffix}', only_png=False,
                      outputdir=plots_dir)
            plt.close('all')

            for metric in [pck_name, 'RMSE', 'MPJPE']:
                plot_save(lineplot_all_length,
                          title=f'comparison_length_hole_all_vs_{metric}{suffix}', only_png=False,
                          outputdir=plots_dir)
            plt.close('all')

        total_rmse.to_csv(os.path.join(outputdir, f'total_metrics{suffix}.tsv'), sep='\t', index=False)
    
        thresholding_df = pd.DataFrame(columns=['th', 'RMSE', 'RMSE_std', 'MPJPE', 'MPJPE_std', pck_name, f'{pck_name}_std', 'count', 'method'])
        for i_model in range(n_models):
            # This whole uncertainty-vs-error calibration block (correlation plot, thresholding
            # curve) only makes sense for mu_sigma's scalar per-point uncertainty -- a quantile
            # model's uncertainty_estimate is also not None (it's the full (Q, D) quantile
            # tensor), but its 'mean_uncertainty' column is all-NaN by design (see the mu_sigma
            # check where that column is filled, above): np.unique() on an all-NaN column
            # collapses to length 1, [10:] on that is empty, and a step of len(empty)//10 == 0
            # crashes the th_vals slice below. Gate on mu_sigma directly (matching the same
            # check the plotting code further down already uses) instead of "has some
            # uncertainty_estimate at all".
            if model_configs[i_model].training.mu_sigma:
                # pivot_df only for one method
                mask = (total_rmse['keypoint'] == 'all') * (total_rmse['method_param'] == model_name[i_model])
                pcoeff, ppval = pearsonr(total_rmse.loc[mask, 'RMSE'].values, total_rmse.loc[mask, 'mean_uncertainty'])
                logging.info(f'Model {model_name[i_model]}: PEARSONR COEFF w RMSE {pcoeff}, PVAL {ppval}')
                all_correlation.append({'repeat': i_repeat, 'method_param': model_name[i_model],
                                         'pearson_r': pcoeff, 'p_value': ppval})

                def corr_plot():
                    total_rmse['mean_uncertainty'] = total_rmse['mean_uncertainty'].astype(float)
                    total_rmse['RMSE'] = total_rmse['RMSE'].astype(float)
                    sns.histplot(data=total_rmse.loc[mask, :], x=metric, y='mean_uncertainty')
                    sns.kdeplot(data=total_rmse.loc[mask, :], x=metric, y='mean_uncertainty')
                    plt.plot([0, total_rmse[metric].max()], [0, total_rmse[metric].max()], 'r--')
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

        # thresholding_df was previously only ever plotted, never saved -- keep it (tagged with
        # this repeat) regardless of evaluate.plots.uncertainty_thresholding, so disabling that
        # plot doesn't also discard the numbers behind it.
        if len(thresholding_df):
            all_thresholding.append(thresholding_df.assign(repeat=i_repeat))

        if np.any([unc is not None for unc in uncertainty_estimates]) and _cfg.evaluate.plots.get('uncertainty_thresholding', True):
            def plot_thresholding():
                fig, ax1 = plt.subplots(1, 1)
                for i_model in range(n_models):
                    if not model_configs[i_model].training.mu_sigma:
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

    """ PARAMETER STACKING PLOT (outside repeat loop - fixed parameters) """
    def barplot_parameter_stacking():
        """Plot model parameters: stacked bars for hierarchical_disk (W0+W1), single bars for others side-by-side"""
        param_data = []
        
        # Collect parameters from each checkpoint
        for i_model, checkpoint_dir in enumerate([os.path.dirname(p) for p in paths_to_models]):
            params_file = os.path.join(checkpoint_dir, 'model_params.json')
            
            if not os.path.exists(params_file):
                logging.warning(f'No model_params.json found for {checkpoint_dir}')
                continue
            
            with open(params_file, 'r') as f:
                params = json.load(f)
            
            model_type = model_configs[i_model].network.type
            short_label = get_short_label(model_name[i_model])
            is_hierarchical = model_type == 'hierarchical_disk'
            
            if is_hierarchical:
                # For hierarchical_disk, we have W0 and W1 parameters
                w0_params = params.get('Params_W0', 0)
                w1_params = params.get('Params_W1', 0)
                param_data.append({'model': short_label, 'W0': w0_params, 'W1': w1_params, 'Total': w0_params + w1_params, 'is_hierarchical': True})
            else:
                # For other models, just total parameters
                total_params = params.get('Params_Total', 0)
                param_data.append({'model': short_label, 'W0': 0, 'W1': total_params, 'Total': total_params, 'is_hierarchical': False})
        
        if not param_data:
            logging.warning('No parameter data collected')
            return
        
        param_df = pd.DataFrame(param_data)
        
        # Sort using same sort_key as RMSE plots
        def sort_key(label):
            if label == 'linear_interp':
                return ('0', '')
            elif label == 'transformer':
                return ('1', '')
            else:
                return ('2', label)
        
        sorted_labels = sorted(param_df['model'].unique(), key=sort_key)
        param_df['model'] = pd.Categorical(param_df['model'], categories=sorted_labels, ordered=True)
        param_df = param_df.sort_values('model')
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Define 3 fixed colors: W0, W1, and other parameters
        color_w0 = '#1f77b4'      # Blue for W0
        color_w1 = '#ff7f0e'      # Orange for W1
        color_other = '#2ca02c'   # Green for non-hierarchical models
        
        x_pos = np.arange(len(param_df))
        w0_values = param_df['W0'].values
        w1_values = param_df['W1'].values
        hierarchical_mask = param_df['is_hierarchical'].values
        
        # Plot stacked bars for hierarchical models, single bars for others
        for i in range(len(param_df)):
            if hierarchical_mask[i]:
                # Stacked: W0 at bottom (blue), W1 on top (orange)
                ax.bar(i, w0_values[i], color=color_w0, alpha=0.8)
                ax.bar(i, w1_values[i], bottom=w0_values[i], color=color_w1, alpha=0.8)
            else:
                # Single bar (no stacking) - green for non-hierarchical
                ax.bar(i, w1_values[i], color=color_other, alpha=0.8)
        
        ax.set_xticks(x_pos)
        ax.set_xticklabels(param_df['model'], rotation=45, ha='right')
        ax.set_ylabel('Number of Parameters', fontsize=12)
        ax.set_title('Model Parameter Comparison', fontsize=14)
        
        # Create legend with color meanings
        handles = [plt.Rectangle((0,0),1,1, color=color_w0, alpha=0.8), 
                   plt.Rectangle((0,0),1,1, color=color_w1, alpha=0.8),
                   plt.Rectangle((0,0),1,1, color=color_other, alpha=0.8)]
        labels = ['W0 (per-keypoint encoder)', 'W1 (skeleton transformer)', 'Non-hierarchical']
        ax.legend(handles, labels, loc='upper right', fontsize=11)
        
        plt.tight_layout()
    
    if _cfg.evaluate.plots.get('parameter_stacking', True):
        plot_save(barplot_parameter_stacking,
                  title='parameter_stacking', only_png=False,
                  outputdir=plots_dir)
        plt.close('all')
    # save main metrics across repeats
    mean_metrics_df = pd.concat(mean_RMSE)
    #mean_metrics_df.to_csv(os.path.join(outputdir, f'mean_metrics_{_cfg.evaluate.n_repeat}_repeats.tsv'), sep='\t', index=False)
    # save mean metrics across repeats for each model separately
    all_mean_metrics_df = mean_metrics_df.groupby(['method', 'method_param'])[[pck_name, 'RMSE', 'MPJPE']].mean().reset_index()
    all_mean_metrics_df.to_csv(os.path.join(outputdir, f'mean_metrics_{_cfg.evaluate.n_repeat}_repeats.tsv'), sep='\t', index=False)

    # Uncertainty-calibration metrics (mu_sigma models only), saved regardless of the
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
    # length_hole per row, it just never made it into a saved table before this. Re-reads the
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
        # holes", which is what its shaded band (in lineplot_length_agg) is for.
        per_repeat_by_hole = [df.groupby(['method', 'method_param', 'length_hole'])[[pck_name, 'RMSE', 'MPJPE']].mean().reset_index()
                               for df in (pd.read_csv(f, sep='\t').pipe(lambda d: d[d['keypoint'] != 'all']) for f in total_metrics_files)]
        length_hole_metrics_df = (pd.concat(per_repeat_by_hole).groupby(['method', 'method_param', 'length_hole'])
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

        def _checkpoint_label(method_param):
            """The exact checkpoint directory name (what you actually typed into
            evaluate.checkpoints), not a guessed-at shortening -- get_short_label's regex assumes
            the dataset name starts right after the model type with an uppercase token (INH2B-style),
            which chronos_disk run names don't follow, so it either doesn't shorten at all or cuts
            at the wrong place. Every method_param ends in '_<checkpoint_dir_name>' (see
            'full_name +=' above), so matching against evaluate.checkpoints directly is exact."""
            for cp in _cfg.evaluate.checkpoints:
                cp_name = os.path.basename(str(cp).rstrip('/'))
                if cp_name.lower() in method_param.lower():
                    return cp_name
            return 'linear_interp' if 'linear_interp' in method_param else method_param

        def _legend_label(label, method_param, metric):
            """'<label> (n=<repeats>, mean <metric>=<value>)' -- the final, whole-test-set number
            for this model (all_mean_metrics_df, the same one saved to mean_metrics_<n>_repeats.tsv)
            and how many repeats it's actually averaged over (from mean_metrics_df's own 'repeat'
            column, not just _cfg.evaluate.n_repeat, in case a model is missing a repeat), attached
            directly to its legend entry so reading either aggregated plot doesn't require
            cross-referencing the tsv for the headline number."""
            final = all_mean_metrics_df.loc[all_mean_metrics_df['method_param'] == method_param, metric]
            n = mean_metrics_df.loc[mean_metrics_df['method_param'] == method_param, 'repeat'].nunique()
            if len(final):
                return f'{label} (n={n}, mean {metric}={final.iloc[0]:.3f})'
            return label

        def _display_colors(agg):
            """label -> color, read from shared_model_colors (built once, right after the models
            are constructed) via each label's underlying raw method_param -- so a checkpoint gets
            the same color in this plot as in every other plot of this test run, not a fresh
            palette computed independently per plot."""
            return {label: shared_model_colors[agg.loc[agg['label'] == label, 'method_param'].iloc[0]]
                    for label in agg['label'].unique()}

        # Same placement as the per-repeat comparison_length_hole_*/lineplot_length plots (plain
        # sns.lineplot legend): inside the axes, matplotlib's 'best' corner, boxed. No bbox_to_anchor,
        # no reserved-margin tight_layout rect -- those were for an outside-the-axes legend and
        # aren't needed here.
        def _place_legend(fig, ax):
            ax.legend(title='Models', loc='best', frameon=True, framealpha=0.6, alignment='left')
            plt.tight_layout()

        # Mean metric per keypoint, one bar group per keypoint, one bar per model, aggregated
        # across all n_repeat draws -- the per-repeat barplot_RMSE_keypoint above collapses every
        # keypoint into one number; this is its per-keypoint, cross-repeat counterpart, in the
        # same grouped-bar style used for dataset missingness plots (see
        # create_proba_missing_files.py's mean_length_per_keypoint_original_vs_fake).
        for metric in [pck_name, 'RMSE', 'MPJPE'] if _cfg.evaluate.plots.get('keypoint_metrics_agg', True) else []:
            def barplot_keypoint_agg(metric=metric):
                agg = keypoint_metrics_df.copy()
                agg['label'] = agg['method_param'].apply(_checkpoint_label)
                keypoints_list = sorted(agg['keypoint'].unique())
                labels = sorted(agg['label'].unique(), key=lambda l: ('0' if l == 'linear_interp' else '1', l))
                label_to_color = _display_colors(agg)

                fig, ax = plt.subplots(figsize=(max(12, len(keypoints_list) * 0.8), 5))
                x = np.arange(len(keypoints_list))
                width = 0.8 / max(len(labels), 1)
                for i, label in enumerate(labels):
                    method_param = agg.loc[agg['label'] == label, 'method_param'].iloc[0]
                    sub = agg[agg['label'] == label].set_index('keypoint')[f'{metric}_mean']
                    values = [sub.get(kp, np.nan) for kp in keypoints_list]
                    ax.bar(x + (i - (len(labels) - 1) / 2) * width, values, width,
                           label=_legend_label(label, method_param, metric), alpha=0.7, color=label_to_color[label])
                ax.set_xlabel('Keypoint')
                ax.set_ylabel(f'Mean {metric}')
                ax.set_title(f'Mean {metric} per Keypoint, {_cfg.evaluate.n_repeat} repeats ({_cfg.dataset.name})', loc='left')
                ax.set_xticks(x)
                ax.set_xticklabels(keypoints_list, rotation=45, ha='right')
                ax.grid(axis='y', alpha=0.3)
                _place_legend(fig, ax)

            plot_save(barplot_keypoint_agg, title=f'keypoint_metrics_{metric}_{_cfg.evaluate.n_repeat}_repeats',
                      only_png=False, outputdir=plots_dir)
            plt.close('all')

        # Mean metric vs hole length, aggregated across all n_repeat draws, all 3 metrics. PCK@0.01
        # was dropped from here once (the per-repeat lineplot_length/lineplot_all_length above
        # already plot it, with a bootstrapped CI band) but that reasoning doesn't actually hold:
        # this plot's band is std across each repeat's own mean, a different statistic from a
        # bootstrap CI over one repeat's individual holes -- true for PCK exactly as much as for
        # RMSE/MPJPE, so there was no real justification for treating it differently.
        for metric in [pck_name, 'RMSE', 'MPJPE'] if _cfg.evaluate.plots.get('length_hole_metrics_agg', True) else []:
            def lineplot_length_agg(metric=metric):
                agg = length_hole_metrics_df.copy()
                agg['label'] = agg['method_param'].apply(_checkpoint_label)
                labels = sorted(agg['label'].unique(), key=lambda l: ('0' if l == 'linear_interp' else '1', l))
                label_to_color = _display_colors(agg)
                fig, ax = plt.subplots(figsize=(10, 6))
                for label in labels:
                    method_param = agg.loc[agg['label'] == label, 'method_param'].iloc[0]
                    sub = agg[agg['label'] == label].sort_values('length_hole')
                    ax.plot(sub['length_hole'], sub[f'{metric}_mean'], label=_legend_label(label, method_param, metric),
                            color=label_to_color[label], marker='o', markersize=3, alpha=0.8)
                    # Shaded band = std of each repeat's own mean at this length_hole (not std of
                    # individual holes -- see length_hole_metrics_df's construction above): how much
                    # this line would move on a rerun with different holes, not how spread out
                    # individual predictions are. NaN (only one repeat had data at that length) ->
                    # no visible band there rather than a gap.
                    std = sub[f'{metric}_std'].fillna(0)
                    ax.fill_between(sub['length_hole'], sub[f'{metric}_mean'] - std, sub[f'{metric}_mean'] + std,
                                     color=label_to_color[label], alpha=0.2)
                ax.set_xlabel('Hole length')
                ax.set_ylabel(f'Mean {metric}')
                ax.set_title(f'Mean {metric} vs Hole Length, {_cfg.evaluate.n_repeat} repeats ({_cfg.dataset.name})'
                             f' -- shaded: std across repeat means', loc='left')
                ax.grid(alpha=0.3)
                _place_legend(fig, ax)

            plot_save(lineplot_length_agg, title=f'length_hole_metrics_{metric}_{_cfg.evaluate.n_repeat}_repeats',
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