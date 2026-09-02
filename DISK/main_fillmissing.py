import numpy as np
import os
import re
import sys
import fcntl
import shutil
import functools
import matplotlib

matplotlib.use('Agg')
basedir = '.'
import matplotlib.pyplot as plt
import time
import random
import logging
import pandas as pd
import hydra
from omegaconf import DictConfig, OmegaConf
import yaml
import json
import glob
from tqdm import tqdm
import itertools
import h5py
from DISK.utils.dataset_utils import load_datasets, chronos_collate_fn, close_h5_handles, set_dataset_epoch
from DISK.utils.utils import read_constant_file, plot_training, save_checkpoint, timeSince, load_checkpoint, read_constants_from_h5,\
    save_checkpoint, compute_present_timepoints_pct, apply_freeze, load_proba_from_h5, find_checkpoint_file, \
    get_checkpoint_model_divider, read_training_losses
from DISK.utils.transforms import init_transforms
from DISK.utils.train_fillmissing import construct_NN_model, feed_forward, compute_loss
from DISK.utils.transformer_lr_scheduler import TransformerLRScheduler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch import optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter

# dataset.name is conventionally written as a YAML list in conf_missing.yaml (see the
# dataset_group resolution below), and hydra.run.dir interpolates it bare (${dataset.name}) --
# OmegaConf stringifies a list value via Python's own repr, so the run directory ends up literally
# named e.g. "..._['Bogna_60_stride30_300Hz_to_60Hz_flatten_z']_1000_epochs" (brackets, quotes and
# all) instead of the plain dataset name. Registered before @hydra.main below runs (which composes
# and resolves hydra.run.dir), so conf_missing.yaml can use ${join_names:${dataset.name}} instead.
# Must be called only once per process -- guard against re-registering on module re-import (e.g.
# under pytest) rather than letting OmegaConf raise.
if not OmegaConf.has_resolver("join_names"):
    OmegaConf.register_new_resolver(
        "join_names",
        lambda names: names if isinstance(names, str) else '+'.join(str(n) for n in names),
    )

def _acquire_run_dir_lock(outputdir):
    """Fail fast if another training run is already writing to `outputdir`.

    The returned file object must stay referenced for the lifetime of the run; the OS drops the
    flock when the process exits, so there is no stale lock to clean up.
    """
    lock_file = open(os.path.join(outputdir, '.run_lock'), 'w')
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        logging.error(
            f"Another training run is already writing to {outputdir}. Two runs in one directory "
            f"interleave their logs, overwrite each other's checkpoints and tear training_losses.txt "
            f"(which then crashes the plotting step at the very end). Give this run its own "
            f"directory, e.g. a different dataset.alias or hydra.run.dir=<explicit/path>."
        )
        sys.exit(1)
    lock_file.write(f'pid={os.getpid()} started={time.strftime("%Y-%m-%d %H:%M:%S")}\n')
    lock_file.flush()
    return lock_file


def _check_config_coverage(h5_path_all, h5_path_used, split_name='train'):
    """Warn if any config present in the full (w-all-nans) data is absent from the
    variant actually used for training (e.g. w-0-nans)."""
    import h5py
    if not (os.path.exists(h5_path_all) and os.path.exists(h5_path_used)):
        return
    with h5py.File(h5_path_all, 'r') as f_all, h5py.File(h5_path_used, 'r') as f_used:
        all_configs = set(f_all[split_name].keys()) if split_name in f_all else set()
        used_configs = set(f_used[split_name].keys()) if split_name in f_used else set()
        missing = all_configs - used_configs
        if missing:
            logging.warning(
                f"[config coverage] split='{split_name}': configs {sorted(missing)} exist in the "
                f"full dataset but contribute NO samples to the variant being used for training "
                f"({os.path.basename(h5_path_used)}). These skeletons/animals will never be trained on."
            )

def get_data_paths(basedir, name_or_path):
    """
    Resolves absolute/relative paths and dynamically checks if the target 
    is an HDF5 or NPZ file.
    """
    if os.path.isabs(name_or_path):
        target = name_or_path
    else:
        target = os.path.join(basedir, 'datasets', name_or_path)

    if os.path.isfile(target):
        # User explicitly passed a direct file path in the config
        data_file = target
        data_dir = os.path.dirname(target)
        ext = os.path.splitext(target)[1][1:] # 'h5' or 'npz'
    else:
        # User passed a directory, look for the data files inside
        data_dir = target
        if os.path.exists(os.path.join(data_dir, 'dataset_w-all-nans.h5')):
            data_file = os.path.join(data_dir, 'dataset_w-all-nans.h5')
            ext = 'h5'
        else:
            # Check if any .npz files exist in the directory
            npz_files = glob.glob(os.path.join(data_dir, '*.npz'))
            if len(npz_files) > 0:
                data_file = npz_files[0]  # Just grab the first one to prove it exists
                ext = 'npz'
            else:
                # Fallback to default h5 string to let standard errors catch it
                data_file = os.path.join(data_dir, 'dataset_w-all-nans.h5')
                ext = 'h5'

    constant_file = os.path.join(data_dir, 'constants.py')
    return data_dir, data_file, constant_file, ext


def _sanitize_report_name(name):
    """Filesystem-safe version of a dataset_origin string for use in a filename."""
    return re.sub(r'[^\w.\-]', '_', name)


def _report_filename(ds_key):
    """Name of the training_losses file for a given dataset key.

    ds_key=None keeps the original, single-dataset filename unchanged (non-multi-skeleton
    runs never had a "which dataset" question to begin with). Multi-skeleton runs get one
    file per dataset in dataset.group, since a shared anchor file can only ever carry one
    dataset's per-keypoint columns -- see DISK/main_fillmissing.py's per-epoch reporting.
    """
    if ds_key is None:
        return 'training_losses.txt'
    return f'training_losses__{_sanitize_report_name(ds_key)}.txt'

@hydra.main(version_base=None, config_path="conf", config_name="conf_missing")
def my_app(_cfg: DictConfig) -> None:
    if _cfg.training.seed:
        torch.manual_seed(_cfg.training.seed)
        random.seed(0)
        np.random.seed(0)

    outputdir = os.getcwd()
    basedir = hydra.utils.get_original_cwd()

    # hydra.run.dir is templated only on (network.type, dataset.alias, training.epochs), so two
    # launches agreeing on those three share a directory and trample each other. Refuse the second.
    _run_lock = _acquire_run_dir_lock(outputdir)

    # Disable PyTorch anomaly detection for better performance, since we are not debugging gradients here
    torch.autograd.set_detect_anomaly(False)
    
    """ LOGGING AND PATHS """
    logging.info(f'basedir: {basedir}')
    logging.info(f'{_cfg}')

    net_type = _cfg.network.type.lower()
    print_every = _cfg.training.get('print_every', 1)

    # set up TensorBoard logging
    log_dir = os.path.join(outputdir, 'tensorboard')
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    """ DATA """
    # ── NEW DYNAMIC ANCHOR LOGIC ──
    use_group_attn = _cfg.network.get('use_group_attn', True) if 'chronos_disk' in net_type else False
    
    # 1. Safely resolve the list of datasets regardless of legacy or new YAML structure.
    # dataset.name is itself conventionally written as a YAML list in conf_missing.yaml (single
    # entry or not), so wrapping it in another list here without checking would nest it --
    # dataset_group[0] then comes out as a ListConfig instead of a string, and everything
    # downstream that expects primary_dataset_name to be a path-like string breaks.
    if hasattr(_cfg.dataset, 'group') and _cfg.dataset.group:
        dataset_group = list(_cfg.dataset.group)
        # group REPLACES name entirely when set -- it is not added to it -- so a dataset.name
        # left over from a previous run (e.g. still pointing at a pretraining dataset) is
        # silently ignored rather than combined with dataset.group. Easy to miss since the only
        # visible symptom is an unexpected step count; warn loudly instead.
        if _cfg.dataset.name:
            logging.warning(
                f"dataset.group is set ({dataset_group}), which takes priority over dataset.name "
                f"({_cfg.dataset.name}) -- dataset.name is being IGNORED entirely for this run, "
                f"not combined with dataset.group. Clear dataset.group if you meant to train on "
                f"dataset.name alone, or list every dataset you want (dataset.name included) "
                f"inside dataset.group if you meant to combine them."
            )
    else:
        name = _cfg.dataset.name
        dataset_group = [name] if isinstance(name, str) else list(name)

    if len(dataset_group) > 1 and not use_group_attn and 'chronos_disk' not in net_type:
        logging.error(
            f"Cannot train on multiple datasets ({len(dataset_group)}) without using chronos_disk architecture and "
            f"use_group_attn. Multi-skeleton training requires the masked attention "
            f"approach (use_group_attn: True) to prevent tensor shape mismatches."
        )
        sys.exit(1)
        
    primary_dataset_name = dataset_group[0]
    
    # 2. Determine if we are doing multi-skeleton training
    is_multi_skeleton = 'chronos_disk' in net_type and use_group_attn and (len(dataset_group) > 1 or getattr(_cfg.dataset, 'alias', None))

    # 3. Establish the global anchor constants from the primary dataset
    _, primary_data_file, primary_const_file, primary_ext = get_data_paths(basedir, primary_dataset_name)

    if os.path.exists(primary_const_file):
        dataset_constants = read_constant_file(primary_const_file)
    elif primary_ext == 'h5' and os.path.exists(primary_data_file):
        dataset_constants = read_constants_from_h5(primary_data_file)
    else:
        raise ValueError(f'Neither constants.py nor valid dataset found for {primary_dataset_name}')
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info("Device: {}".format(device))
    
    train_datasets, val_datasets = [], []

    logging.info('Loading datasets...')
    if _cfg.dataset.skeleton_file is not None:
        skeleton_file_path = os.path.join(basedir, 'datasets', _cfg.dataset.skeleton_file)
        if not os.path.exists(skeleton_file_path):
            raise ValueError(f'no skeleton file found in', skeleton_file_path)
    else:
        skeleton_file_path = None

    group_dividers = []
    for name in dataset_group:
        data_dir, data_file, constant_file_path, ext = get_data_paths(basedir, name)

        if os.path.exists(constant_file_path):
            ds_constants = read_constant_file(constant_file_path)
        elif ext == 'h5' and os.path.exists(data_file):
            ds_constants = read_constants_from_h5(data_file)
        else:
            raise ValueError(f'Neither constants.py nor dataset found for {name}')

        group_dividers.append(ds_constants.DIVIDER)

        # Safely handle configs depending on file format
        proba_df, length_proba_df = None, None
        
        if ext == 'h5' and os.path.exists(data_file):
            with h5py.File(data_file, 'r') as h5f:
                if 'metadata' in h5f and len(h5f['metadata'].keys()) > 0:
                    available_configs = list(h5f['metadata'].keys())
                    target_config = available_configs[0]
                    # Only try to load from h5 if metadata actually exists
                    proba_df, length_proba_df = load_proba_from_h5(data_file, config_name=target_config)

        # If it's an NPZ file OR an H5 file that didn't have internal metadata, fallback to CSVs
        if proba_df is None or length_proba_df is None:
            indep = _cfg.feed_data.transforms.add_missing.get('indep_keypoints', True)
            suffix = '' if indep else '_set_keypoints'
            
            p_missing_path = os.path.join(data_dir, f'proba_missing{suffix}.csv')
            p_length_path = os.path.join(data_dir, f'proba_missing_length{suffix}.csv')
            
            if os.path.exists(p_missing_path) and os.path.exists(p_length_path):
                proba_df = pd.read_csv(p_missing_path)
                length_proba_df = pd.read_csv(p_length_path)
            else:
                logging.warning(f"Could not find internal metadata OR {p_missing_path} / {p_length_path}")
            
            if os.path.exists(p_missing_path) and os.path.exists(p_length_path):
                # Read normally (NO index_col=0) because they were saved with index=False
                proba_df = pd.read_csv(p_missing_path)
                length_proba_df = pd.read_csv(p_length_path)
            else:
                logging.warning(f"Could not find {p_missing_path} or {p_length_path}")
                proba_df, length_proba_df = None, None

        # 2. Pass the loaded DataFrames explicitly to init_transforms
        dataset_transforms, _ = init_transforms(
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

        # Only check config coverage if we are working with h5 files
        if ext == 'h5':
            _check_config_coverage(
                h5_path_all=os.path.join(data_dir, 'dataset_w-all-nans.h5'),
                h5_path_used=os.path.join(data_dir, 'dataset_w-0-nans.h5'),
                split_name='train',
            )
            _check_config_coverage(
                h5_path_all=os.path.join(data_dir, 'dataset_w-all-nans.h5'),
                h5_path_used=os.path.join(data_dir, 'dataset_w-0-nans.h5'),
                split_name='val',
            )
        
        # Override the dataset format dynamically based on what we found
        actual_format = _cfg.dataset.get('format', ext)

        tr_ds, val_ds, _ = load_datasets(
            dataset_name=name, 
            dataset_constants=ds_constants,
            transform=dataset_transforms,
            dataset_type='supervised',
            suffix='_w-0-nans', 
            root_path=basedir, 
            outputdir=outputdir,
            skeleton_file=skeleton_file_path, 
            label_type='all',
            verbose=_cfg.feed_data.verbose,
            file_format=actual_format
        )
        # Only append valid datasets (filters out missing splits)
        if tr_ds is not None:
            train_datasets.append(tr_ds)
        if val_ds is not None:
            val_datasets.append(val_ds)

    # For chronos_disk multi-skeleton groups, the model's channel width must fit every
    # dataset in the group (e.g. mixing a 2D and a 3D dataset) -- size it from the group's
    # max DIVIDER, not just the primary dataset's. Every other backbone is already
    # restricted to a single dataset by the sys.exit(1) guard above, so it keeps using the
    # primary dataset's own DIVIDER unchanged.
    group_max_divider = max(group_dividers) if 'chronos_disk' in net_type else dataset_constants.DIVIDER

    # A checkpoint loaded to continue or fine-tune training pins that width too: its in_proj /
    # out_proj were sized for the width it was trained at, so building the model at this
    # group's width instead makes load_state_dict fail on a size mismatch (fine-tuning a
    # 3D-trained model on a 2D dataset being the usual case). Build at the checkpoint's width
    # and let the collate zero-pad this group's coordinates up to it -- the channel_mask
    # emitted alongside keeps the padded channels out of the loss and the RMSE.
    # channel_widen, when set, tells load_checkpoint (below, once the model exists) to copy the
    # checkpoint's narrower in_proj/out_proj weights into the matching channels of the wider
    # model instead of a strict (shape-mismatched) load -- see widen_and_load_chronos_checkpoint.
    channel_widen = None
    checkpoint_to_load = find_checkpoint_file(os.path.join(basedir, _cfg.training.load)) if _cfg.training.load else None
    if 'chronos_disk' in net_type and checkpoint_to_load is not None:
        checkpoint_divider = get_checkpoint_model_divider(checkpoint_to_load, device='cpu')
        if checkpoint_divider is not None and checkpoint_divider != group_max_divider:
            if checkpoint_divider < group_max_divider:
                # Opt-in: a checkpoint pretrained on fewer coordinate channels (e.g. 2D) can be
                # widened onto a group that needs more (e.g. adds a 3D dataset) by keeping the
                # trained x/y weights and leaving the new z channel at its random init, rather
                # than refusing outright. Off by default since it changes what "resuming a
                # checkpoint" means -- the new channel starts cold, it isn't really "resumed".
                if not _cfg.training.get('allow_channel_widen', False):
                    logging.error(
                        f"Checkpoint {checkpoint_to_load} was trained with {checkpoint_divider} coordinate "
                        f"channels, but this dataset group needs {group_max_divider}. The narrower "
                        f"checkpoint has no weights for the extra channel(s), so it cannot be loaded here. "
                        f"Train from scratch on this group, point training.load at a model trained with "
                        f"at least {group_max_divider} channels, or set training.allow_channel_widen=True "
                        f"to keep the trained channels and randomly initialize the rest."
                    )
                    sys.exit(1)
                logging.info(
                    f"Checkpoint {checkpoint_to_load} was trained with {checkpoint_divider} coordinate "
                    f"channels and this dataset group needs {group_max_divider}. training.allow_channel_widen "
                    f"is set: building the model at {group_max_divider} channels, copying the checkpoint's "
                    f"trained weights into channels 0-{checkpoint_divider - 1} and leaving "
                    f"{checkpoint_divider}-{group_max_divider - 1} at their random initialization."
                )
                channel_widen = (checkpoint_divider, group_max_divider, int(_cfg.feed_data.mask))
                # group_max_divider stays as this group's own (wider) requirement -- unlike the
                # branch below, there is no fixed checkpoint width to defer to here.
            else:
                logging.info(
                    f"Checkpoint {checkpoint_to_load} was trained with {checkpoint_divider} coordinate "
                    f"channels and this dataset group has {group_max_divider}; building the model with "
                    f"{checkpoint_divider} channels and zero-padding the data up to it."
                )
                group_max_divider = checkpoint_divider

    # Failsafe in case nothing loaded at all
    if len(train_datasets) == 0:
        raise ValueError("Failed to load any training datasets. Check if dataset_w-0-nans files exist in your folders.")
    
    # Handle missing validation sets smoothly
    if len(val_datasets) == 0:
        logging.warning("None of the loaded datasets have enough samples for a validation split.")
        logging.warning("Falling back to using the training data for validation to prevent crashes.")
        val_datasets = train_datasets  # Fallback to train data for evaluation

    # Combine datasets if multiple folders were provided 
    combined_train_ds = torch.utils.data.ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    combined_val_ds = torch.utils.data.ConcatDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]

    # Use the custom collate function ONLY for Chronos
    collate = functools.partial(chronos_collate_fn, max_divider=group_max_divider) if 'chronos_disk' in net_type else None

    # Keep the worker pool alive across epochs: each worker opens its own lazy h5 handle on its
    # first read (see SupervisedDataset._get_sample), so respawning them every epoch means
    # tearing down and reopening every handle each time for no benefit. Must stay False when
    # n_cpus == 0, where DataLoader rejects persistent_workers outright.
    persistent = _cfg.training.n_cpus > 0

    # pin_memory speeds up the host->GPU copy of each batch (pinned staging buffer + async DMA);
    # only meaningful when actually training on a GPU.
    pin = torch.cuda.is_available()
    # Without an explicit generator, DataLoader draws the per-epoch shuffle order from the
    # global torch RNG, which keeps advancing across epochs -- so which sample lands in which
    # batch depends on everything that has already consumed that RNG (data loading order, model
    # init, etc). A dedicated generator seeded here means the shuffle order depends only on
    # training.seed and how many epochs *this* loader has iterated, which is what lets a
    # from-scratch run and a run resumed from a checkpoint see matching batches at matching
    # phase-epochs (both start their DataLoader fresh, so both start this generator at draw 0).
    shuffle_generator = torch.Generator().manual_seed(_cfg.training.seed) if _cfg.training.seed else None
    train_loader = DataLoader(combined_train_ds, batch_size=_cfg.training.batch_size, shuffle=True,
                              num_workers=_cfg.training.n_cpus, collate_fn=collate,
                              persistent_workers=persistent, pin_memory=pin, generator=shuffle_generator)
    val_loader = DataLoader(combined_val_ds, batch_size=_cfg.training.batch_size, shuffle=False,
                            num_workers=_cfg.training.n_cpus, collate_fn=collate,
                            persistent_workers=persistent, pin_memory=pin)
    
    # SANITY CHECK: Log average missingness in training data with detailed tables
    if _cfg.training.get('do_sanity_check', True) and not is_multi_skeleton:
        logging.info("\n" + "="*70)
        logging.info("DATA SANITY CHECK: Missingness Analysis")
        logging.info("="*70)

        missing_per_kp = np.zeros(dataset_constants.N_KEYPOINTS)
        n_distinct_missing_per_sample = []
        total_samples = 0

        # bound the sanity check to a fixed number of batches instead of a raw full pass
        sanity_check_batches = _cfg.training.get('sanity_check_batches', 50)
        try:
            sanity_iterator = itertools.islice(train_loader, sanity_check_batches)
        except TypeError:
            sanity_iterator = train_loader  # plain DataLoader case, already finite

        all_mask_holes = []
        for data_dict in sanity_iterator:
            mask_holes = data_dict['mask_holes'].numpy()
            
            # Reconstruct (Batch, Time, Keypoints) if using chronos_collate_fn
            if 'chronos_disk' in net_type:
                num_kps = dataset_constants.N_KEYPOINTS
                num_samples = mask_holes.shape[0] // num_kps
                # Chronos shape is (Batch * Keypoints, Time) -> reshape to (Batch, Keypoints, Time) -> (Batch, Time, Keypoints)
                mask_holes = mask_holes.reshape(num_samples, num_kps, -1).transpose(0, 2, 1)

            # Store the correctly shaped array for the present_timepoints function later
            all_mask_holes.append(torch.from_numpy(mask_holes))
            
            missing_per_kp += np.sum(mask_holes, axis=(0, 1))

            for i in range(mask_holes.shape[0]):
                n_distinct = np.sum(np.any(mask_holes[i], axis=0))
                n_distinct_missing_per_sample.append(n_distinct)

            total_samples += mask_holes.shape[0]
    
        total_timepoints = total_samples * dataset_constants.SEQ_LENGTH
        pct_missing_per_kp = (missing_per_kp / total_timepoints) * 100
        
        # TABLE 1: Per-Keypoint Statistics
        logging.info(f"\nTABLE 1: Per-Keypoint Missing Statistics ({total_samples} samples analyzed)")
        logging.info("-" * 45)
        logging.info(f"{'Keypoint Name':<25} | {'Missing %':>10}")
        logging.info("-" * 45)
        for i, kp in enumerate(dataset_constants.KEYPOINTS):
            logging.info(f"{kp:<25} | {pct_missing_per_kp[i]:>9.2f}%")
        logging.info("-" * 45)
        
        # TABLE 2: Distribution of # Distinct Missing Keypoints per Sample
        n_distinct_array = np.array(n_distinct_missing_per_sample)
        unique_counts, count_freq = np.unique(n_distinct_array, return_counts=True)
        pct_samples = (count_freq / len(n_distinct_array)) * 100
        
        logging.info(f"\nTABLE 2: Distribution of Distinct # Missing Keypoints per Sample")
        logging.info("-" * 50)
        logging.info(f"{'# Distinct Missing KPs':<25} | {'% of Samples':>20}")
        logging.info("-" * 50)
        for count, freq, pct in zip(unique_counts, count_freq, pct_samples):
            logging.info(f"{int(count):<25} | {pct:>19.2f}%")
        logging.info("-" * 50)
        
        logging.info(f"\nSummary:")
        logging.info(f"  Total samples: {total_samples}")
        logging.info(f"  Total timepoints: {total_timepoints}")
        logging.info(f"  Avg # distinct missing keypoints/sample: {np.mean(n_distinct_array):.2f}")
        logging.info(f"  Overall missing rate: {(np.sum(missing_per_kp) / total_timepoints / dataset_constants.N_KEYPOINTS) * 100:.2f}%")
        logging.info("="*70 + "\n")
        
        # Log present timepoints statistics
        logging.info("\n" + "="*70)
        logging.info("PRESENT TIMEPOINTS ANALYSIS")
        logging.info("="*70)
        
        # Pass the reshaped data we already collected, avoiding a broken second loop over the DataLoader
        present_stats = compute_present_timepoints_pct(torch.cat(all_mask_holes).numpy(), dataset_constants.SEQ_LENGTH)
        
        logging.info(f"Train set - Present timepoints per sample (averaged over keypoints):")
        logging.info(f"  Mean: {present_stats['mean_count']:.1f}/{dataset_constants.SEQ_LENGTH} timepoints ({present_stats['mean_pct']:.1f}%)")
        logging.info(f"  Std:  ±{present_stats['std_count']:.1f} timepoints (±{present_stats['std_pct']:.1f}%)")
        logging.info(f"  Range: {present_stats['min_count']:.0f}-{present_stats['max_count']:.0f} timepoints ({present_stats['min_pct']:.1f}%-{present_stats['max_pct']:.1f}%)")
        
        # Per-keypoint table
        logging.info(f"\nTABLE: Per-Keypoint Present Timepoints (averaged over {len(present_stats['per_sample_pct'])} samples)")
        logging.info("-" * 50)
        logging.info(f"{'Keypoint Name':<25} | {'Present Count':>10} | {'Present %':>10}")
        logging.info("-" * 50)
        for i, kp in enumerate(dataset_constants.KEYPOINTS):
            logging.info(f"{kp:<25} | {present_stats['per_keypoint_count'][i]:>10.1f} | {present_stats['per_keypoint_pct'][i]:>9.1f}%")
        logging.info("-" * 50)
        logging.info("="*70 + "\n")
    
    # override val_loader with fixed holes if requested
    fixed_val = _cfg.feed_data.transforms.add_missing.get('fixed_val', False)

    if fixed_val:
        logging.info('Generating fixed val set with default hole generation...')
        fixed_transforms, _ = init_transforms(_cfg, dataset_constants.KEYPOINTS, dataset_constants.DIVIDER,
                                            dataset_constants.SEQ_LENGTH, basedir, outputdir)

        fixed_val_dataset, _, _ = load_datasets(dataset_name=_cfg.dataset.name,
                                                dataset_constants=dataset_constants,
                                                transform=fixed_transforms,
                                                dataset_type='supervised',
                                                suffix='_w-0-nans',
                                                root_path=basedir,
                                                outputdir=outputdir,
                                                skeleton_file=skeleton_file_path,
                                                label_type='all',
                                                verbose=_cfg.feed_data.verbose)

        logging.info('Caching fixed val samples...')
        fixed_val_cache = [fixed_val_dataset[i] for i in range(len(fixed_val_dataset))]
        # This loop indexes the dataset from the PARENT process, which opens a parent-side h5
        # handle -- and the train_loader re-forks its workers after this point, so every worker
        # would inherit it. HDF5 handles must not be shared across a fork; close it here so each
        # worker keeps opening its own. The cache above already holds every sample in RAM, so
        # nothing downstream needs the file again.
        close_h5_handles(fixed_val_dataset)
        val_loader = DataLoader(fixed_val_cache, batch_size=_cfg.training.batch_size,
                                shuffle=False, num_workers=0, collate_fn=collate)
        logging.info('Fixed val set cached with default hole generation')

    """ MODEL INITIALIZATION """
    logging.info('Initializing prediction model...')
    model = construct_NN_model(_cfg, dataset_constants, skeleton_file_path, device, model_divider=group_max_divider)

    total_params = sum(p.numel() for p in model.parameters())

    if 'hierarchical' in net_type:
        w0_params = sum(p.numel() for p in model.pk_encoder.parameters())
        w1_params = sum(p.numel() for p in model.transformer_model.parameters())
        param_stats = {
            'Model_Type': _cfg.network.type,
            'Params_W0': w0_params,
            'Params_W1': w1_params,
            'Params_Total': total_params
        }
    elif 'chronos_disk' in net_type:
        time_params  = sum(p.numel() for block in model.blocks for p in block.time_attn.parameters())
        space_params = sum(p.numel() for block in model.blocks if hasattr(block, 'group_attn') for p in block.group_attn.parameters())
        ffn_params   = sum(p.numel() for block in model.blocks for p in block.ffn.parameters())
        embed_params = sum(p.numel() for p in model.in_proj.parameters())
        if hasattr(model, 'time_emb'):
            embed_params += sum(p.numel() for p in model.time_emb.parameters())
        norm_params  = sum(p.numel() for p in model.final_norm.parameters()) if hasattr(model, 'final_norm') else 0
        out_params   = sum(p.numel() for p in model.out_proj.parameters())

        param_stats = {
            'Model_Type'       : _cfg.network.type,
            'Params_Embed'     : embed_params,
            'Params_Time_Attn' : time_params,
            'Params_Space_Attn': space_params,
            'Params_FFN'       : ffn_params,
            'Params_Norm_Out'  : norm_params + out_params,
            'Params_Total'     : total_params,
        }
    else:
        param_stats = {
            'Model_Type': _cfg.network.type,
            'Params_Total': total_params
        }

    logging.info("="*50)
    logging.info(f" ARCHITECTURE SUMMARY: {param_stats['Model_Type'].upper()}")
    logging.info("="*50)
    if 'Params_W0' in param_stats:
        logging.info(f"  > Spatial Encoder (W0):   {param_stats['Params_W0']:,} params")
        logging.info(f"  > Temporal Decoder (W1):  {param_stats['Params_W1']:,} params")
    elif 'Params_Time_Attn' in param_stats:
        logging.info(f"  > Input Projection:       {param_stats['Params_Embed']:,} params")
        logging.info(f"  > Time Attention:         {param_stats['Params_Time_Attn']:,} params")
        logging.info(f"  > Space Attention:        {param_stats['Params_Space_Attn']:,} params")
        logging.info(f"  > Feed-Forward (FFN):     {param_stats['Params_FFN']:,} params")
        logging.info(f"  > Output + Norm:          {param_stats['Params_Norm_Out']:,} params")

        # Sanity check
        accounted = sum(param_stats[k] for k in param_stats if k.startswith('Params_') and k != 'Params_Total')
        if accounted != total_params:
            logging.warning(f"  [!] Unaccounted params: {total_params - accounted:,}")
    logging.info(f"  > TOTAL PARAMETERS:       {param_stats['Params_Total']:,} params")
    logging.info("="*50)

    stats_path = os.path.join(outputdir, 'model_params.json')
    with open(stats_path, 'w') as f:
        json.dump(param_stats, f, indent=4)


    # ── loss criterion (no optimizer dependency) ──────────────────────────────
    if _cfg.training.loss.type == 'l1':
        criterion_seq = nn.L1Loss(reduction='none')
    elif _cfg.training.loss.type == 'l2':
        criterion_seq = nn.MSELoss(reduction='none')
    else:
        raise NotImplementedError(
            f'[ERROR][MAIN_FILLMISSING] Loss type should be "l1" or "l2". '
            f'Given: {_cfg.training.loss.type}'
        )

    start = time.time()
    past_val_rmse = np.inf
    start_epoch = 1

    # Only the current best checkpoint is kept (each improvement deletes the previous one), so a
    # long run leaves no trace of how the model looked earlier. Every Nth improvement is therefore
    # also copied to a model_milestone_epoch* file, which the pruning below never matches and so
    # keeps for good. 0 disables milestones. Counter restarts from 0 when resuming a run.
    keep_every_n_best = _cfg.training.get('keep_every_n_best', 10)
    n_best_saves = 0

    # ── Step 1: load model weights only, before optimizer exists ─────────────
    w0_only_transfer = ('hierarchical' in net_type and getattr(_cfg.network, 'freeze_w0', False))

    loaded_print_every = 1

    # checkpoint_to_load was resolved above (the same file the channel width was read from)
    if checkpoint_to_load is not None:
        logging.info(f'Loading model weights from {os.path.basename(checkpoint_to_load)}')
        start_epoch, loaded_print_every = load_checkpoint(
            model, None, checkpoint_to_load,
            device, scheduler=None, cfg=_cfg, channel_widen=channel_widen
        )
        start_epoch += 1
    elif _cfg.training.load:
        logging.warning(f'training.load is set but no model_epoch* checkpoint was found in {_cfg.training.load}')
            

    # ── Step 2: re-apply freeze (load_checkpoint restores requires_grad) ─────
    freeze_requested = (
        ('hierarchical' in net_type and getattr(_cfg.network, 'freeze_w0', False)) or
        ('chronos_disk' in net_type and getattr(_cfg.network, 'freeze_time_attn', False))
    )
    if freeze_requested:
        apply_freeze(model, net_type)

    # ── Step 3: build optimizer against correct requires_grad flags ───────────
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=_cfg.training.learning_rate
    )

    # ── Step 4: build scheduler (needs optimizer) ─────────────────────────────
    lambda1 = lambda ith_epoch: (
        _cfg.training.model_scheduler.rate ** (ith_epoch // _cfg.training.model_scheduler.steps_epoch)
    )
    if _cfg.training.model_scheduler.type == 'lambdalr':
        model_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda1)
    elif _cfg.training.model_scheduler.type == 'transformer':
        total_steps  = int(_cfg.training.epochs * len(train_loader))
        warmup_steps = int(total_steps / 10)
        model_scheduler = TransformerLRScheduler(
            optimizer, init_lr=1e-4, peak_lr=_cfg.training.learning_rate,
            final_lr=1e-6, final_lr_scale=0.05,
            warmup_steps=warmup_steps, decay_steps=total_steps - warmup_steps
        )

    # ─ Step 5: load optimizer and scheduler state if possible, with handling for freeze changes ─────
    if _cfg.training.load:
        for item in os.listdir(os.path.join(basedir, _cfg.training.load)):
            if item.startswith('model_epoch') and not item.endswith('txt'):
                checkpoint_path = os.path.join(basedir, _cfg.training.load, item)
                ckpt = torch.load(checkpoint_path, map_location=device)

                want_optimizer = _cfg.training.get('load_optimizer', True)

                if 'hierarchical' in net_type:
                    saved_freeze = ckpt.get('freeze_w0', False)
                    current_freeze = getattr(_cfg.network, 'freeze_w0', False)
                    freeze_key_name = 'freeze_w0'
                elif 'chronos_disk' in net_type:
                    saved_freeze = ckpt.get('freeze_time_attn', False)
                    current_freeze = getattr(_cfg.network, 'freeze_time_attn', False)
                    freeze_key_name = 'freeze_time_attn'
                else:
                    saved_freeze = current_freeze = False
                    freeze_key_name = None

                if current_freeze:
                    # W0-only transfer (or frozen time-attn transfer): W1/other params
                    # were reset and the optimizer's param set differs from the
                    # checkpoint's — always start fresh, regardless of load_optimizer.
                    logging.info(
                        f"{freeze_key_name}=True: optimizer/scheduler state discarded, starting fresh."
                    )
                elif not want_optimizer:
                    logging.info(
                        f"Config flag 'load_optimizer' is False. "
                        f"Discarding saved optimizer and starting fresh."
                    )
                elif saved_freeze == current_freeze:
                    logging.info("Freeze config matches and load_optimizer=True. Restoring optimizer state...")
                    if 'optimizer_state_dict' in ckpt and optimizer is not None:
                        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                    if 'scheduler_state_dict' in ckpt and model_scheduler is not None:
                        model_scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                else:
                    logging.info(
                        f"{freeze_key_name} changed ({saved_freeze} → {current_freeze}), "
                        f"optimizer state discarded, starting fresh."
                    )
                break

    # ── Training loss file(s) ─────────────────────────────────────────────────
    # One file per dataset in dataset.group for multi-skeleton runs (see _report_filename),
    # since a single shared file can only ever carry one dataset's per-keypoint columns. The
    # curve of the run being resumed is read before the output files are opened, because a run
    # resumed into its own directory has the same file(s) on both ends. Each is only written
    # out once its first new row exists, which is when its width can be compared (see below).
    # ds -> column order (keypoint names), frozen the first time that dataset is seen so every
    # later row for it stays the same width.
    report_columns = {}
    file_outputs = {}  # report filename -> open file handle
    pending_history = {}  # report filename -> lines
    if _cfg.training.load and not w0_only_transfer:
        load_dir = os.path.join(basedir, _cfg.training.load)
        for item in sorted(os.listdir(load_dir)):
            if item.startswith('training_losses') and item.endswith('.txt'):
                with open(os.path.join(load_dir, item), 'r') as f:
                    pending_history[item] = f.readlines()[:(start_epoch - 1) // loaded_print_every]

    def _write_report_row(ds_key, new_row):
        fname = _report_filename(ds_key)
        fh = file_outputs.get(fname)
        if fh is None:
            fh = open(fname, 'w')
            file_outputs[fname] = fh
        hist = pending_history.pop(fname, None)
        if hist:
            # The per-keypoint columns follow the skeleton, so a checkpoint trained on
            # another dataset left rows of a different width. Fusing the two curves gives
            # a ragged file, and the plotting step below reads it back for every run.
            if len(hist[-1].split()) == len(new_row.split()):
                fh.writelines(hist)
            else:
                logging.warning(
                    f'The run being resumed logged {len(hist[-1].split())} values per epoch and this '
                    f'one logs {len(new_row.split())} for {fname} (the per-keypoint columns differ '
                    f'between the two datasets), so it starts at the current epoch instead of '
                    f'carrying the previous curve over. The full history is still in the loaded '
                    f'run\'s own directory.')
        fh.writelines(new_row)

    for ith_epoch in range(start_epoch, start_epoch + _cfg.training.epochs):
        # Phase-epoch: 0 at the first epoch of *this* run, whether that's epoch 1 of a
        # from-scratch run or the first epoch after a checkpoint load. Seeded transforms key on
        # this instead of ith_epoch so a fine-tune resumed at, say, epoch 827 draws the same
        # holes/order at its phase-epoch 0 as a from-scratch run draws at its own epoch 1 --
        # the two are only comparable if compared this way, not at matching absolute epochs.
        set_dataset_epoch(combined_train_ds, ith_epoch - start_epoch)
        set_dataset_epoch(combined_val_ds, ith_epoch - start_epoch)

        ave_loss_per_kp_train = None
        ave_rmse_per_kp_train = None
        ave_loss_train = 0
        ave_rmse_train = 0

        ### TRAINING LOOP
        try:
            steps_per_epoch = len(train_loader)
            batch_iterator = train_loader
        except TypeError:
            # IterableDataset has no len() -> Calculate based on total samples and slice it
            steps_per_epoch = len(train_loader.flat_index) // _cfg.training.batch_size
            if steps_per_epoch == 0: steps_per_epoch = 100 # safety fallback
            batch_iterator = itertools.islice(train_loader, steps_per_epoch)

        for step, data_dict in enumerate(batch_iterator):
            optimizer.zero_grad()
            data_with_holes = data_dict['X'].to(device)
            if torch.any(torch.isnan(data_dict['x_supp'])):
                print('[MAIN_FILLMISSING][main train loop] nan in input data')
                sys.exit(1)
            data_full = data_dict['x_supp'].to(device)
            mask_holes = data_dict['mask_holes'].to(device)

            extra_kwargs = {}
                
            if 'group_ids' in data_dict:
                extra_kwargs['group_ids'] = data_dict['group_ids'].to(device)
            if 'attention_mask' in data_dict:
                extra_kwargs['attention_mask'] = data_dict['attention_mask'].to(device)
            if 'channel_mask' in data_dict:
                extra_kwargs['channel_mask'] = data_dict['channel_mask'].to(device)
            # ADD THIS LINE:
            if 'batch_kp_names' in data_dict:
                extra_kwargs['batch_kp_names'] = data_dict['batch_kp_names']
            if 'batch_dataset_names' in data_dict:
                extra_kwargs['batch_dataset_names'] = data_dict['batch_dataset_names']

            de_out, _, total_loss, loss_original, list_rmse,loss_per_kp, rmse_per_kp = feed_forward(data_with_holes,
                                                                           mask_holes, group_max_divider,
                                                                           model, _cfg, data_full=data_full,
                                                                           criterion_seq=criterion_seq,
                                                                           **extra_kwargs)
            
            ave_loss_train += total_loss.item()
            ave_rmse_train += list_rmse.mean().item()

            if ave_loss_per_kp_train is None:
                if isinstance(loss_per_kp, dict):
                    ave_loss_per_kp_train = {k: [v] for k, v in loss_per_kp.items()}
                    ave_rmse_per_kp_train = {k: [v] for k, v in rmse_per_kp.items()}
                else:
                    ave_loss_per_kp_train = loss_per_kp.detach() if loss_per_kp is not None else torch.zeros(1, device=device)
                    ave_rmse_per_kp_train = rmse_per_kp.detach() if rmse_per_kp is not None else torch.zeros(1, device=device)
            else:
                if isinstance(loss_per_kp, dict):
                    for k, v in loss_per_kp.items():
                        ave_loss_per_kp_train.setdefault(k, []).append(v)
                        ave_rmse_per_kp_train.setdefault(k, []).append(rmse_per_kp[k])
                else:
                    if loss_per_kp is not None: ave_loss_per_kp_train += loss_per_kp.detach()
                    if rmse_per_kp is not None: ave_rmse_per_kp_train += rmse_per_kp.detach()

            total_loss.backward()
            clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                25, norm_type=2
            )
            optimizer.step()
            # Full parameter-tensor NaN scan is expensive (one kernel launch per tensor + a
            # GPU sync to evaluate); only every 100 steps (matching the logging cadence below)
            # instead of every step, since this is a safety net, not something that needs to
            # catch a problem on the exact step it happens.
            if step % 100 == 0:
                if torch.stack([torch.isnan(p).any() for p in model.parameters()]).any():
                    raise ValueError('[ERROR][MAIN_FILLMISSING][main train loop] Nans in the model weights after optimizer '
                                     'step')
                logging.info(f"Epoch {ith_epoch} | Step {step}/{steps_per_epoch} | Batch Loss: {total_loss.item():.4f}")

        model_scheduler.step()
        ave_loss_train /= steps_per_epoch
        ave_rmse_train /= steps_per_epoch
        
        if isinstance(ave_loss_per_kp_train, dict):
            ave_loss_per_kp_train = {k: sum(v)/len(v) for k, v in ave_loss_per_kp_train.items()}
            ave_rmse_per_kp_train = {k: sum(v)/len(v) for k, v in ave_rmse_per_kp_train.items()}
        else:
            ave_loss_per_kp_train /= steps_per_epoch
            ave_rmse_per_kp_train /= steps_per_epoch

        logging.info(f"Finished training Epoch {ith_epoch}. Running validation and saving model...")

        ### EVALUATION
        if ith_epoch % print_every == 0 and ith_epoch != start_epoch:
            with torch.no_grad():
                ave_loss_eval, ave_rmse_eval, _, ave_loss_per_kp, ave_rmse_per_kp = compute_loss(
                    model, val_loader, group_max_divider, criterion_seq, _cfg, device
                )

                logging.info(f'Epoch {ith_epoch:>3}: TrainLoss {ave_loss_train:.6f} EvalLoss {ave_loss_eval:.6f} ')
                logging.info(f'{"":>11}TrainRMSE {ave_rmse_train:.6f} EvalRMSE {ave_rmse_eval:.6f} ')
                logging.info(f'{"":>11}Time since beginning: {timeSince(start, (ith_epoch - start_epoch) / _cfg.training.epochs)} '
                             f'-- Completed: {(ith_epoch - start_epoch) / _cfg.training.epochs * 100:.1f}% \n')

                # Format per-keypoint loss and RMSE as space-separated values
                if isinstance(ave_loss_per_kp, dict):
                    # Keys are (dataset_origin, keypoint_name) tuples (see _loss_mixed_k/
                    # _rmse_mixed_k) -- this branch fires for every chronos_disk run, not just
                    # multi-skeleton ones (apply_model dispatches on cfg.network.type alone).
                    # Write one row to one file PER dataset, each keeping its own keypoint
                    # columns, instead of only ever persisting the first dataset in
                    # dataset.group and discarding the rest (TensorBoard still gets every
                    # dataset's numbers too, via the per-kp scalars logged below).
                    ds_names = sorted({ds for ds, kp in ave_loss_per_kp.keys()})
                    # Exactly one dataset (single-dataset chronos_disk run, group or not) is
                    # the pre-split shape of this dict -- keep byte-for-byte legacy behavior:
                    # same filename, same dataset_constants.KEYPOINTS column order, no suffix
                    # anywhere, rather than renaming training_losses.txt for every chronos_disk
                    # user regardless of whether they actually trained on more than one dataset.
                    single_dataset = len(ds_names) == 1
                    for ds in ds_names:
                        write_key = None if single_dataset else ds
                        if write_key is None:
                            kps = list(dataset_constants.KEYPOINTS)
                        else:
                            if ds not in report_columns:
                                report_columns[ds] = sorted(kp for (d, kp) in ave_loss_per_kp.keys() if d == ds)
                            kps = report_columns[ds]

                        loss_per_kp_eval_str  = ' '.join([f'{ave_loss_per_kp.get((ds, kp), 0.0):.6f}' for kp in kps])
                        rmse_per_kp_eval_str  = ' '.join([f'{ave_rmse_per_kp.get((ds, kp), 0.0):.6f}' for kp in kps])
                        loss_per_kp_train_str = ' '.join([f'{ave_loss_per_kp_train.get((ds, kp), 0.0):.6f}' for kp in kps])
                        rmse_per_kp_train_str = ' '.join([f'{ave_rmse_per_kp_train.get((ds, kp), 0.0):.6f}' for kp in kps])

                        new_row = '%.6f %.6f %.6f %.6f %.4f %s %s %s %s \n' % (
                            ave_loss_train, ave_rmse_train, ave_loss_eval, ave_rmse_eval,
                            model_scheduler.get_last_lr()[0],
                            loss_per_kp_train_str, rmse_per_kp_train_str,
                            loss_per_kp_eval_str,  rmse_per_kp_eval_str
                        )
                        _write_report_row(write_key, new_row)
                else:
                    loss_per_kp_eval_str  = ' '.join([f'{v:.6f}' for v in ave_loss_per_kp.cpu().numpy()]) if ave_loss_per_kp is not None else ''
                    rmse_per_kp_eval_str  = ' '.join([f'{v:.6f}' for v in ave_rmse_per_kp.cpu().numpy()]) if ave_rmse_per_kp is not None else ''
                    loss_per_kp_train_str = ' '.join([f'{v:.6f}' for v in ave_loss_per_kp_train.cpu().numpy()]) if ave_loss_per_kp_train is not None else ''
                    rmse_per_kp_train_str = ' '.join([f'{v:.6f}' for v in ave_rmse_per_kp_train.cpu().numpy()]) if ave_rmse_per_kp_train is not None else ''

                    new_row = '%.6f %.6f %.6f %.6f %.4f %s %s %s %s \n' % (
                        ave_loss_train, ave_rmse_train, ave_loss_eval, ave_rmse_eval,
                        model_scheduler.get_last_lr()[0],
                        loss_per_kp_train_str, rmse_per_kp_train_str,
                        loss_per_kp_eval_str,  rmse_per_kp_eval_str
                    )
                    _write_report_row(None, new_row)

                # Log to TensorBoard
                writer.add_scalar('Loss/train', ave_loss_train, global_step=ith_epoch)
                writer.add_scalar('Loss/eval', ave_loss_eval, global_step=ith_epoch)
                writer.add_scalar('RMSE/train', ave_rmse_train, global_step=ith_epoch)
                writer.add_scalar('RMSE/eval', ave_rmse_eval, global_step=ith_epoch)
                writer.add_scalar('LearningRate', model_scheduler.get_last_lr()[0], global_step=ith_epoch)
                # Log per-keypoint losses and RMSEs
                if ave_loss_per_kp is not None:
                    if isinstance(ave_loss_per_kp, dict):
                        # Keys are (dataset_origin, keypoint_name) tuples. Tag per dataset so
                        # TensorBoard groups them (and so two datasets sharing a keypoint name,
                        # e.g. both having "nose", don't land on the same tag) -- but only when
                        # there's genuinely more than one dataset (single_dataset, computed
                        # above): this branch fires for every chronos_disk run, so a lone
                        # dataset keeps the exact plain "Loss_per_kp_eval/<kp>" tag it always
                        # had, instead of every chronos_disk user's tag names changing.
                        for (ds_name, kp_name), kp_loss in ave_loss_per_kp.items():
                            tag = kp_name if single_dataset else f'{ds_name}/{kp_name}'
                            writer.add_scalar(f'Loss_per_kp_eval/{tag}', kp_loss, global_step=ith_epoch)
                        for (ds_name, kp_name), kp_rmse in ave_rmse_per_kp.items():
                            tag = kp_name if single_dataset else f'{ds_name}/{kp_name}'
                            writer.add_scalar(f'RMSE_per_kp_eval/{tag}', kp_rmse, global_step=ith_epoch)
                    elif not is_multi_skeleton:
                        for kp_idx, kp_loss in enumerate(ave_loss_per_kp.cpu().numpy()):
                            kp_name = dataset_constants.KEYPOINTS[kp_idx]
                            writer.add_scalar(f'Loss_per_kp_eval/{kp_name}', kp_loss, global_step=ith_epoch)
                        for kp_idx, kp_rmse in enumerate(ave_rmse_per_kp.cpu().numpy()):
                            kp_name = dataset_constants.KEYPOINTS[kp_idx]
                            writer.add_scalar(f'RMSE_per_kp_eval/{kp_name}', kp_rmse, global_step=ith_epoch)

                if ave_rmse_eval < past_val_rmse:
                    past_val_rmse = ave_rmse_eval
                    for item in os.listdir(outputdir):
                        if item.startswith('model_epoch') and not item.endswith('txt'):
                            # overwrite and make the file blank instead - ref: https://stackoverflow.com/a/4914288/3553367
                            open(os.path.join(outputdir, item), 'w').close()
                            os.remove(os.path.join(outputdir, item))
                    logging.info('saving model...')
                    path_model = os.path.join(os.path.join(outputdir, f'model_epoch{ith_epoch}'))
                    value_dict = {'ave_loss_train': ave_loss_train,
                                  'ave_rmse_train': ave_rmse_train,
                                  'ave_loss_eval': ave_loss_eval,
                                  'ave_rmse_eval': ave_rmse_eval,
                                  'lr': model_scheduler.get_last_lr()[0],
                                  'print_every': print_every}
                    save_checkpoint(model, ith_epoch, optimizer, value_dict, path_model, scheduler=model_scheduler)

                    n_best_saves += 1
                    if keep_every_n_best and n_best_saves % keep_every_n_best == 0:
                        # Copy rather than re-serialise: identical bytes, no second pass over the
                        # model, and no risk of the two files disagreeing.
                        milestone_path = os.path.join(outputdir, f'model_milestone_epoch{ith_epoch}')
                        shutil.copyfile(path_model, milestone_path)
                        logging.info(f'kept milestone checkpoint {os.path.basename(milestone_path)} '
                                     f'(improvement #{n_best_saves})')

        if ith_epoch % 50 == 0 or ith_epoch == start_epoch + _cfg.training.epochs - 1:  # to flush
            for fname in list(file_outputs.keys()):
                file_outputs[fname].close()
                file_outputs[fname] = open(fname, 'a')

    with torch.no_grad():
        # ave_loss_train, ave_rmse_train, _, _, _ = compute_loss(model, train_loader, dataset_constants.DIVIDER, criterion_seq, _cfg, device)
        ave_loss_eval, ave_rmse_eval, _, ave_loss_per_kp, ave_rmse_per_kp = compute_loss(model, val_loader, group_max_divider, criterion_seq, _cfg, device)
        value_dict = {'ave_loss_train': ave_loss_train, 'ave_rmse_train': ave_rmse_train, 'ave_loss_eval': ave_loss_eval,
                  'ave_rmse_eval': ave_rmse_eval, 'lr': model_scheduler.get_last_lr()[0]}
        save_checkpoint(model, ith_epoch, optimizer, value_dict,
                        os.path.join(os.path.join(outputdir, f'model_last_epoch{ith_epoch}')), scheduler=model_scheduler)

    for fh in file_outputs.values():
        fh.close()
    if not file_outputs:
        # No eval epoch ever ran (e.g. training.epochs < print_every) -- nothing was opened,
        # but the legacy single file is still expected to exist (if empty) for the plotting
        # step below, matching the pre-split behavior of always opening it eagerly.
        fname = _report_filename(None)
        open(fname, 'w').close()
        file_outputs[fname] = None

    """Plot training curves"""
    plots_dir = os.path.join(outputdir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    # Handle seaborn style availability across different matplotlib versions
    style_name = 'seaborn' if 'seaborn' in plt.style.available else 'seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default'

    # One pass per dataset report file: ds_key=None is the legacy single-dataset filename
    # (report_columns has no entry for it, so it falls back to dataset_constants.KEYPOINTS,
    # matching pre-split behavior exactly). Multi-skeleton runs get one plot set per dataset,
    # suffixed with that dataset's name, instead of only ever plotting the first one.
    for fname in file_outputs:
        ds_key = next((ds for ds in report_columns if _report_filename(ds) == fname), None)
        kp_labels = report_columns.get(ds_key, dataset_constants.KEYPOINTS)
        suffix = f'_{_sanitize_report_name(ds_key)}' if ds_key else ''

        df = read_training_losses(fname)
        offset = 0 if df.shape[0] < 100 else 10

        with plt.style.context('dark_background'):
            fig_main, figs_per_kp = plot_training(df, offset=offset, print_every=print_every,
                                                  plot_per_keypoint=_cfg.training.get('plot_per_keypoint', False),
                                                  keypoints=kp_labels)
            fig_main.savefig(os.path.join(plots_dir, f'loss{suffix}_dark.svg'), transparent=True)
            plt.close(fig_main)
            for idx, fig_kp in enumerate(figs_per_kp):
                kp_name = kp_labels[idx] if idx < len(kp_labels) else f'kp_{idx}'
                fig_kp.savefig(os.path.join(plots_dir, f'loss_per_keypoint_{kp_name}{suffix}_dark.svg'), transparent=True)
                plt.close(fig_kp)

        with plt.style.context(style_name):
            fig_main, figs_per_kp = plot_training(df, offset=offset, print_every=print_every,
                                                  plot_per_keypoint=_cfg.training.get('plot_per_keypoint', False),
                                                  keypoints=kp_labels)
            fig_main.savefig(os.path.join(plots_dir, f'loss{suffix}.svg'))
            plt.close(fig_main)
            for idx, fig_kp in enumerate(figs_per_kp):
                kp_name = kp_labels[idx] if idx < len(kp_labels) else f'kp_{idx}'
                fig_kp.savefig(os.path.join(plots_dir, f'loss_per_keypoint_{kp_name}{suffix}.svg'))
                plt.close(fig_kp)

    ### AUTO TEST TRIGGER
    if _cfg.training.get('auto_test', False):
        logging.info("==================================================")
        logging.info("Starting automatic evaluation...")
        import subprocess
        from omegaconf import OmegaConf  # Ensure this is imported
        
        # Use relative path since we're running subprocess with cwd=basedir
        script_path = os.path.join("DISK", "test_fillmissing.py")
        
        # Extract checkpoint directory name (last part of outputdir path)
        checkpoint_name = os.path.basename(outputdir)
        # Build the test output directory: results/models/{network_type}/test_{checkpoint_name}
        test_output_dir = os.path.join("results", "models", _cfg.network.type, "test", f"test_{checkpoint_name}")
        
        # Build the base command with Hydra overrides
        cmd = [
            sys.executable,
            script_path,
            # 1. Output directory: use the proper format
            f"hydra.run.dir={test_output_dir}",
            
            # 2. Checkpoint path: point it to the model you just trained
            f"evaluate.checkpoints=[{outputdir}]",
            
            # 3. Dataset Overrides
            #f"dataset.name={_cfg.dataset.name}",  
            f"dataset.name={primary_dataset_name}",
            "dataset.stride=30",
            
            # 4. Hardware & Batching
            "evaluate.n_cpus=8",
            "evaluate.batch_size=32",

            # feed_data overrides to ensure evaluation uses the same transforms as training
            f"feed_data.transforms.add_missing.pad={_cfg.feed_data.transforms.add_missing.pad}",
            
            # 5. Evaluation specific settings
            "evaluate.original_coordinates=false",
            "evaluate.n_plots=5",
            "evaluate.n_repeat=5" 
        ]
        
        # 6. Dynamically retrieve ALL transform parameters to match training exactly
        if 'transforms' in _cfg.feed_data and _cfg.feed_data.transforms is not None:
            # Convert the Hydra DictConfig to a standard Python dictionary
            transforms_config = OmegaConf.to_container(_cfg.feed_data.transforms, resolve=True)
            
            def flatten_for_hydra(d, parent_key='', add_plus_prefix=False):
                """Recursively flattens a dictionary into Hydra CLI dot-notation overrides."""
                items = []
                for k, v in d.items():
                    new_key = f"{parent_key}.{k}" if parent_key else k
                    # Use ++ (add or override) instead of + to prevent Hydra strictness errors
                    prefix = "++" if add_plus_prefix else "" 
                    if isinstance(v, dict):
                        items.extend(flatten_for_hydra(v, new_key, add_plus_prefix=True))
                    elif isinstance(v, list):
                        list_str = ",".join([f"'{item}'" if isinstance(item, str) else str(item) for item in v])
                        items.append(f"{prefix}{new_key}=[{list_str}]")
                    elif isinstance(v, str):
                        items.append(f"{prefix}{new_key}='{v}'")
                    elif v is None:
                        items.append(f"{prefix}{new_key}=null")
                    else:
                        items.append(f"{prefix}{new_key}={v}")
                return items

            # Generate the list of overrides and append them to the command
            transform_overrides = flatten_for_hydra(transforms_config, parent_key="feed_data.transforms")
            cmd.extend(transform_overrides)
        
        logging.info(f"Running command: \n {' '.join(cmd)}")
        
        try:
            # check=True ensures an exception is raised if the test script fails
            # cwd=basedir ensures the subprocess runs from the project root
            subprocess.run(cmd, check=True, cwd=basedir)
            logging.info("Automatic evaluation completed successfully.")
        except subprocess.CalledProcessError as e:
            logging.error(f"[ERROR][MAIN_FILLMISSING] Evaluation subprocess failed with exit code {e.returncode}")

    return past_val_rmse


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format=f'[%(levelname)s][%(asctime)s] %(message)s',
                        datefmt='%d-%b-%y %H:%M:%S',
                        )
    logger = logging.getLogger(__name__)

    my_app()
