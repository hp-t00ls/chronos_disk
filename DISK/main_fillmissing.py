"""
Training entry point: python DISK/main_fillmissing.py (Hydra, DISK/conf/conf_missing.yaml +
conf/network/<network>.yaml).

The setup functions (resolve_dataset_group, load_group_datasets, build_loaders, apply_freeze_or_lora,
write_model_params, build_scheduler) build the datasets of dataset.group, their samplers and loaders, the model,
LoRA or freezing and the LR schedule; my_app then runs the training loop: one forward/loss per batch through
train_fillmissing.feed_forward, an eval on the fixed val set every print_every epochs, best checkpoint and early
stopping, per-dataset loss reports (training_losses_*.txt), training cost (training_perfs.json), and auto_test.
See ARCHITECTURE.md for how a training sample is built.
"""
import numpy as np
import math
import os
import re
import sys
import fcntl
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
from DISK.utils import run_comparison
from DISK.utils import training_perfs as perfs_record
from DISK.utils.dataset_utils import load_datasets, chronos_collate_fn, close_h5_handles, set_dataset_epoch, read_h5_skeletons, \
    FixedSubsetSampler, HoleCopiesDataset, CopyNumberingSampler, PerDatasetDrawSampler, dataset_shares, balanced_pass, \
    allocate_budget, capped_draws
from DISK.utils.utils import read_constant_file, plot_training, save_checkpoint, timeSince, load_checkpoint, read_constants_from_h5,\
    save_checkpoint, compute_present_timepoints_pct, apply_freeze, load_proba_from_h5, find_checkpoint_file, \
    get_checkpoint_model_divider, read_training_losses, loss_tag, drop_unused_quantile_levels
from DISK.utils.transforms import init_transforms
from DISK.utils.train_fillmissing import construct_NN_model, feed_forward, compute_loss
from DISK.models.transformer import resolve_group_attn_mode
from DISK.utils.transformer_lr_scheduler import TransformerLRScheduler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch import optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.tensorboard import SummaryWriter
from torch.utils.flop_counter import FlopCounterMode
import contextlib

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


def _refuse_finished_run_dir(_cfg, outputdir, basedir):
    """Fail fast if `outputdir` already holds a trained run (a checkpoint or a training_losses
    file). The lock above only stops two runs writing at the same time; a new launch into a
    FINISHED run's directory would empty its training_losses*.txt at the first eval and delete
    its best model_epoch* checkpoint at the first new best. Only allowed when resuming that very
    run (training.load points at outputdir)."""
    load = _cfg.training.get('load', None)
    if load and os.path.realpath(os.path.join(basedir, load)) == os.path.realpath(outputdir):
        return
    existing = sorted(f for f in os.listdir(outputdir)
                      if f.startswith(('model_epoch', 'model_last_epoch')) or
                      (f.startswith('training_losses') and f.endswith('.txt')))
    if existing:
        logging.error(
            f"{outputdir} already contains a trained run ({', '.join(existing[:4])}"
            f"{', ...' if len(existing) > 4 else ''}). Starting here would empty its training_losses "
            f"and delete its best checkpoint. Give this run its own directory (a different "
            f"dataset.alias or hydra.run.dir=<path>), delete the old run's directory to replace it, "
            f"or resume it with training.load=<this directory>.")
        sys.exit(1)


def _check_config_coverage(h5_path_all, h5_path_used, split_name='train'):
    """Warn if any config present in the full (w-all-nans) data is absent from the
    variant actually used for training (e.g. w-0-nans). w-all-nans has no NaN-count limit, so a
    config missing from the used variant still has its full candidate-window count sitting in
    the 'all' file -- read that, rather than just naming the config, so the warning also shows
    how much data this actually cost (e.g. a config with a handful of candidate windows to begin
    with reads very differently than one with hundreds, all lost to fragmentary tracking)."""
    import h5py
    if not (os.path.exists(h5_path_all) and os.path.exists(h5_path_used)):
        return
    with h5py.File(h5_path_all, 'r') as f_all, h5py.File(h5_path_used, 'r') as f_used:
        all_configs = set(f_all[split_name].keys()) if split_name in f_all else set()
        used_configs = set(f_used[split_name].keys()) if split_name in f_used else set()
        missing = all_configs - used_configs
        if missing:
            counts = {
                c: (f_all[split_name][c]['X'].shape[0] if 'X' in f_all[split_name][c] else '?')
                for c in missing
            }
            detail = ', '.join(f'{c} ({counts[c]} candidate windows)' for c in sorted(missing))
            logging.warning(
                f"[config coverage] split='{split_name}': configs {detail} exist in the "
                f"full dataset but contribute NO samples to the variant being used for training "
                f"({os.path.basename(h5_path_used)}). These skeletons/animals will never be trained on."
            )


def _check_train_val_config_overlap(h5_path_used):
    """Warn about configs present in only one of train/val within the variant actually used for
    training -- distinct from _check_config_coverage above, which only catches a config missing
    from w-0-nans entirely (relative to w-all-nans) for a single split. train and val are loaded
    fully independently (see load_datasets), so a config can have samples in one and none in the
    other -- "partially absent" rather than absent -- and the two directions mean very different
    things: a train-only config still gets real gradients (see main_fillmissing.py's per-config
    training_losses report), just no validation signal for it specifically; a val-only config is
    never trained on at all, so its contribution to eval loss/RMSE is closer to an
    out-of-distribution generalization probe than an actual validation of what was trained."""
    import h5py
    if not os.path.exists(h5_path_used):
        return
    with h5py.File(h5_path_used, 'r') as f:
        train_configs = set(f['train'].keys()) if 'train' in f else set()
        val_configs = set(f['val'].keys()) if 'val' in f else set()

        def _detail(configs, split):
            counts = {c: (f[split][c]['X'].shape[0] if 'X' in f[split][c] else '?') for c in configs}
            return ', '.join(f'{c} ({counts[c]} samples)' for c in sorted(configs))

        train_only = train_configs - val_configs
        if train_only:
            logging.warning(
                f"[config coverage] partially absent: configs {_detail(train_only, 'train')} have "
                f"train samples but NO val samples in {os.path.basename(h5_path_used)} -- they "
                f"contribute real gradients during training but are never validated on, so the "
                f"reported eval loss/RMSE says nothing about how well the model does on these "
                f"skeletons specifically (see their own training_losses_<config>.txt for the "
                f"train-side numbers)."
            )

        val_only = val_configs - train_configs
        if val_only:
            logging.warning(
                f"[config coverage] partially absent: configs {_detail(val_only, 'val')} have val "
                f"samples but NO train samples in {os.path.basename(h5_path_used)} -- the model "
                f"never sees these skeletons during training, so their contribution to the "
                f"reported eval loss/RMSE is closer to an out-of-distribution generalization test "
                f"than a validation of what was actually trained."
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


def dataset_skeletons(basedir, name):
    """Distinct skeletons a training run on dataset `name` would load, from file headers alone.
    Training loads dataset_w-0-nans.h5 (not the all-nans file get_data_paths points at), and a
    legacy npz dataset holds exactly one skeleton."""
    data_dir, data_file, constant_file, ext = get_data_paths(basedir, name)
    if os.path.exists(constant_file):
        constants = read_constant_file(constant_file)
    elif ext == 'h5' and os.path.exists(data_file):
        constants = read_constants_from_h5(data_file)
    else:
        raise ValueError(f'Neither constants.py nor dataset found for {name}')
    h5_path = os.path.join(data_dir, 'dataset_w-0-nans.h5')
    if ext == 'h5' and os.path.exists(h5_path):
        return read_h5_skeletons(h5_path, constants)
    return {tuple(constants.KEYPOINTS)}


def _sanitize_report_name(name):
    """Filesystem-safe version of a dataset_origin string for use in a filename."""
    return re.sub(r'[^\w.\-]', '_', name)


def _strip_dataset_prefix(ds_key, dataset_group):
    """ds_key is dataset_origin, "<dataset_name>__<config_name>" (see dataset_utils.py). When
    this run trains on a single dataset (dataset_group has exactly one entry), that dataset-name
    prefix is identical across every file this run writes -- redundant, so callers that turn
    ds_key into a filename/suffix strip it down to just the config (config_00, not
    <dataset_name>__config_00). Kept for a real multi-dataset run, where it's the only thing
    telling two different datasets' same-numbered configs apart."""
    if dataset_group and len(dataset_group) == 1:
        prefix = f'{dataset_group[0]}__'
        if ds_key.startswith(prefix):
            return ds_key[len(prefix):]
    return ds_key


def _report_filename(ds_key, dataset_group=None):
    """Name of the training_losses file for a given dataset key.

    ds_key=None keeps the original, single-dataset filename unchanged (non-multi-skeleton
    runs never had a "which dataset" question to begin with). Multi-skeleton runs get one
    file per dataset in dataset.group, since a shared anchor file can only ever carry one
    dataset's per-keypoint columns -- see DISK/main_fillmissing.py's per-epoch reporting.
    """
    if ds_key is None:
        return 'training_losses.txt'
    return f'training_losses_{_sanitize_report_name(_strip_dataset_prefix(ds_key, dataset_group))}.txt'

def resolve_dataset_group(_cfg, net_type):
    """The datasets this run trains on (dataset.group, or dataset.name alone) and chronos_disk's group
    attention mode (None for every other backbone). Exits on a dataset.name left next to a
    dataset.group, and on several datasets without chronos_disk."""
    group_attn_mode = resolve_group_attn_mode(_cfg.network) if 'chronos_disk' in net_type else None
    
    # 1. Safely resolve the list of datasets regardless of legacy or new YAML structure.
    # dataset.name is a plain scalar string (see conf_missing.yaml); dataset.group, when used for
    # multi-dataset training, is a list. Handle both defensively rather than assuming either shape.
    if hasattr(_cfg.dataset, 'group') and _cfg.dataset.group:
        dataset_group = list(_cfg.dataset.group)
        # group REPLACES name entirely when set -- it is not added to it -- so a dataset.name
        # left over from a previous run (e.g. still pointing at a pretraining dataset) is
        # silently ignored rather than combined with dataset.group. Easy to miss since the only
        # visible symptom is an unexpected step count; log it and stop via sys.exit(1) below --
        # the logging call alone has no effect on control flow, hence the explicit exit.
        if _cfg.dataset.name:
            logging.error(
                f"dataset.group is set ({dataset_group}), which takes priority over dataset.name "
                f"({_cfg.dataset.name}) -- dataset.name is being IGNORED entirely for this run, "
                f"not combined with dataset.group. Clear dataset.group if you meant to train on "
                f"dataset.name alone; clear dataset.name if dataset.group alone is correct; or "
                f"list every dataset you want (dataset.name included) inside dataset.group if you "
                f"meant to combine them."
            )
            sys.exit(1)
    else:
        name = _cfg.dataset.name
        dataset_group = [name] if isinstance(name, str) else list(name)

    if len(dataset_group) > 1 and group_attn_mode is None:
        logging.error(
            f"Cannot train on multiple datasets ({len(dataset_group)}) without the chronos_disk architecture. "
            f"Multi-skeleton training needs its group attention (network.group_attn_mode: "
            f"multivariate or univariate) to prevent tensor shape mismatches."
        )
        sys.exit(1)
    return dataset_group, group_attn_mode


def enable_tf32(_cfg, device):
    # network.tf32 (chronos_disk.yaml): fp32 matmuls on the tensor cores in TF32, as Chronos-2's
    # fine-tuning sets it on sm80+ GPUs (pipeline.fit: tf32=has_sm80 and not use_cpu). Training only, as
    # in Chronos-2, whose predict leaves it off.
    if getattr(_cfg.network, 'tf32', False) and device.type == 'cuda' and torch.cuda.get_device_capability()[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        logging.info("TF32 matmuls enabled (network.tf32)")


def load_group_datasets(_cfg, basedir, outputdir, dataset_group, group_attn_mode, net_type):
    """Loads every dataset of the group with its own missing-data transforms. Returns the primary
    dataset's constants, the skeleton file, whether the data holds several skeletons, the train and val
    datasets with their dataset.group names (val falls back to train when no dataset has a val
    split), and the model's channel width (the group's widest DIVIDER for chronos_disk)."""
    primary_dataset_name = dataset_group[0]
    
    # 2. Establish the global anchor constants from the primary dataset
    _, primary_data_file, primary_const_file, primary_ext = get_data_paths(basedir, primary_dataset_name)

    if os.path.exists(primary_const_file):
        dataset_constants = read_constant_file(primary_const_file)
    elif primary_ext == 'h5' and os.path.exists(primary_data_file):
        dataset_constants = read_constants_from_h5(primary_data_file)
    else:
        raise ValueError(f'Neither constants.py nor valid dataset found for {primary_dataset_name}')

    # Multi-skeleton = the data holds at least two distinct skeletons (keypoint-name sets), whether
    # they come from several datasets in dataset.group or from several keypoint configs inside one
    # dataset.name (a group of datasets sharing one skeleton is not multi-skeleton; one heterogeneous
    # dataset is). Read from the h5 headers before anything is loaded -- see read_h5_skeletons -- so
    # an incompatible combination fails right here instead of after the datasets are built.
    skeletons = set().union(*(dataset_skeletons(basedir, n) for n in dataset_group))
    is_multi_skeleton = len(skeletons) > 1
    # fixed_k reshapes every sample to the one K the model was built with, so it cannot take a
    # second skeleton.
    if group_attn_mode == 'fixed_k' and is_multi_skeleton:
        raise ValueError(
            f"network.group_attn_mode=fixed_k cannot train on multiple skeletons, but the datasets "
            f"contain {len(skeletons)} distinct keypoint sets (keypoint counts "
            f"{sorted(len(s) for s in skeletons)}). Use group_attn_mode: multivariate or univariate."
        )

    train_datasets, val_datasets = [], []
    train_names, val_names = [], []  # dataset.group entry of each appended dataset, for logging

    logging.info('Loading datasets...')
    if _cfg.dataset.skeleton_file is not None:
        skeleton_file_path = os.path.join(basedir, 'datasets', _cfg.dataset.skeleton_file)
        if not os.path.exists(skeleton_file_path):
            raise ValueError(f'no skeleton file found in', skeleton_file_path)
    else:
        skeleton_file_path = None

    # feed_data.time_aug: training windows cut afresh from the full recordings (TimeAugDataset)
    time_aug_cfg = _cfg.feed_data.get('time_aug', None)
    time_aug = None
    if time_aug_cfg is not None and time_aug_cfg.get('enabled', False):
        time_aug = dict(min_length=time_aug_cfg.min_length, max_length=time_aug_cfg.max_length,
                        min_rate=time_aug_cfg.min_rate, seed=_cfg.feed_data.transforms.add_missing.get('seed', None),
                        real_gaps=bool(time_aug_cfg.get('real_gaps', False)), min_real=time_aug_cfg.get('min_real', None),
                        missing_weighted=bool(time_aug_cfg.get('missing_weighted', False)))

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
            _check_train_val_config_overlap(os.path.join(data_dir, 'dataset_w-0-nans.h5'))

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
            file_format=actual_format,
            time_aug=time_aug,
            real_gaps_windows=_cfg.feed_data.get('real_gaps_windows', None),
        )
        # Only append valid datasets (filters out missing splits)
        if tr_ds is not None:
            train_datasets.append(tr_ds)
            train_names.append(name)
        if val_ds is not None:
            val_datasets.append(val_ds)
            val_names.append(name)

    # For chronos_disk multi-skeleton groups, the model's channel width must fit every
    # dataset in the group (e.g. mixing a 2D and a 3D dataset) -- size it from the group's
    # max DIVIDER, not just the primary dataset's. Every other backbone is already
    # restricted to a single dataset by the sys.exit(1) guard above, so it keeps using the
    # primary dataset's own DIVIDER unchanged.
    group_max_divider = max(group_dividers) if 'chronos_disk' in net_type else dataset_constants.DIVIDER

    # Failsafe in case nothing loaded at all
    if len(train_datasets) == 0:
        raise ValueError("Failed to load any training datasets. Check if dataset_w-0-nans files exist in your folders.")
    
    # Handle missing validation sets smoothly
    if len(val_datasets) == 0:
        logging.warning("None of the loaded datasets have enough samples for a validation split.")
        logging.warning("Falling back to using the training data for validation to prevent crashes.")
        val_datasets = train_datasets  # Fallback to train data for evaluation
        val_names = train_names

    return (dataset_constants, skeleton_file_path, is_multi_skeleton, train_datasets, val_datasets,
            train_names, val_names, group_max_divider)


def describe_batch(data_full, attention_mask, group_ids, dataset_names, top=6):
    """training.log_grad_spikes: one line per window of a batch (dataset, real length, largest |coordinate|
    of the normalised target), the `top` largest coordinates first, for finding what a gradient spike
    came from."""
    rows = []
    valid = attention_mask.bool() if attention_mask is not None else torch.ones(data_full.shape[:2], dtype=torch.bool,
                                                                                 device=data_full.device)
    for g in torch.unique(group_ids):
        r = (group_ids == g).nonzero().flatten()
        v = valid[r]
        coords = data_full[r].abs().amax(dim=-1)  # (rows, T)
        biggest = coords[v].max().item() if v.any() else float('nan')
        name = dataset_names[int(r[0])] if dataset_names else '?'
        rows.append((biggest, name.split('_60_')[0], int(v[0].sum()), len(r)))
    rows.sort(reverse=True)
    return '; '.join(f'{n} T={t} K={k} max|x|={m:.1f}' for m, n, t, k in rows[:top]) + \
        f' | batch: {len(rows)} windows, max|x| median {np.median([m for m, *_ in rows]):.1f}'


def build_loaders(_cfg, outputdir, train_datasets, val_datasets, train_names, val_names,
                  combined_train_ds, combined_val_ds, collate):
    """The train and val DataLoaders, sized and sampled by training.sampling (see conf_missing.yaml);
    writes sampling_shares.tsv to outputdir when sampling is on."""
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
    shuffle_generator = torch.Generator().manual_seed(_cfg.training.seed) if _cfg.training.seed is not None else None

    # Epoch and val sizes, relative to the data (training.sampling: train_alpha, val_alpha,
    # epoch_fraction, val_fraction -- see conf_missing.yaml). One "balanced pass" = K x the power
    # mean (order train_alpha) of the K train sizes: one plain pass over every window for a single
    # dataset or alpha=1, fewer draws when a big dataset is down-weighted. Temperature sampling
    # (every window of dataset i weighted n_i ** (alpha - 1), so dataset i is drawn with
    # probability ~ n_i ** alpha) only applies to several datasets: with one there is nothing to
    # balance. val_alpha does the same for how the val windows are split (null = train_alpha).
    # training.sampling.enabled false (default): one plain pass per epoch and the whole val set.
    sampling_cfg = _cfg.training.get('sampling', None) or {}
    sampling_on = bool(sampling_cfg.get('enabled', False))
    alpha = sampling_cfg.get('train_alpha', None) if sampling_on else None
    val_alpha = sampling_cfg.get('val_alpha', None) if sampling_on else None
    if val_alpha is None:
        val_alpha = alpha
    epoch_fraction = float(sampling_cfg.get('epoch_fraction', 1.0) or 1.0) if sampling_on else 1.0
    val_fraction = sampling_cfg.get('val_fraction', None) if sampling_on else None
    # Absolute sizes, as in Chronos-2 (training counted in steps, independent of the data): when set,
    # they replace epoch_fraction / val_fraction, so changing train_alpha (which changes the
    # balanced pass) leaves the epoch -- hence early-stopping patience in steps -- and the val set alone.
    epoch_steps = sampling_cfg.get('epoch_steps', None) if sampling_on else None
    val_windows = sampling_cfg.get('val_windows', None) if sampling_on else None
    # train_hole_copies / val_hole_copies; runs from before the split have one hole_copies for both
    legacy_hole_copies = bool(sampling_cfg.get('hole_copies', False))
    train_hole_copies = bool(sampling_cfg.get('train_hole_copies', legacy_hole_copies)) if sampling_on else False
    val_hole_copies = bool(sampling_cfg.get('val_hole_copies', legacy_hole_copies)) if sampling_on else False
    max_copy_pct = sampling_cfg.get('train_max_copy_pct', None) if sampling_on else None
    train_sizes = [len(d) for d in train_datasets]
    balancing = alpha is not None and len(train_datasets) > 1
    if max_copy_pct is not None and not balancing:
        logging.info('[sampling] training.sampling.train_max_copy_pct not used: it caps the repeats that balancing '
                     'several datasets (train_alpha) creates.')
        max_copy_pct = None
    if sampling_on and alpha is not None and not balancing:
        logging.info('[sampling] training.sampling.train_alpha/val_alpha not used: a single dataset has nothing '
                     'to balance (epoch_fraction and val_fraction still apply).')
    elif not sampling_on:
        logging.info('[sampling] training.sampling.enabled is false: one plain pass per epoch, whole val set.')
    shares = dataset_shares(train_sizes, alpha if balancing else 1.0)
    one_pass = balanced_pass(train_sizes, alpha if balancing else 1.0)
    n_per_epoch = (int(epoch_steps) * _cfg.training.batch_size if epoch_steps is not None
                   else max(1, int(round(epoch_fraction * one_pass))))
    train_sampler = val_sampler = None
    # Draws per dataset per epoch; with train_max_copy_pct, a dataset whose share would repeat its
    # windows more than allowed is cut to its cap, and the epoch shrinks by what it gave up.
    drawn = [sh * n_per_epoch for sh in shares]
    if max_copy_pct is not None:
        drawn = capped_draws(n_per_epoch, shares, train_sizes, max_copy_pct)
        if sum(drawn) < n_per_epoch:
            batch = _cfg.training.batch_size
            capped = ', '.join(f'{n} ({d} instead of {round(sh * n_per_epoch)})'
                               for n, d, sh in zip(train_names, drawn, shares) if d < round(sh * n_per_epoch))
            logging.warning(f'[epoch] train_max_copy_pct={max_copy_pct} drops {n_per_epoch - sum(drawn)} of the '
                            f'{n_per_epoch} draws per epoch: {capped}. An epoch is now {math.ceil(sum(drawn) / batch)} '
                            f'steps instead of {math.ceil(n_per_epoch / batch)}' +
                            (f' (epoch_steps={epoch_steps})' if epoch_steps is not None else '') +
                            ' -- evals come more often, and early-stopping patience (in epochs) covers fewer steps.')
        n_per_epoch = sum(drawn)
        train_sampler = PerDatasetDrawSampler(train_sizes, drawn, shuffle_generator or torch.Generator())
        if train_hole_copies:
            train_sampler = CopyNumberingSampler(train_sampler, sum(train_sizes))
    elif balancing:
        weights = torch.cat([torch.full((n,), float(n) ** (alpha - 1), dtype=torch.float64) for n in train_sizes])
        train_sampler = torch.utils.data.WeightedRandomSampler(weights, n_per_epoch, replacement=True,
                                                               generator=shuffle_generator or torch.Generator())
        if train_hole_copies:  # repeats of a window within an epoch get their own holes (see CopyNumberingSampler)
            train_sampler = CopyNumberingSampler(train_sampler, sum(train_sizes))
    elif n_per_epoch != sum(train_sizes):
        train_sampler = torch.utils.data.RandomSampler(combined_train_ds, replacement=False, num_samples=n_per_epoch,
                                                       generator=shuffle_generator or torch.Generator())
    per_ds = ', '.join(f'{n}: {size} windows, {100 * d / n_per_epoch:.1f}% of draws (each window ~{d / size:.2f}x/epoch)'
                       for n, size, d in zip(train_names, train_sizes, drawn))
    epoch_size = (f'epoch_steps {epoch_steps} x batch_size {_cfg.training.batch_size}' if epoch_steps is not None
                  else f'epoch_fraction {epoch_fraction} x one balanced pass ({one_pass})')
    if max_copy_pct is not None:
        epoch_size += f', minus the draws train_max_copy_pct={max_copy_pct} drops'
    logging.info(f'[epoch] {n_per_epoch} train windows per epoch = {epoch_size} (alpha={alpha if balancing else None}, '
                 f'train_hole_copies={train_hole_copies and balancing}, train_max_copy_pct={max_copy_pct}): {per_ds}')

    # Val: a fixed random subset per dataset (FixedSubsetSampler), val_fraction x one balanced pass
    # in total, split with the same shares as training (a dataset with fewer val windows than its
    # share uses all of them; the rest is not redistributed). Independent of epoch_fraction, so
    # runs that only differ in epoch length keep the exact same val set. null = the whole val set.
    # val_hole_copies: a dataset whose share asks for more windows than it has is read up to its
    # target -- its windows again, each copy with its own fixed holes (HoleCopiesDataset), the last
    # copy covering only the remainder -- instead of stopping at its available windows.
    val_sizes = [len(d) for d in val_datasets]
    val_balancing = val_alpha is not None and len(train_datasets) > 1
    val_shares = dataset_shares(train_sizes, val_alpha if val_balancing else 1.0)
    if val_fraction is not None or val_windows is not None:
        share_of = dict(zip(train_names, val_shares))
        val_budget = float(val_windows) if val_windows is not None else float(val_fraction) * one_pass
        val_counts = allocate_budget(val_budget, [share_of.get(n, 0.0) for n in val_names], val_sizes)
        val_scored = [round(val_budget * share_of.get(n, 0.0)) if val_hole_copies and size else c
                      for n, size, c in zip(val_names, val_sizes, val_counts)]
        val_sampler = FixedSubsetSampler(val_sizes, val_counts, seed=0 if _cfg.training.seed is None else _cfg.training.seed,
                                         scored=val_scored)
    else:
        val_counts = val_sizes
        val_scored = val_sizes
    val_copies = [math.ceil(sc / size) if size else 1 for sc, size in zip(val_scored, val_sizes)]
    per_ds = ', '.join(f'{n}: {c} of {size}' + (f' + {sc - c} again with new holes = {sc}' if sc > c else '')
                       for n, c, size, sc in zip(val_names, val_counts, val_sizes, val_scored))
    val_size = f'val_windows={val_windows}' if val_windows is not None else f'val_fraction={val_fraction}'
    logging.info(f'[val] {sum(val_scored)} val windows scored ({val_size}, '
                 f'val_alpha={val_alpha if val_balancing else None}, '
                 f'val_hole_copies={val_hole_copies}): {per_ds}')
    if sampling_on:
        # The same numbers as the [epoch] and [val] lines above, spreadsheet-ready: each dataset's
        # share of the train windows (before) and of the draws (after), in percent, and its val windows.
        total_windows = sum(train_sizes)
        val_of = {n: (size, c, k, sc) for n, size, c, k, sc in zip(val_names, val_sizes, val_counts, val_copies, val_scored)}
        rows = [{'dataset': n, 'train_windows': size,
                 'share_before_pct': 100 * size / total_windows, 'share_after_pct': 100 * d / n_per_epoch,
                 'change_x': (d / n_per_epoch) / (size / total_windows), 'drawn_per_epoch': round(d),
                 'each_window_seen_per_epoch_x': d / size,
                 'val_windows': val_of.get(n, (None,) * 4)[0], 'val_windows_used': val_of.get(n, (None,) * 4)[1],
                 'val_copies': val_of.get(n, (None,) * 4)[2], 'val_windows_scored': val_of.get(n, (None,) * 4)[3],
                 'val_share_pct': 100 * val_of[n][3] / sum(val_scored) if n in val_of and sum(val_scored) else None}
                for n, size, d in zip(train_names, train_sizes, drawn)]
        rows.append({'dataset': 'total', 'train_windows': total_windows, 'share_before_pct': 100,
                     'share_after_pct': 100, 'drawn_per_epoch': n_per_epoch, 'val_windows': sum(val_sizes),
                     'val_windows_used': sum(val_counts), 'val_windows_scored': sum(val_scored), 'val_share_pct': 100})
        pd.DataFrame(rows).to_csv(os.path.join(outputdir, 'sampling_shares.tsv'), sep='\t', index=False)

    train_loader = DataLoader(HoleCopiesDataset(combined_train_ds) if isinstance(train_sampler, CopyNumberingSampler)
                              else combined_train_ds, batch_size=_cfg.training.batch_size,
                              shuffle=train_sampler is None, sampler=train_sampler,
                              num_workers=_cfg.training.n_cpus, collate_fn=collate,
                              persistent_workers=persistent, pin_memory=pin,
                              generator=shuffle_generator if train_sampler is None else None)
    # With hole copies the loader reads through HoleCopiesDataset; combined_val_ds itself (whose
    # epoch set_dataset_epoch sets) is unchanged.
    val_loader = DataLoader(HoleCopiesDataset(combined_val_ds) if sum(val_scored) > sum(val_counts) else combined_val_ds,
                            batch_size=_cfg.training.batch_size, shuffle=False,
                            sampler=val_sampler,
                            num_workers=_cfg.training.n_cpus, collate_fn=collate,
                            persistent_workers=persistent, pin_memory=pin)
    return train_loader, val_loader


def apply_freeze_or_lora(model, _cfg, net_type, device):
    """network.freeze_time_attn, or chronos_disk's LoRA adapters (network.lora). Returns the
    model (peft-wrapped under LoRA) and LoRA's parameter breakdown for training_perfs.json (None without
    LoRA)."""
    freeze_requested = 'chronos_disk' in net_type and getattr(_cfg.network, 'freeze_time_attn', False)
    lora_cfg = getattr(_cfg.network, 'lora', None) if 'chronos_disk' in net_type else None
    lora_rank = lora_cfg.get('rank') if lora_cfg else None
    lora_info = None  # LoRA's parameter breakdown for training_perfs.json, set below when LoRA is on
    if freeze_requested and lora_rank:
        raise ValueError(
            "network.freeze_time_attn and network.lora.rank are both set -- pick one. peft's "
            "get_peft_model already freezes every parameter that isn't a LoRA target or listed "
            "in train_head, so combining the two is redundant, not additive."
        )
    if freeze_requested:
        apply_freeze(model, net_type)
    elif lora_rank:
        # peft attaches directly to AlternSTTransformer with no custom wrapper -- verified against
        # the real module tree, not assumed: TimeSelfAttention/GroupSelfAttention's self_attention
        # submodule matches Chronos-2's own naming, so this mirrors chronos-forecasting's own
        # Chronos2Pipeline.fit(finetune_mode="lora") default config (same r/alpha convention, same
        # q/k/v/o target names). Call this AFTER checkpoint loading (Step 1, above) so LoRA wraps
        # already-pretrained weights -- resuming a checkpoint that is ITSELF LoRA-wrapped isn't
        # handled (see conf/network/chronos_disk.yaml's lora docstring).
        from peft import LoraConfig, get_peft_model
        target_prefixes = {'time_attn': 'time_attn.self_attention.', 'group_attn': 'group_attn.self_attention.'}
        target_modules = []
        for t in lora_cfg.get('targets', ['time_attn', 'group_attn']):
            if t in target_prefixes:
                target_modules += [f'{target_prefixes[t]}{p}' for p in ('q', 'k', 'v', 'o')]
            elif t == 'ffn':
                target_modules += ['ffn.linear1', 'ffn.linear2']
            else:
                raise ValueError(f"network.lora.targets entries must be in ['time_attn', 'group_attn', 'ffn'], got {t!r}")
        lora_alpha = lora_cfg.get('alpha') or 2 * lora_rank
        # network.lora.train_head: true = in_proj and out_proj fully trained, false = both frozen, or a
        # list of the ones to train (e.g. [out_proj]: a frozen in_proj lets the backward stop above it).
        train_head = lora_cfg.get('train_head', True)
        if isinstance(train_head, bool):
            modules_to_save = ['in_proj', 'out_proj'] if train_head else None
        else:
            modules_to_save = [str(m) for m in train_head] or None
            unknown = set(modules_to_save or []) - {'in_proj', 'out_proj'}
            if unknown:
                raise ValueError(f"network.lora.train_head must be true, false or a subset of "
                                 f"[in_proj, out_proj], got {list(train_head)}")
        # network.lora.layers: which blocks (self.blocks[i]) get adapters; the others stay fully frozen.
        # null = every block. Not peft's layers_to_transform: its layer regex needs a parent module
        # before the layer list ('model.layers.2'), and 'blocks' sits at this model's root, so it
        # matches nothing. A regex target_modules (peft full-matches it against each module name)
        # selects the same modules: blocks.<i>.<target> for the chosen i only.
        lora_layers = lora_cfg.get('layers', None)
        peft_targets = target_modules
        if lora_layers is not None:
            lora_layers = [int(i) for i in lora_layers]
            n_blocks = len(model.blocks)
            if not lora_layers or any(i < 0 or i >= n_blocks for i in lora_layers):
                raise ValueError(f'network.lora.layers must be block indices in [0, {n_blocks - 1}], got {lora_layers}')
            peft_targets = (r'blocks\.(' + '|'.join(map(str, lora_layers)) + r')\.('
                              + '|'.join(re.escape(t) for t in target_modules) + ')')
        peft_config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=peft_targets,
                                  modules_to_save=modules_to_save)
        model = get_peft_model(model, peft_config).to(device)  # LoRA params are created off-device by default
        n_total = sum(p.numel() for p in model.parameters())
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f'[LoRA] rank={lora_rank} alpha={lora_alpha} targets={target_modules + (modules_to_save or [])} '
                     f'layers={lora_layers if lora_layers is not None else "all"}: '
                     f'trainable={n_trainable:,}/{n_total:,} ({n_trainable / n_total:.1%})')
        # The trainable parameters split by peft's own naming: lora_A/lora_B are the adapters,
        # modules_to_save.* the fully trained head copies. (training_perfs' n_params_total is
        # counted before this wrap: the base model's size, which merging the adapters keeps.)
        lora_info = {
            'rank': lora_rank, 'alpha': lora_alpha, 'targets': target_modules,
            'layers': lora_layers if lora_layers is not None else list(range(len(model.base_model.model.blocks))),
            'train_head': modules_to_save or [],
            'n_params_adapters': sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n),
            'n_params_head': sum(p.numel() for n, p in model.named_parameters() if 'modules_to_save' in n),
        }
    return model, lora_info


def write_model_params(model, _cfg, net_type, outputdir, total_params):
    """Logs the parameter count per part of the model and writes it to outputdir/model_params.json."""
    if 'chronos_disk' in net_type:
        time_params  = sum(p.numel() for block in model.blocks for p in block.time_attn.parameters())
        space_params = sum(p.numel() for block in model.blocks if hasattr(block, 'group_attn') for p in block.group_attn.parameters())
        ffn_params   = sum(p.numel() for block in model.blocks for p in block.ffn.parameters())
        embed_params = sum(p.numel() for p in model.input_embedding.parameters())
        if hasattr(model, 'time_emb'):
            embed_params += sum(p.numel() for p in model.time_emb.parameters())
        norm_params  = sum(p.numel() for p in model.final_norm.parameters()) if hasattr(model, 'final_norm') else 0
        out_params   = sum(p.numel() for p in model.output_head.parameters())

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
    if 'Params_Time_Attn' in param_stats:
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


def build_scheduler(_cfg, optimizer, steps_per_epoch):
    """training.model_scheduler's LR scheduler, stepped once per epoch (also by main_fillmissing_trainer.py,
    through trainer_integration.EpochStepScheduler)."""
    lambda1 = lambda ith_epoch: (
        _cfg.training.model_scheduler.rate ** (ith_epoch // _cfg.training.model_scheduler.steps_epoch)
    )
    if _cfg.training.model_scheduler.type == 'lambdalr':
        model_scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda1)
    elif _cfg.training.model_scheduler.type == 'linear':
        # Linear decay from learning_rate to 0 over this launch's epochs, no warmup -- what
        # Chronos-2's Chronos2Pipeline.fit() uses for fine-tuning (lr_scheduler_type="linear").
        # Stepped once per epoch, like lambdalr; the epoch count is the training loop's below.
        decay_epochs = (math.ceil(int(_cfg.training.num_steps) / steps_per_epoch)
                        if _cfg.training.get('num_steps', None) is not None else int(_cfg.training.epochs))
        model_scheduler = optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda e: max(0.0, 1.0 - e / decay_epochs))
    elif _cfg.training.model_scheduler.type == 'transformer':
        total_steps  = int(_cfg.training.num_steps) if _cfg.training.get('num_steps', None) is not None \
            else int(_cfg.training.epochs * steps_per_epoch)
        warmup_steps = int(total_steps / 10)
        model_scheduler = TransformerLRScheduler(
            optimizer, init_lr=1e-4, peak_lr=_cfg.training.learning_rate,
            final_lr=1e-6, final_lr_scale=0.05,
            warmup_steps=warmup_steps, decay_steps=total_steps - warmup_steps
        )
    else:
        raise NotImplementedError(f'Unknown training.model_scheduler.type: {_cfg.training.model_scheduler.type!r}')
    return model_scheduler


@hydra.main(version_base=None, config_path="conf", config_name="conf_missing")
def my_app(_cfg: DictConfig) -> None:
    """Hydra entry point: one training run (from scratch, resumed, or a transfer with training.load) in the
    Hydra run directory. See the module docstring."""
    if _cfg.training.seed is not None:
        torch.manual_seed(_cfg.training.seed)
        random.seed(0)
        np.random.seed(0)

    outputdir = os.getcwd()
    basedir = hydra.utils.get_original_cwd()

    # hydra.run.dir is templated only on (network.type, dataset.alias, training.epochs), so two
    # launches agreeing on those three share a directory and trample each other. Refuse the second.
    _run_lock = _acquire_run_dir_lock(outputdir)
    _refuse_finished_run_dir(_cfg, outputdir, basedir)

    # Disable PyTorch anomaly detection for better performance, since we are not debugging gradients here
    torch.autograd.set_detect_anomaly(False)
    
    """ LOGGING AND PATHS """
    drop_unused_quantile_levels(_cfg)
    logging.info(f'basedir: {basedir}')
    logging.info(f'{_cfg}')

    net_type = _cfg.network.type.lower()
    print_every = _cfg.training.get('print_every', 1)

    # set up TensorBoard logging
    log_dir = os.path.join(outputdir, 'tensorboard')
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    # Loss values of different objectives (l1 / l2 / quantile / mu_sigma) are not on one scale, so
    # the loss tags carry the objective's name and TensorBoard never overlays two of them. RMSE tags
    # stay shared: RMSE is computed the same way whatever loss trained the model.
    loss_tb = f'Loss_{loss_tag(_cfg)}'

    # training.comparison: resolved (and the same-val-set check asked, if needed) before any slow
    # dataset loading, so a Y/n prompt doesn't leave a background job hanging for minutes.
    comparison_reference = run_comparison.resolve_reference(_cfg, basedir, outputdir)
    reached_targets = run_comparison.reached_reference_targets(_cfg, comparison_reference)

    """ DATA """
    dataset_group, group_attn_mode = resolve_dataset_group(_cfg, net_type)
    primary_dataset_name = dataset_group[0]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info("Device: {}".format(device))
    enable_tf32(_cfg, device)

    (dataset_constants, skeleton_file_path, is_multi_skeleton, train_datasets, val_datasets,
     train_names, val_names, group_max_divider) = load_group_datasets(
        _cfg, basedir, outputdir, dataset_group, group_attn_mode, net_type)

    # A checkpoint loaded to continue or fine-tune training pins the channel width (group_max_divider,
    # from load_group_datasets) too: its in_proj /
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

    # Combine datasets if multiple folders were provided 
    combined_train_ds = torch.utils.data.ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    combined_val_ds = torch.utils.data.ConcatDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]

    # Use the custom collate function ONLY for Chronos
    collate = functools.partial(chronos_collate_fn, max_divider=group_max_divider) if 'chronos_disk' in net_type else None

    train_loader, val_loader = build_loaders(_cfg, outputdir, train_datasets, val_datasets, train_names, val_names,
                                             combined_train_ds, combined_val_ds, collate)
    
    # SANITY CHECK: Log average missingness in training data with detailed tables
    # (skipped when windows do not all have the same keypoints: several skeletons, or drop_keypoints)
    if _cfg.training.get('do_sanity_check', True) and not is_multi_skeleton \
            and not _cfg.feed_data.transforms.get('drop_keypoints', 0):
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
    
    # training.fixed_val keeps the val dataset at epoch 0 (see the epoch loop) -- which only pins
    # its holes down if add_missing is seeded; unseeded, every eval draws fresh random holes.
    fixed_val = _cfg.training.get('fixed_val', True)
    if fixed_val and _cfg.feed_data.transforms.add_missing.get('seed', None) is None:
        logging.warning('feed_data.transforms.add_missing.seed is null: eval holes are redrawn at random '
                        'every epoch, so eval-RMSE curves are not comparable point to point.')

    """ MODEL INITIALIZATION """
    logging.info('Initializing prediction model...')
    model = construct_NN_model(_cfg, dataset_constants, skeleton_file_path, device, model_divider=group_max_divider)

    total_params = sum(p.numel() for p in model.parameters())
    write_model_params(model, _cfg, net_type, outputdir, total_params)


    # ── loss criterion (no optimizer dependency) ──────────────────────────────
    if _cfg.training.loss.type == 'l1':
        criterion_seq = nn.L1Loss(reduction='none')
    elif _cfg.training.loss.type == 'l2':
        criterion_seq = nn.MSELoss(reduction='none')
    elif _cfg.training.loss.type == 'quantile':
        # Only chronos_disk's AlternSTTransformer builds a quantile output head (see its
        # __init__) and only _loss knows how to compute pinball loss from it -- every
        # other backbone would silently fall through to a criterion_seq that is never actually
        # used for anything meaningful. Fail here, at startup, rather than however deep into
        # training the first mismatched loss call would surface it.
        if 'chronos_disk' not in net_type:
            raise NotImplementedError(
                f'[ERROR][MAIN_FILLMISSING] training.loss.type="quantile" is only implemented '
                f'for network.type="chronos_disk". Given network.type: {_cfg.network.type}'
            )
        criterion_seq = None
    else:
        raise NotImplementedError(
            f'[ERROR][MAIN_FILLMISSING] Loss type should be "l1", "l2", or "quantile". '
            f'Given: {_cfg.training.loss.type}'
        )

    start = time.time()
    past_val_rmse = np.inf
    start_epoch = 1

    # Real FlopCounterMode measurement, retaken every training.flop_remeasure_every_n_steps
    # steps (not just once) -- see that config key for why: group attention's O(N^2) cost in
    # the batch's flattened keypoint-row count N means a single stale measurement, linearly
    # scaled for the rest of the run, drifts as N varies batch to batch. Between
    # re-measurements, total_training_flops_accum still interpolates via linear scaling from
    # the MOST RECENT real measurement (not the very first), so it self-corrects periodically
    # instead of compounding drift for the whole run.
    # data_with_holes's dim 0 is NOT training.batch_size -- chronos_collate_fn (dataset_utils.py)
    # flattens each of the batch_size samples' keypoints into separate rows first
    # (x = s['X'].permute(1, 0, 2), one (K_i, T, C) block per sample, all concatenated on dim 0),
    # so this is sum(K_i) across the batch's samples -- and since different skeleton configs have
    # different keypoint counts, that total genuinely varies batch to batch depending on which
    # configs' samples happened to land together, not just on the last batch of an epoch.
    flops_per_step = None
    flops_measured_n_rows = None
    total_steps_run = 0
    total_training_flops_accum = 0.0
    # Only worth paying for on a multi-skeleton run (is_multi_skeleton: the data holds >= 2
    # distinct skeletons, see above): that's the only case where a batch's flattened keypoint-row count N
    # can actually differ between batches (mixed skeletons landing together differently), which
    # is what the O(N^2) group-attention drift this guards against depends on. A single-skeleton
    # run's N is exactly batch_size * N_keypoints on every single batch -- constant, so
    # re-measuring would just repeat the same number forever and add nothing but log noise.
    flop_remeasure_every_n_steps = _cfg.training.get('flop_remeasure_every_n_steps', None) if is_multi_skeleton else None
    # Real (not interpolated) per-measurement values, collected across the whole run, for the
    # three averages reported at the end:
    #   - flops_per_step_measurements: raw FLOPs of each real measurement -> "iteration average"
    #     (mean FLOPs per training step actually measured).
    #   - flops_per_sample_measurements: each of those, normalized by that step's own sample
    #     count (group_ids.max()+1 for chronos_disk, else training.batch_size) -> "batch
    #     average" (mean FLOPs per training.batch_size sample, independent of how many
    #     flattened rows that happened to be).
    flops_per_step_measurements = []
    flops_per_sample_measurements = []
    # One entry per completed epoch: the FLOPs actually accumulated (total_training_flops_accum's
    # own delta) during that epoch -- unlike the two lists above, this isn't real-measurement
    # values but epoch totals (interpolated between measurements same as total_training_flops_accum
    # itself), collected so flops_per_epoch_avg has a std alongside its mean.
    flops_per_epoch_totals = []
    _epoch_flops_start = 0.0

    # Only the current best checkpoint is kept (each improvement deletes the previous one), so a
    # long run leaves no trace of how the model improved over time. Every Nth new-best event --
    # not every Nth wall-clock epoch -- that checkpoint is therefore ALSO saved to a
    # model_milestone_epoch* file, giving a trail of "every Nth improvement" that is never
    # deleted (see conf_missing.yaml). 0 or null disables milestones.
    keep_every_n_best_epochs = _cfg.training.get('keep_every_n_best_epochs', 10)
    # training.save_at_epochs: also keep the model at these epochs of THIS run (counted from 1 at the run's first epoch,
    # also when it continues from a checkpoint), as model_at_runepoch<n>_epoch<N>, never deleted -- comparable
    # checkpoints across runs (short-run protocol). null / [] = off.
    save_at_epochs = set(int(e) for e in (_cfg.training.get('save_at_epochs', None) or []))
    n_best_epochs_seen = 0

    # min_delta-based checkpoint selection (see conf_missing.yaml training.early_stopping for
    # the knobs) -- the standard Keras/Lightning EarlyStopping recipe: compare the raw eval
    # RMSE directly against the best value seen so far, requiring an improvement of at least
    # min_delta to count and reset patience. This always runs and drives is_new_best /
    # model_epoch* selection; early_stopping.enabled only gates whether hitting `patience`
    # actually stops training.
    #
    # Compared on ave_rmse_eval, not ave_loss_eval -- min_delta needs to mean the same thing
    # regardless of what loss trained the model. Loss magnitudes aren't comparable across loss
    # types (e.g. l1's mean absolute error vs quantile's pinball loss have different scales), so
    # a fixed min_delta in loss units would set a different relative improvement bar for each.
    es_cfg = _cfg.training.get('early_stopping', None) or {}
    es_enabled = bool(es_cfg.get('enabled', False))
    es_patience = es_cfg.get('patience', 10)
    # patience_steps: the same patience counted in optimizer steps, replacing patience when set --
    # independent of the epoch size (epoch_steps, dataset size, train_max_copy_pct). Still checked
    # at evals, so training stops at the first eval at least patience_steps after the best one.
    es_patience_steps = es_cfg.get('patience_steps', None)
    es_min_delta = es_cfg.get('min_delta', 0.0)
    if es_enabled:
        steps_per_epoch = len(train_loader)
        logging.info(f'[EARLY STOPPING] patience ' +
                     (f'{int(es_patience_steps):,} steps (~{math.ceil(int(es_patience_steps) / steps_per_epoch)} '
                      f'eval-epochs at {steps_per_epoch:,} steps/epoch)' if es_patience_steps is not None else
                      f'{es_patience} eval-epochs (~{es_patience * steps_per_epoch:,} steps at {steps_per_epoch:,} '
                      f'steps/epoch)') + f', min_delta {es_min_delta}')
    best_val_rmse = np.inf
    best_epoch = None
    epochs_since_improvement = 0
    steps_at_best = 0  # total_steps_run (this launch) at the last new best; a resume counts from its start
    stop_training = False

    # ── Step 1: load model weights only, before optimizer exists ─────────────
    loaded_print_every = 1
    # Loading a checkpoint of ANOTHER run is a transfer: pre_training (that run's record up to the
    # loaded checkpoint) becomes training_perfs.json's 'pre_training', and this run's own epochs go
    # to 'transfer'. Loading one of THIS run (training.load = its own directory) is a resume: the
    # run goes on, so own_earlier (the run's own training up to the loaded epoch -- its
    # 'total_training', or its 'transfer' for a transfer run) is continued rather than
    # overwritten, and so is the best checkpoint so far. See DISK/utils/training_perfs.py.
    resuming = False
    pre_training = None
    own_earlier = None

    # checkpoint_to_load was resolved above (the same file the channel width was read from)
    if checkpoint_to_load is not None:
        logging.info(f'Loading model weights from {os.path.basename(checkpoint_to_load)}')
        start_epoch, loaded_print_every = load_checkpoint(
            model, None, checkpoint_to_load,
            device, scheduler=None, cfg=_cfg, channel_widen=channel_widen
        )
        source_dir = os.path.dirname(checkpoint_to_load)
        record = perfs_record.record_until(source_dir, start_epoch)
        resuming = os.path.realpath(source_dir) == os.path.realpath(outputdir)
        if resuming:
            if record is None:
                logging.warning(f'[RESUME] {outputdir} has no usable {perfs_record.FILENAME} record: its '
                                f'steps/FLOPs before epoch {start_epoch + 1} are unknown, so the run\'s '
                                f'total_steps_run/total_training_flops will be written as null.')
            elif 'transfer' in record:  # a resumed transfer run stays one
                pre_training, own_earlier = record['pre_training'], record['transfer']
            else:
                own_earlier = record['total_training']
            # The loaded checkpoint is this run's best so far: without this, the first eval after
            # the resume would always count as a new best and delete it.
            best_ckpt = torch.load(checkpoint_to_load, map_location='cpu')
            if 'ave_rmse_eval' in best_ckpt:
                best_val_rmse, best_epoch = float(best_ckpt['ave_rmse_eval']), start_epoch
        elif record is not None:
            pre_training = {'checkpoint': checkpoint_to_load, **record['total_training']}
        else:
            logging.warning(f'[TRANSFER] {source_dir} has no usable {perfs_record.FILENAME} record: '
                            f'the steps/FLOPs of its training up to epoch {start_epoch} are unknown.')
            pre_training = {'checkpoint': checkpoint_to_load, 'final_epoch': start_epoch,
                            'total_steps_run': None, 'total_training_flops': None}
        start_epoch += 1
    elif _cfg.training.load:
        logging.warning(f'training.load is set but no model_epoch* checkpoint was found in {_cfg.training.load}')
    # training.comparison.save_reached: the targets already reached (a resume keeps its earlier ones).
    reached_reference = list((own_earlier or {}).get('reached_reference', []))
            

    # ── Step 2: re-apply freeze (load_checkpoint restores requires_grad) ─────
    model, lora_info = apply_freeze_or_lora(model, _cfg, net_type, device)

    # ── Step 3: build optimizer against correct requires_grad flags ───────────
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=_cfg.training.learning_rate
    )
    # After freeze (Step 2), not at model construction -- freeze_time_attn changes which
    # params require_grad, and this needs to reflect the final state for training_perfs.json.
    n_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ── Step 4: build scheduler (needs optimizer) ─────────────────────────────
    model_scheduler = build_scheduler(_cfg, optimizer, len(train_loader))

    # ─ Step 5: load optimizer and scheduler state if possible, with handling for freeze changes ─────
    if _cfg.training.load:
        for item in os.listdir(os.path.join(basedir, _cfg.training.load)):
            if item.startswith('model_epoch') and not item.endswith('txt'):
                checkpoint_path = os.path.join(basedir, _cfg.training.load, item)
                ckpt = torch.load(checkpoint_path, map_location=device)

                want_optimizer = _cfg.training.get('load_optimizer', True)

                if 'chronos_disk' in net_type:
                    saved_freeze = ckpt.get('freeze_time_attn', False)
                    current_freeze = getattr(_cfg.network, 'freeze_time_attn', False)
                    freeze_key_name = 'freeze_time_attn'
                else:
                    saved_freeze = current_freeze = False
                    freeze_key_name = None

                if current_freeze:
                    # frozen time-attn transfer: the optimizer's param set differs from the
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
    if _cfg.training.load:
        load_dir = os.path.join(basedir, _cfg.training.load)
        for item in sorted(os.listdir(load_dir)):
            if item.startswith('training_losses') and item.endswith('.txt'):
                with open(os.path.join(load_dir, item), 'r') as f:
                    pending_history[item] = f.readlines()[:(start_epoch - 1) // loaded_print_every]

    def _write_report_row(ds_key, new_row):
        fname = _report_filename(ds_key, dataset_group)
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

    # training.num_steps: a fixed budget of optimizer steps for this run, as Chronos-2 trains
    # (fit(num_steps)): it replaces training.epochs, the last epoch stops at the budget, and the best
    # checkpoint is still picked on the eval RMSE. Early stopping stays independent (off for runs
    # that must all train exactly the same number of steps).
    num_steps = _cfg.training.get('num_steps', None)
    try:
        loader_steps = len(train_loader)
    except TypeError:
        loader_steps = None
    if num_steps is not None and loader_steps:
        n_epochs = math.ceil(int(num_steps) / loader_steps)
        logging.info(f'[num_steps] {num_steps} steps = {n_epochs} epochs of {loader_steps} steps'
                     + (f' (the last one {int(num_steps) - (n_epochs - 1) * loader_steps} steps)'
                        if int(num_steps) % loader_steps else '') + ', replacing training.epochs')
    else:
        n_epochs = _cfg.training.epochs
        if num_steps is not None:
            logging.warning('[num_steps] the train loader has no length: training.num_steps ignored, '
                            'training.epochs used instead.')
            num_steps = None
    for ith_epoch in range(start_epoch, start_epoch + n_epochs):
        # Phase-epoch: 0 at the first epoch of *this* run, whether that's epoch 1 of a
        # from-scratch run or the first epoch after a checkpoint load. Seeded transforms key on
        # this instead of ith_epoch so a fine-tune resumed at, say, epoch 827 draws the same
        # holes/order at its phase-epoch 0 as a from-scratch run draws at its own epoch 1 --
        # the two are only comparable if compared this way, not at matching absolute epochs.
        set_dataset_epoch(combined_train_ds, ith_epoch - start_epoch)
        # training.fixed_val: combined_val_ds stays at epoch 0 -- its holes are a function of
        # (seed, epoch, index), so every eval scores the exact same windows with the exact same
        # holes, and eval-RMSE differences between epochs, and between runs sharing the same val
        # set and seeds, reflect the model only. Otherwise val holes are redrawn every epoch.
        if not fixed_val:
            set_dataset_epoch(combined_val_ds, ith_epoch - start_epoch)
        _epoch_flops_start = total_training_flops_accum

        ave_loss_per_kp_train = None
        ave_rmse_per_kp_train = None
        ave_loss_train = 0
        ave_rmse_train = 0
        grad_norms = []  # each step's gradient norm before clipping, logged with the epoch's stats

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
            if 'location' in data_dict:
                extra_kwargs['location'] = data_dict['location'].to(device)
            if 'frame_rate' in data_dict:
                extra_kwargs['frame_rate'] = data_dict['frame_rate'].to(device)
            if 'target_mask' in data_dict:   # feed_data.time_aug.real_gaps: no loss where the ground truth is missing
                extra_kwargs['target_mask'] = data_dict['target_mask'].to(device)
            # ADD THIS LINE:
            if 'batch_kp_names' in data_dict:
                extra_kwargs['batch_kp_names'] = data_dict['batch_kp_names']
            if 'batch_dataset_names' in data_dict:
                extra_kwargs['batch_dataset_names'] = data_dict['batch_dataset_names']

            # flops_per_step is (re-)measured on step 1 and then every flop_remeasure_every_n_steps
            # steps -- every other step reuses the most recent measurement unmeasured (nullcontext).
            _measuring_flops = flops_per_step is None or (
                flop_remeasure_every_n_steps and total_steps_run % flop_remeasure_every_n_steps == 0
            )
            _flop_ctx = FlopCounterMode(display=False) if _measuring_flops else contextlib.nullcontext()
            with _flop_ctx:
                de_out, _, total_loss, loss_original, list_rmse,loss_per_kp, rmse_per_kp = feed_forward(data_with_holes,
                                                                               mask_holes, group_max_divider,
                                                                               model, _cfg, data_full=data_full,
                                                                               criterion_seq=criterion_seq,
                                                                               **extra_kwargs)
                total_loss.backward()
            if _measuring_flops:
                flops_per_step = _flop_ctx.get_total_flops()
                flops_measured_n_rows = data_with_holes.shape[0]
                # chronos_disk's batch dim is flattened keypoint-rows, not training.batch_size
                # samples (see the comment above these variables' init) -- group_ids tells us
                # how many actual samples that really was; every other backbone's rows already
                # are its samples 1:1.
                n_samples_this_step = (
                    int(extra_kwargs['group_ids'].max().item()) + 1
                    if 'group_ids' in extra_kwargs else _cfg.training.batch_size
                )
                flops_per_step_measurements.append(flops_per_step)
                flops_per_sample_measurements.append(flops_per_step / n_samples_this_step)
                # Tagged with the step/epoch this specific re-measurement was taken at -- over a
                # long run this line repeats every flop_remeasure_every_n_steps steps, and
                # without that tag each occurrence reads as an identical, redundant-looking
                # repeat rather than a distinct data point in the run's timeline.
                logging.info(f'[FLOP remeasure @ step {total_steps_run}, epoch {ith_epoch}] '
                             f'{flops_per_step:,} FLOPs/step (forward+backward, '
                             f'{flops_measured_n_rows} flattened keypoint-rows across {n_samples_this_step} samples)')
            total_steps_run += 1
            total_training_flops_accum += flops_per_step * (data_with_holes.shape[0] / flops_measured_n_rows)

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

            grad_norms.append(clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                _cfg.training.get('max_grad_norm', 25), norm_type=2
            ))
            spike_factor = _cfg.training.get('log_grad_spikes', None)
            if spike_factor and len(grad_norms) > 50:
                recent = torch.stack(grad_norms[-200:]).median()
                if grad_norms[-1] > spike_factor * recent:
                    logging.info(f'[grad spike] epoch {ith_epoch} step {step}: norm {grad_norms[-1].item():.1f} '
                                 f'(recent median {recent.item():.1f}) -- '
                                 + describe_batch(data_full, extra_kwargs.get('attention_mask'),
                                                  extra_kwargs['group_ids'], extra_kwargs.get('batch_dataset_names')))
                elif step % 500 == 0:  # a normal batch, for comparison
                    logging.info(f'[grad normal] epoch {ith_epoch} step {step}: norm {grad_norms[-1].item():.1f} -- '
                                 + describe_batch(data_full, extra_kwargs.get('attention_mask'),
                                                  extra_kwargs['group_ids'], extra_kwargs.get('batch_dataset_names')))
            optimizer.step()
            steps_this_epoch = step + 1
            # Full parameter-tensor NaN scan is expensive (one kernel launch per tensor + a
            # GPU sync to evaluate); only every 100 steps (matching the logging cadence below)
            # instead of every step, since this is a safety net, not something that needs to
            # catch a problem on the exact step it happens.
            if step % 100 == 0:
                if torch.stack([torch.isnan(p).any() for p in model.parameters()]).any():
                    raise ValueError('[ERROR][MAIN_FILLMISSING][main train loop] Nans in the model weights after optimizer '
                                     'step')
                logging.info(f"Epoch {ith_epoch} | Step {step}/{steps_per_epoch} | Batch Loss: {total_loss.item():.4f}")
            if num_steps is not None and total_steps_run >= int(num_steps):
                break

        flops_per_epoch_totals.append(total_training_flops_accum - _epoch_flops_start)

        model_scheduler.step()
        # the steps actually run: steps_per_epoch, except a last epoch cut by training.num_steps
        ave_loss_train /= steps_this_epoch
        ave_rmse_train /= steps_this_epoch
        
        if isinstance(ave_loss_per_kp_train, dict):
            ave_loss_per_kp_train = {k: sum(v)/len(v) for k, v in ave_loss_per_kp_train.items()}
            ave_rmse_per_kp_train = {k: sum(v)/len(v) for k, v in ave_rmse_per_kp_train.items()}
        else:
            ave_loss_per_kp_train /= steps_this_epoch
            ave_rmse_per_kp_train /= steps_this_epoch

        logging.info(f"Finished training Epoch {ith_epoch}. Running validation and saving model...")

        ### EVALUATION
        if ith_epoch % print_every == 0 and ith_epoch != start_epoch:
            with torch.no_grad():
                ave_loss_eval, ave_rmse_eval, _, ave_loss_per_kp, ave_rmse_per_kp = compute_loss(
                    model, val_loader, group_max_divider, criterion_seq, _cfg, device
                )

                logging.info(f'Epoch {ith_epoch:>3}: TrainLoss {ave_loss_train:.6f} EvalLoss {ave_loss_eval:.6f} ')
                logging.info(f'{"":>11}TrainRMSE {ave_rmse_train:.6f} EvalRMSE {ave_rmse_eval:.6f} ')
                if grad_norms:
                    norms = torch.stack(grad_norms).float().cpu()
                    logging.info(f'{"":>11}GradNorm before clipping: median {norms.median():.3f} max {norms.max():.3f} '
                                 f'(clipped at {_cfg.training.get("max_grad_norm", 25)} in '
                                 f'{(norms > _cfg.training.get("max_grad_norm", 25)).float().mean() * 100:.1f}% of steps)')
                logging.info(f'{"":>11}Time since beginning: {timeSince(start, (ith_epoch - start_epoch) / n_epochs)} '
                             f'-- Completed: {(ith_epoch - start_epoch) / n_epochs * 100:.1f}% \n')

                # min_delta-based checkpoint selection: the "is this the best checkpoint"
                # criterion, unconditionally. This always runs; early_stopping.enabled only
                # gates whether patience actually stops training. Compared on ave_rmse_eval, not
                # ave_loss_eval -- see the comment where es_min_delta is read, above.
                if ave_rmse_eval < best_val_rmse - es_min_delta:
                    best_val_rmse = ave_rmse_eval
                    best_epoch = ith_epoch
                    epochs_since_improvement = 0
                    steps_at_best = total_steps_run
                    is_new_best = True
                else:
                    epochs_since_improvement += 1
                    is_new_best = False
                logging.info(f'{"":>11}EvalRMSE {ave_rmse_eval:.6f} '
                             f'(best {best_val_rmse:.6f} @ epoch {best_epoch}, '
                             f'{epochs_since_improvement} eval-epochs / {total_steps_run - steps_at_best} steps '
                             f'since improvement)')
                patience_left = (total_steps_run - steps_at_best < int(es_patience_steps)
                                 if es_patience_steps is not None else epochs_since_improvement < es_patience)
                if es_enabled and not patience_left:
                    patience_text = (f'{int(es_patience_steps):,} steps' if es_patience_steps is not None
                                     else f'{es_patience} eval-epochs')
                    logging.info(f'[EARLY STOPPING] Eval RMSE has not improved by at least '
                                 f'min_delta for {patience_text} (best={best_val_rmse:.6f} '
                                 f'@ epoch {best_epoch}). Stopping at epoch {ith_epoch}.')
                    stop_training = True

                # Format per-keypoint loss and RMSE as space-separated values
                if isinstance(ave_loss_per_kp, dict):
                    # Keys are (dataset_origin, keypoint_name) tuples (see _loss/
                    # _rmse) -- this branch fires for every chronos_disk run, not just
                    # multi-skeleton ones (apply_model dispatches on cfg.network.type alone).
                    # Write one row to one file PER dataset, each keeping its own keypoint
                    # columns, instead of only ever persisting the first dataset in
                    # dataset.group and discarding the rest (TensorBoard still gets every
                    # dataset's numbers too, via the per-kp scalars logged below).
                    # Union of both dicts, not just eval's -- a config can have train samples but
                    # zero val samples (or vice versa; see _check_config_coverage), and eval-only
                    # here would silently drop that config's per-epoch numbers on the floor (never
                    # written to file or TensorBoard) even though they were genuinely computed.
                    ds_names = sorted({ds for ds, kp in ave_loss_per_kp.keys()} |
                                       {ds for ds, kp in ave_loss_per_kp_train.keys()})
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
                                # Same union as ds_names above -- a train-only ds has no entries
                                # in ave_loss_per_kp, so sourcing columns from that dict alone
                                # would leave kps empty and silently blank out its train numbers.
                                report_columns[ds] = sorted(
                                    {kp for (d, kp) in ave_loss_per_kp.keys() if d == ds} |
                                    {kp for (d, kp) in ave_loss_per_kp_train.keys() if d == ds}
                                )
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
                writer.add_scalar(f'{loss_tb}/train', ave_loss_train, global_step=ith_epoch)
                writer.add_scalar(f'{loss_tb}/eval', ave_loss_eval, global_step=ith_epoch)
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
                        # dataset keeps the plain "<kp>" tag, instead of every chronos_disk
                        # user's tag names changing.
                        for (ds_name, kp_name), kp_loss in ave_loss_per_kp.items():
                            tag = kp_name if single_dataset else f'{ds_name}/{kp_name}'
                            writer.add_scalar(f'{loss_tb}_per_kp_eval/{tag}', kp_loss, global_step=ith_epoch)
                        for (ds_name, kp_name), kp_rmse in ave_rmse_per_kp.items():
                            tag = kp_name if single_dataset else f'{ds_name}/{kp_name}'
                            writer.add_scalar(f'RMSE_per_kp_eval/{tag}', kp_rmse, global_step=ith_epoch)
                    elif not is_multi_skeleton:
                        for kp_idx, kp_loss in enumerate(ave_loss_per_kp.cpu().numpy()):
                            kp_name = dataset_constants.KEYPOINTS[kp_idx]
                            writer.add_scalar(f'{loss_tb}_per_kp_eval/{kp_name}', kp_loss, global_step=ith_epoch)
                        for kp_idx, kp_rmse in enumerate(ave_rmse_per_kp.cpu().numpy()):
                            kp_name = dataset_constants.KEYPOINTS[kp_idx]
                            writer.add_scalar(f'RMSE_per_kp_eval/{kp_name}', kp_rmse, global_step=ith_epoch)

                # past_val_rmse tracks the raw best RMSE regardless of is_new_best (used as this
                # function's return value); is_new_best itself -- which drives the checkpoint save
                # below -- always comes from the min_delta comparison above, so a lucky
                # single-epoch RMSE dip can't win the checkpoint slot on its own.
                if ave_rmse_eval < past_val_rmse:
                    past_val_rmse = ave_rmse_eval

                if is_new_best:
                    n_best_epochs_seen += 1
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
                                  'print_every': print_every,
                                  'best_epoch': best_epoch}
                    save_checkpoint(model, ith_epoch, optimizer, value_dict, path_model, scheduler=model_scheduler)

                    # Milestones are on their own every-Nth-new-best clock (not every-Nth
                    # wall-clock epoch) -- a trail of "every Nth improvement", saved directly
                    # (not copied from path_model, which the block above may have just deleted
                    # the previous new-best checkpoint file for) so this file survives on its
                    # own and is never itself overwritten or deleted.
                    if keep_every_n_best_epochs and n_best_epochs_seen % keep_every_n_best_epochs == 0:
                        milestone_path = os.path.join(outputdir, f'model_milestone_epoch{ith_epoch}')
                        value_dict_milestone = {'ave_loss_train': ave_loss_train,
                                                 'ave_rmse_train': ave_rmse_train,
                                                 'ave_loss_eval': ave_loss_eval,
                                                 'ave_rmse_eval': ave_rmse_eval,
                                                 'lr': model_scheduler.get_last_lr()[0],
                                                 'best_epoch': best_epoch}
                        save_checkpoint(model, ith_epoch, optimizer, value_dict_milestone, milestone_path, scheduler=model_scheduler)
                        logging.info(f'kept milestone checkpoint {os.path.basename(milestone_path)}')

                run_epoch = ith_epoch - start_epoch + 1
                if run_epoch in save_at_epochs:
                    at_path = os.path.join(outputdir, f'model_at_runepoch{run_epoch}_epoch{ith_epoch}')
                    save_checkpoint(model, ith_epoch, optimizer,
                                    {'ave_loss_train': ave_loss_train, 'ave_rmse_train': ave_rmse_train,
                                     'ave_loss_eval': ave_loss_eval, 'ave_rmse_eval': ave_rmse_eval,
                                     'lr': model_scheduler.get_last_lr()[0], 'best_epoch': best_epoch},
                                    at_path, scheduler=model_scheduler)
                    logging.info(f'kept checkpoint {os.path.basename(at_path)} (training.save_at_epochs)')

                # training.comparison.save_reached: the first eval at or below each target keeps its
                # own checkpoint (model_reached_<factor>x_epoch<N>, never deleted), with the steps and
                # FLOPs this run needed to get there -- the cost of matching the reference run.
                done = {r['factor'] for r in reached_reference}
                for target in reached_targets:
                    if target['factor'] in done or ave_rmse_eval > target['threshold']:
                        continue
                    # Counted like training_perfs' total_steps_run: a resume adds its earlier launches.
                    earlier = own_earlier if own_earlier is not None else ({} if not resuming else None)
                    earlier_steps = earlier.get('total_steps_run', 0) if earlier is not None else None
                    earlier_flops = earlier.get('total_training_flops', 0) if earlier is not None else None
                    reached = {**target, 'epoch': ith_epoch, 'eval_rmse': float(ave_rmse_eval),
                               'steps': total_steps_run + earlier_steps if earlier_steps is not None else None,
                               'flops': (total_training_flops_accum + earlier_flops
                                         if earlier_flops is not None and flops_per_step is not None else None)}
                    reached_reference.append(reached)
                    reached_path = os.path.join(outputdir, f"model_reached_{target['factor']:.2f}x_epoch{ith_epoch}")
                    save_checkpoint(model, ith_epoch, optimizer,
                                    {'ave_loss_train': ave_loss_train, 'ave_rmse_train': ave_rmse_train,
                                     'ave_loss_eval': ave_loss_eval, 'ave_rmse_eval': ave_rmse_eval,
                                     'lr': model_scheduler.get_last_lr()[0], 'reached_reference': reached},
                                    reached_path, scheduler=model_scheduler)
                    logging.info(f"[COMPARISON] Eval RMSE {ave_rmse_eval:.6f} reached {target['factor']:.2f}x the "
                                 f"reference best ({target['threshold']:.6f}) at epoch {ith_epoch}, "
                                 f"step {reached['steps']}: kept {os.path.basename(reached_path)}")

        if ith_epoch % 50 == 0 or ith_epoch == start_epoch + n_epochs - 1:  # to flush
            for fname in list(file_outputs.keys()):
                file_outputs[fname].close()
                file_outputs[fname] = open(fname, 'a')

        if stop_training:
            break

    with torch.no_grad():
        # ave_loss_train, ave_rmse_train, _, _, _ = compute_loss(model, train_loader, dataset_constants.DIVIDER, criterion_seq, _cfg, device)
        ave_loss_eval, ave_rmse_eval, _, ave_loss_per_kp, ave_rmse_per_kp = compute_loss(model, val_loader, group_max_divider, criterion_seq, _cfg, device)
        value_dict = {'ave_loss_train': ave_loss_train, 'ave_rmse_train': ave_rmse_train, 'ave_loss_eval': ave_loss_eval,
                  'ave_rmse_eval': ave_rmse_eval, 'lr': model_scheduler.get_last_lr()[0]}
        save_checkpoint(model, ith_epoch, optimizer, value_dict,
                        os.path.join(os.path.join(outputdir, f'model_last_epoch{ith_epoch}')), scheduler=model_scheduler)

    # Written every run -- params/FLOPs and best_epoch/best_val_rmse are always meaningful
    # (min_delta-based checkpoint selection now runs unconditionally, regardless of
    # early_stopping.enabled: compare best_epoch across seeds/variants for convergence speed).
    # The patience/stopping fields below are only added when early stopping was actually
    # enabled for this run, since patience/min_delta/final_epoch-as-a-stopping-point only mean
    # something in that mode.
    # Three averages, at three different granularities, all computed from the real (not
    # interpolated) FlopCounterMode measurements collected in flops_per_step_measurements /
    # flops_per_sample_measurements across the whole run, each with a std alongside it (also
    # over flops_per_epoch_totals for the epoch one) -- on a multi-skeleton run, where FLOPs
    # actually vary step to step, the std says how much a single number here is hiding:
    #   - flops_per_sample_avg ("batch average"): mean FLOPs per training.batch_size sample --
    #     normalizes out chronos_disk's varying flattened-row count per batch, so it's
    #     comparable across runs/configs even when row count isn't.
    #   - flops_per_step_avg ("iteration average"): mean FLOPs per training step actually
    #     measured, unnormalized -- reflects this run's own actual batch composition.
    #   - flops_per_epoch_avg ("full run average"): total accumulated FLOPs (interpolated
    #     between real measurements, see total_training_flops_accum above) divided by epochs
    #     actually completed this run -- for comparing total compute budgets across runs with
    #     different epoch counts (e.g. one early-stopped sooner than the other).
    # The run's own training -- 'total_training', or 'transfer' for a transfer run: this launch, plus
    # on a resume the run's earlier launches up to the loaded epoch. Epochs are numbered from scratch
    # (a transfer continues its source's count; offset = the pre-training epochs before its first).
    # The per-step/per-sample/per-epoch-std statistics are this launch's measurements only: they
    # describe the cost of one step, not an amount that accumulates. Layout: DISK/utils/training_perfs.py.
    def add(a, b):
        return a + b if a is not None and b is not None else None
    offset = pre_training['final_epoch'] if pre_training is not None else 0
    own_steps = total_steps_run
    own_flops = total_training_flops_accum if flops_per_step is not None else None
    resumed_at = []
    if own_earlier is not None:
        own_steps = add(own_steps, own_earlier['total_steps_run'])
        own_flops = add(own_flops, own_earlier['total_training_flops'])
        resumed_at = own_earlier.get('resumed_at_epochs', [])
    elif resuming:  # the earlier launches' steps/FLOPs are unknown (warned at load), so the run's are too
        own_steps = own_flops = None
    if resuming:
        resumed_at = resumed_at + [start_epoch - 1]
    pre_flops = pre_training['total_training_flops'] if pre_training is not None else None
    if pre_training is None:
        epochs = {'final_epoch': ith_epoch, 'best_epoch': best_epoch}
    else:
        epochs = {'first_epoch': offset + 1, 'final_epoch': ith_epoch, 'best_epoch': best_epoch,
                  'relative_best_epoch': best_epoch - offset if best_epoch is not None else None,
                  'relative_last_epoch': ith_epoch - offset}
    own = {
        'n_params_trainable': n_params_trainable,
        **({'trainable_fraction': n_params_trainable / total_params} if pre_training is not None else {}),
        'flops_per_step': flops_per_step,
        'flops_per_step_avg': float(np.mean(flops_per_step_measurements)) if flops_per_step_measurements else None,
        'flops_per_step_std': float(np.std(flops_per_step_measurements)) if flops_per_step_measurements else None,
        'flops_per_sample_avg': float(np.mean(flops_per_sample_measurements)) if flops_per_sample_measurements else None,
        'flops_per_sample_std': float(np.std(flops_per_sample_measurements)) if flops_per_sample_measurements else None,
        'flops_per_epoch_avg': own_flops / max(1, ith_epoch - offset) if own_flops is not None else None,
        'flops_per_epoch_std': float(np.std(flops_per_epoch_totals)) if flops_per_epoch_totals else None,
        'total_steps_run': own_steps,
        'total_training_flops': own_flops,
        **({'flops_vs_pre_training': own_flops / pre_flops if own_flops is not None and pre_flops else None}
           if pre_training is not None else {}),
        **epochs,
        'best_val_rmse': best_val_rmse,
        **({'reached_reference': reached_reference} if reached_targets or reached_reference else {}),
    }
    if resumed_at:
        own['resumed_at_epochs'] = resumed_at
    if stop_training:  # only written when early stopping actually ended the run
        own['early_stop'] = ({'patience_steps': int(es_patience_steps)} if es_patience_steps is not None
                             else {'patience': es_patience}) | {'min_delta': es_min_delta}
    if pre_training is None:
        training_perfs = {'total_training': {'n_params_total': total_params, **own}}
    else:
        # a resumed LoRA run that is no longer LoRA-wrapped keeps the record of its adapters
        lora = lora_info if lora_info is not None else (own_earlier or {}).get('lora')
        transfer = {**({'lora': lora} if lora is not None else {}), **own}  # lora first, only when used
        total = perfs_record.combine(pre_training, transfer)
        total['n_params_total'] = total_params
        training_perfs = {'transfer': transfer, 'pre_training': pre_training, 'total_training': total}
    with open(os.path.join(outputdir, perfs_record.FILENAME), 'w') as f:
        json.dump(training_perfs, f, indent=2)
    # After training_perfs.json: the comparison reads this run's FLOPs/steps back from it.
    run_comparison.write_end_of_run(_cfg, outputdir, comparison_reference)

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
        ds_key = next((ds for ds in report_columns if _report_filename(ds, dataset_group) == fname), None)
        kp_labels = report_columns.get(ds_key, dataset_constants.KEYPOINTS)
        suffix = f'_{_sanitize_report_name(_strip_dataset_prefix(ds_key, dataset_group))}' if ds_key else ''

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
