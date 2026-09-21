import numpy as np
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
from DISK.utils.dataset_utils import load_datasets, chronos_collate_fn, close_h5_handles, set_dataset_epoch, read_h5_skeletons
from DISK.utils.utils import read_constant_file, plot_training, save_checkpoint, timeSince, load_checkpoint, read_constants_from_h5,\
    save_checkpoint, compute_present_timepoints_pct, apply_freeze, load_proba_from_h5, find_checkpoint_file, \
    get_checkpoint_model_divider, read_training_losses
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


def _cfg_get_path(cfg, dotted_path, default=None):
    """Read a dotted config path (e.g. 'training.seed') off an OmegaConf node, returning
    `default` if any segment along the way is missing -- used to compare two runs' configs
    without assuming either one actually has every field (older saved configs may predate one)."""
    node = cfg
    for key in dotted_path.split('.'):
        if node is None:
            return default
        node = node.get(key, None) if hasattr(node, 'get') else getattr(node, key, None)
    return node if node is not None else default


def _resolve_milestone_reference(_cfg, basedir):
    """
    Resolves training.milestone.reference_run (a path to a previous training run's output dir,
    if set) into the RMSE THIS run should try to beat -- for a precise "did this experiment
    converge faster" comparison instead of an eyeballed loss-curve comparison.

    The threshold is the reference run's own best-checkpoint ave_rmse_eval -- RMSE, not the
    training loss, because loss magnitudes aren't comparable across loss types (e.g. l1's mean
    absolute error vs quantile's pinball loss have different scales), while RMSE is computed
    the same way regardless of what loss actually trained the model.

    This is only a fair comparison if both runs saw the same data in the same order: same
    dataset, same training.seed (model init + DataLoader shuffle order), same
    feed_data.transforms.add_missing.seed (which holes got punched into which sample, on which
    epoch). When any of those differ -- or the reference run's own saved config can't be read
    at all, so equivalence can't be checked -- this asks interactively before comparing anyway:
    Enter or 'y' proceeds, anything else (or no attached stdin, e.g. a background/batch job)
    skips the comparison for this run rather than blocking it indefinitely.

    :return: {'reference_run': <abspath>, 'reference_rmse': float}, or None if the feature is
        off, the reference run/checkpoint can't be found, or the comparison was declined.
    """
    milestone_cfg = _cfg.training.get('milestone', None) or {}
    reference_run = milestone_cfg.get('reference_run', None)
    if not reference_run:
        return None

    reference_run = reference_run if os.path.isabs(reference_run) else os.path.join(basedir, reference_run)
    if not os.path.isdir(reference_run):
        logging.error(f'[MILESTONE] training.milestone.reference_run does not exist: {reference_run}. '
                      f'Skipping milestone comparison.')
        return None

    ref_config_path = os.path.join(reference_run, '.hydra', 'config.yaml')
    mismatches = []
    if not os.path.exists(ref_config_path):
        mismatches.append(f"reference run's saved config not found at {ref_config_path} -- cannot verify "
                          f"it used the same dataset/seeds as this run.")
    else:
        ref_cfg = OmegaConf.load(ref_config_path)
        # Everything that affects "which data, in which order, with which holes" this run's
        # eval loader actually saw -- not an exhaustive config diff, just the fields that make
        # ave_rmse_eval comparable frame-for-frame between the two runs.
        for field in ('dataset.name', 'dataset.group', 'dataset.alias',
                      'training.seed', 'feed_data.transforms.add_missing.seed'):
            this_val = _cfg_get_path(_cfg, field)
            ref_val = _cfg_get_path(ref_cfg, field)
            if this_val != ref_val:
                mismatches.append(f'{field}: this run={this_val!r} vs reference run={ref_val!r}')

    if mismatches:
        logging.warning('[MILESTONE] This run and the reference run differ in ways that affect dataset '
                        'randomness -- comparing convergence speed may not be apples-to-apples:')
        for m in mismatches:
            logging.warning(f'[MILESTONE]   {m}')
        try:
            answer = input('[MILESTONE] Compare against this reference run anyway? [Y/n]: ').strip().lower()
        except (EOFError, OSError):
            logging.warning('[MILESTONE] No interactive input available -- skipping milestone comparison.')
            return None
        if answer not in ('', 'y', 'yes'):
            logging.info('[MILESTONE] Skipping milestone comparison (declined).')
            return None

    ref_checkpoint = find_checkpoint_file(reference_run)
    if ref_checkpoint is None:
        logging.error(f'[MILESTONE] No best checkpoint (model_epoch*) found in {reference_run}. '
                      f'Skipping milestone comparison.')
        return None

    ref_data = torch.load(ref_checkpoint, map_location='cpu')
    if 'ave_rmse_eval' not in ref_data:
        logging.error(f'[MILESTONE] {ref_checkpoint} has no ave_rmse_eval recorded. '
                      f'Skipping milestone comparison.')
        return None

    reference_rmse = float(ref_data['ave_rmse_eval'])
    logging.info(f'[MILESTONE] Comparing against {reference_run} '
                f'(best checkpoint ave_rmse_eval={reference_rmse:.6f}).')
    return {'reference_run': reference_run, 'reference_rmse': reference_rmse}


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

    # Resolved once, before any (possibly slow) dataset loading, so an interactive
    # confirmation prompt -- if the reference run's dataset/seeds don't match this run's --
    # doesn't leave a background job hanging after minutes of already-done work.
    milestone_reference = _resolve_milestone_reference(_cfg, basedir)

    """ DATA """
    # ── NEW DYNAMIC ANCHOR LOGIC ──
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
        
    primary_dataset_name = dataset_group[0]
    
    # 2. Establish the global anchor constants from the primary dataset
    _, primary_data_file, primary_const_file, primary_ext = get_data_paths(basedir, primary_dataset_name)

    if os.path.exists(primary_const_file):
        dataset_constants = read_constant_file(primary_const_file)
    elif primary_ext == 'h5' and os.path.exists(primary_data_file):
        dataset_constants = read_constants_from_h5(primary_data_file)
    else:
        raise ValueError(f'Neither constants.py nor valid dataset found for {primary_dataset_name}')
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info("Device: {}".format(device))
    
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
    elif _cfg.training.loss.type == 'quantile':
        # Only chronos_disk's AlternSTTransformer builds a quantile output head (see its
        # __init__) and only _loss_mixed_k knows how to compute pinball loss from it -- every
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

    # Only the current best checkpoint is kept (each improvement deletes the previous one), so a
    # long run leaves no trace of how the model improved over time. Every Nth new-best event --
    # not every Nth wall-clock epoch -- that checkpoint is therefore ALSO saved to a
    # model_milestone_epoch* file, giving a trail of "every Nth improvement" that is never
    # deleted (see conf_missing.yaml). 0 or null disables milestones.
    keep_every_n_best_epochs = _cfg.training.get('keep_every_n_best_epochs', 10)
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
    # a fixed min_delta in loss units would set a different relative improvement bar for each
    # (exactly the problem RMSE was chosen for in the milestone-comparison feature above).
    es_cfg = _cfg.training.get('early_stopping', None) or {}
    es_enabled = bool(es_cfg.get('enabled', False))
    es_patience = es_cfg.get('patience', 10)
    es_min_delta = es_cfg.get('min_delta', 0.0)
    best_val_rmse = np.inf
    best_epoch = None
    epochs_since_improvement = 0
    stop_training = False

    # milestone_reference was resolved earlier (before dataset loading, see above); this just
    # tracks the first eval epoch THIS run's ave_rmse_eval reaches it, once, if ever.
    milestone_epoch_reached = None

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
    # After freeze (Step 2), not at model construction -- freeze_time_attn/freeze_w0 change which
    # params require_grad, and this needs to reflect the final state for training_efficiency.json.
    n_params_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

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

                # min_delta-based checkpoint selection: the "is this the best checkpoint"
                # criterion, unconditionally. This always runs; early_stopping.enabled only
                # gates whether patience actually stops training. Compared on ave_rmse_eval, not
                # ave_loss_eval -- see the comment where es_min_delta is read, above.
                if ave_rmse_eval < best_val_rmse - es_min_delta:
                    best_val_rmse = ave_rmse_eval
                    best_epoch = ith_epoch
                    epochs_since_improvement = 0
                    is_new_best = True
                else:
                    epochs_since_improvement += 1
                    is_new_best = False
                logging.info(f'{"":>11}EvalRMSE {ave_rmse_eval:.6f} '
                             f'(best {best_val_rmse:.6f} @ epoch {best_epoch}, '
                             f'{epochs_since_improvement}/{es_patience} eval-epochs since improvement)')
                if es_enabled and epochs_since_improvement >= es_patience:
                    logging.info(f'[EARLY STOPPING] Eval RMSE has not improved by at least '
                                 f'min_delta for {es_patience} eval-epochs (best={best_val_rmse:.6f} '
                                 f'@ epoch {best_epoch}). Stopping at epoch {ith_epoch}.')
                    stop_training = True

                # First epoch this run's ave_rmse_eval reaches (or beats) the reference run's
                # own best -- recorded once, never overwritten by a later (possibly noisier)
                # epoch that also happens to clear the bar.
                if milestone_reference is not None and milestone_epoch_reached is None \
                        and ave_rmse_eval <= milestone_reference['reference_rmse']:
                    milestone_epoch_reached = ith_epoch
                    logging.info(f'[MILESTONE] Reached reference RMSE '
                                 f'{milestone_reference["reference_rmse"]:.6f} at epoch {ith_epoch} '
                                 f'(this run: {ave_rmse_eval:.6f}). Reference: '
                                 f'{milestone_reference["reference_run"]}')

                # Format per-keypoint loss and RMSE as space-separated values
                if isinstance(ave_loss_per_kp, dict):
                    # Keys are (dataset_origin, keypoint_name) tuples (see _loss_mixed_k/
                    # _rmse_mixed_k) -- this branch fires for every chronos_disk run, not just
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

        if ith_epoch % 50 == 0 or ith_epoch == start_epoch + _cfg.training.epochs - 1:  # to flush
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
    # flops_per_sample_measurements across the whole run:
    #   - flops_per_sample_avg ("batch average"): mean FLOPs per training.batch_size sample --
    #     normalizes out chronos_disk's varying flattened-row count per batch, so it's
    #     comparable across runs/configs even when row count isn't.
    #   - flops_per_step_avg ("iteration average"): mean FLOPs per training step actually
    #     measured, unnormalized -- reflects this run's own actual batch composition.
    #   - flops_per_epoch_avg ("full run average"): total accumulated FLOPs (interpolated
    #     between real measurements, see total_training_flops_accum above) divided by epochs
    #     actually completed this run -- for comparing total compute budgets across runs with
    #     different epoch counts (e.g. one early-stopped sooner than the other).
    epochs_completed = max(1, ith_epoch - start_epoch + 1)
    training_efficiency = {
        'n_params_total': total_params,
        'n_params_trainable': n_params_trainable,
        'flops_per_step': flops_per_step,
        'flops_per_step_avg': float(np.mean(flops_per_step_measurements)) if flops_per_step_measurements else None,
        'flops_per_sample_avg': float(np.mean(flops_per_sample_measurements)) if flops_per_sample_measurements else None,
        'flops_per_epoch_avg': (total_training_flops_accum / epochs_completed) if flops_per_step is not None else None,
        'total_steps_run': total_steps_run,
        'total_training_flops': total_training_flops_accum if flops_per_step is not None else None,
        'best_epoch': best_epoch,
        'best_val_rmse': best_val_rmse,
    }
    if es_enabled:
        training_efficiency.update({
            'stopped_early': stop_training,
            'final_epoch': ith_epoch,
            'patience': es_patience,
            'min_delta': es_min_delta,
        })
    # Only written when the milestone was actually reached -- a run that never got there says
    # nothing meaningful about "epoch reached", so the key is omitted entirely rather than
    # written as null/None (which would look like a real, comparable data point next to a run
    # that did reach it).
    if milestone_reference is not None and milestone_epoch_reached is not None:
        training_efficiency['milestone_comparison'] = {
            'reference_run': milestone_reference['reference_run'],
            'reference_rmse': milestone_reference['reference_rmse'],
            'epoch_reached': milestone_epoch_reached,
        }
    with open(os.path.join(outputdir, 'training_efficiency.json'), 'w') as f:
        json.dump(training_efficiency, f, indent=2)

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
