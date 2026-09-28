"""
Hugging Face `transformers.Trainer`-based training entry point for DISK -- Phase 0+1+2+3.

Supports single- and multi-dataset training, every backbone including chronos_disk (multi-
skeleton group attention, quantile/pinball loss), and reproduces main_fillmissing.py's
checkpointing/reporting/FLOP-tracking behavior -- see
DISK/utils/trainer_integration.py's module docstring for exactly what's ported vs. simplified
(a short, disclosed list: no checkpoint resume, no auto_test subprocess, TensorBoard per-kp
x-axis is global_step not epoch, report files flush every write instead of batching).

main_fillmissing.py itself is untouched and remains the parity baseline; it was validated against
this script for the simplest case (single-dataset transformer.yaml, l1 loss) in Phase 1 before
this Phase 2/3 extension.
"""
import functools
import logging
import os
import random
import sys

import h5py
import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch import optim
from torch.utils.data import default_collate
from transformers import EarlyStoppingCallback, TrainingArguments

from DISK.main_fillmissing import dataset_skeletons, get_data_paths, _acquire_run_dir_lock, _refuse_finished_run_dir
from DISK.utils import run_comparison
from DISK.utils.dataset_utils import chronos_collate_fn, load_datasets
from DISK.models.transformer import resolve_group_attn_mode
from DISK.utils.train_fillmissing import construct_NN_model
from DISK.utils.transforms import init_transforms
from DISK.utils.trainer_integration import DatasetEpochCallback, DISKTrainer, build_lambdalr_step_fn
from DISK.utils.utils import load_proba_from_h5, read_constant_file, read_constants_from_h5, drop_unused_quantile_levels


@hydra.main(version_base=None, config_path="conf", config_name="conf_missing")
def my_app(_cfg: DictConfig) -> None:
    if _cfg.training.seed is not None:
        torch.manual_seed(_cfg.training.seed)
        random.seed(0)
        np.random.seed(0)

    outputdir = os.getcwd()
    basedir = hydra.utils.get_original_cwd()
    net_type = _cfg.network.type.lower()
    # Same guards as main_fillmissing.py: no concurrent run, and no relaunch over a finished run.
    _run_lock = _acquire_run_dir_lock(outputdir)
    _refuse_finished_run_dir(_cfg, outputdir, basedir)

    if _cfg.training.load:
        logging.error(
            "[main_fillmissing_trainer] training.load (checkpoint resume) is not supported yet."
        )
        sys.exit(1)

    drop_unused_quantile_levels(_cfg)
    logging.info(f'basedir: {basedir}')
    logging.info(f'{_cfg}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Device: {device}')

    comparison_reference = run_comparison.resolve_reference(_cfg, basedir, outputdir)

    """ DATA -- resolve dataset_group exactly like main_fillmissing.py """
    group_attn_mode = resolve_group_attn_mode(_cfg.network) if 'chronos_disk' in net_type else None
    if hasattr(_cfg.dataset, 'group') and _cfg.dataset.group:
        dataset_group = list(_cfg.dataset.group)
        if _cfg.dataset.name:
            logging.error(
                f"dataset.group is set ({dataset_group}), which takes priority over dataset.name "
                f"({_cfg.dataset.name}) -- clear one of them, or list every dataset (dataset.name "
                f"included) inside dataset.group if you meant to combine them."
            )
            sys.exit(1)
    else:
        name = _cfg.dataset.name
        dataset_group = [name] if isinstance(name, str) else list(name)

    if len(dataset_group) > 1 and group_attn_mode is None:
        logging.error(
            f"Cannot train on multiple datasets ({len(dataset_group)}) without the chronos_disk architecture "
            f"(multi-skeleton training needs network.group_attn_mode: multivariate or univariate)."
        )
        sys.exit(1)

    primary_dataset_name = dataset_group[0]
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

    train_datasets, val_datasets, group_dividers = [], [], []
    for name in dataset_group:
        data_dir, data_file, constant_file_path, ext = get_data_paths(basedir, name)
        if os.path.exists(constant_file_path):
            ds_constants = read_constant_file(constant_file_path)
        elif ext == 'h5' and os.path.exists(data_file):
            ds_constants = read_constants_from_h5(data_file)
        else:
            raise ValueError(f'Neither constants.py nor dataset found for {name}')
        group_dividers.append(ds_constants.DIVIDER)

        proba_df, length_proba_df = None, None
        if ext == 'h5' and os.path.exists(data_file):
            with h5py.File(data_file, 'r') as h5f:
                if 'metadata' in h5f and len(h5f['metadata'].keys()) > 0:
                    target_config = list(h5f['metadata'].keys())[0]
                    proba_df, length_proba_df = load_proba_from_h5(data_file, config_name=target_config)

        # Legacy npz datasets (and h5 datasets built before the h5-metadata proba system) have
        # no 'metadata' group -- fall back to the sibling CSVs, matching main_fillmissing.py's
        # own preamble exactly (init_transforms' own internal fallback needs
        # feed_data.transforms.add_missing.files explicitly set, which isn't this run's config).
        if proba_df is None or length_proba_df is None:
            indep = _cfg.feed_data.transforms.add_missing.get('indep_keypoints', True)
            suffix = '' if indep else '_set_keypoints'
            p_missing_path = os.path.join(data_dir, f'proba_missing{suffix}.csv')
            p_length_path = os.path.join(data_dir, f'proba_missing_length{suffix}.csv')
            if os.path.exists(p_missing_path) and os.path.exists(p_length_path):
                proba_df = pd.read_csv(p_missing_path)
                length_proba_df = pd.read_csv(p_length_path)

        dataset_transforms, _ = init_transforms(
            _cfg, ds_constants.KEYPOINTS, ds_constants.DIVIDER, ds_constants.SEQ_LENGTH,
            basedir, outputdir, dataset_name=name,
            init_proba_df=proba_df, length_proba_df=length_proba_df,
        )

        actual_format = _cfg.dataset.get('format', ext)
        tr_ds, val_ds, _ = load_datasets(
            dataset_name=name, dataset_constants=ds_constants, transform=dataset_transforms,
            dataset_type='supervised', suffix='_w-0-nans', root_path=basedir, outputdir=outputdir,
            skeleton_file=None, label_type='all', verbose=_cfg.feed_data.verbose, file_format=actual_format,
        )
        if tr_ds is not None:
            train_datasets.append(tr_ds)
        if val_ds is not None:
            val_datasets.append(val_ds)

    if len(train_datasets) == 0:
        raise ValueError("Failed to load any training datasets. Check if dataset_w-0-nans files exist.")
    if len(val_datasets) == 0:
        logging.warning("No validation split found -- falling back to the training set for eval.")
        val_datasets = train_datasets

    group_max_divider = max(group_dividers) if 'chronos_disk' in net_type else dataset_constants.DIVIDER

    combined_train_ds = torch.utils.data.ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    combined_val_ds = torch.utils.data.ConcatDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]

    collate = functools.partial(chronos_collate_fn, max_divider=group_max_divider) \
        if 'chronos_disk' in net_type else default_collate

    steps_per_epoch = -(-len(combined_train_ds) // _cfg.training.batch_size)  # ceil division

    """ MODEL """
    logging.info('Initializing prediction model...')
    model = construct_NN_model(_cfg, dataset_constants, None, device, model_divider=group_max_divider)
    n_dim = group_max_divider

    if _cfg.training.loss.type == 'l1':
        criterion_seq = nn.L1Loss(reduction='none')
    elif _cfg.training.loss.type == 'l2':
        criterion_seq = nn.MSELoss(reduction='none')
    elif _cfg.training.loss.type == 'quantile':
        if 'chronos_disk' not in net_type:
            raise NotImplementedError(
                '[main_fillmissing_trainer] loss.type="quantile" is only implemented for '
                f'network.type="chronos_disk". Given: {_cfg.network.type}')
        criterion_seq = None
    else:
        raise NotImplementedError(
            f'[main_fillmissing_trainer] Loss type should be "l1", "l2", or "quantile". '
            f'Given: {_cfg.training.loss.type}')

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=_cfg.training.learning_rate)

    if _cfg.training.model_scheduler.type == 'lambdalr':
        lr_lambda = build_lambdalr_step_fn(
            _cfg.training.model_scheduler.rate, _cfg.training.model_scheduler.steps_epoch, steps_per_epoch)
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    elif _cfg.training.model_scheduler.type == 'transformer':
        from DISK.utils.transformer_lr_scheduler import TransformerLRScheduler
        total_steps = int(_cfg.training.epochs * steps_per_epoch)
        warmup_steps = int(total_steps / 10)
        scheduler = TransformerLRScheduler(
            optimizer, init_lr=1e-4, peak_lr=_cfg.training.learning_rate, final_lr=1e-6,
            final_lr_scale=0.05, warmup_steps=warmup_steps, decay_steps=total_steps - warmup_steps,
        )
    else:
        raise NotImplementedError(
            f'[main_fillmissing_trainer] Unknown model_scheduler.type: '
            f'{_cfg.training.model_scheduler.type!r}')

    """ TRAINER """
    print_every = _cfg.training.get('print_every', 1)
    flop_remeasure_every_n_steps = _cfg.training.get('flop_remeasure_every_n_steps', None) if is_multi_skeleton else None
    keep_every_n_best_epochs = _cfg.training.get('keep_every_n_best_epochs', None)

    es_cfg = _cfg.training.get('early_stopping', None) or {}
    # training.fixed_val: the eval set is not reseeded per epoch (stays at epoch 0, fixed holes).
    fixed_val = _cfg.training.get('fixed_val', True)
    callbacks = [DatasetEpochCallback(combined_train_ds, None if fixed_val else combined_val_ds,
                                      start_epoch_offset=0)]
    if bool(es_cfg.get('enabled', False)):
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=es_cfg.get('patience', 10),
            early_stopping_threshold=es_cfg.get('min_delta', 0.0),
        ))

    args = TrainingArguments(
        output_dir=outputdir,
        num_train_epochs=_cfg.training.epochs,
        per_device_train_batch_size=_cfg.training.batch_size,
        per_device_eval_batch_size=_cfg.training.batch_size,
        dataloader_num_workers=_cfg.training.n_cpus,
        dataloader_persistent_workers=_cfg.training.n_cpus > 0,
        dataloader_pin_memory=torch.cuda.is_available(),
        seed=42 if _cfg.training.seed is None else _cfg.training.seed,
        data_seed=42 if _cfg.training.seed is None else _cfg.training.seed,
        remove_unused_columns=False,  # required -- see trainer_integration.py's module docstring
        eval_strategy="epoch",
        save_strategy="no",  # checkpointing is fully custom, see DISKTrainer._report_and_checkpoint
        load_best_model_at_end=False,
        logging_steps=100,
        max_grad_norm=25.0,  # matches main_fillmissing.py's clip_grad_norm_(..., 25, norm_type=2)
        metric_for_best_model="rmse",  # Trainer prefixes "eval_" itself -- do not write "eval_rmse" here
        greater_is_better=False,
        report_to=["tensorboard"],
        logging_dir=os.path.join(outputdir, "tensorboard"),
    )

    trainer = DISKTrainer(
        model=model,
        args=args,
        train_dataset=combined_train_ds,
        eval_dataset=combined_val_ds,
        data_collator=collate,
        optimizers=(optimizer, scheduler),
        callbacks=callbacks,
        n_dim=n_dim,
        disk_cfg=_cfg,
        criterion_seq=criterion_seq,
        dataset_group=dataset_group,
        dataset_constants=dataset_constants,
        outputdir=outputdir,
        keep_every_n_best_epochs=keep_every_n_best_epochs,
        comparison_reference=comparison_reference,
        flop_remeasure_every_n_steps=flop_remeasure_every_n_steps,
        is_multi_skeleton=is_multi_skeleton,
        print_every=print_every,
    )

    trainer.train()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                         format='[%(levelname)s][%(asctime)s] %(message)s',
                         datefmt='%d-%b-%y %H:%M:%S')
    my_app()
