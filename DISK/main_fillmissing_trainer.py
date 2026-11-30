"""
Hugging Face `transformers.Trainer`-based training entry point for DISK.

Builds its data, samplers, model, LoRA/freeze and TF32 setting with main_fillmissing.py's own
functions (resolve_dataset_group, enable_tf32, load_group_datasets, build_loaders, write_model_params,
apply_freeze_or_lora, build_scheduler), so a run here trains on exactly the windows, holes, model and
learning rates main_fillmissing.py would; only the training loop is Trainer's. See DISK/utils/trainer_integration.py's module docstring for
what the loop reproduces and what it does not (no checkpoint load -- hence no resume or transfer --,
no auto_test subprocess, no end-of-run plots).

main_fillmissing.py remains the reference: on a from-scratch chronos_disk run the two give the same
losses, digit for digit.
"""
import functools
import logging
import math
import os
import random
import sys

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from transformers import TrainingArguments

from DISK.main_fillmissing import (_acquire_run_dir_lock, _refuse_finished_run_dir, resolve_dataset_group,
                                   enable_tf32, load_group_datasets, build_loaders, write_model_params,
                                   apply_freeze_or_lora, build_scheduler)
from DISK.utils import run_comparison
from DISK.utils.dataset_utils import chronos_collate_fn
from DISK.utils.train_fillmissing import construct_NN_model
from DISK.utils.trainer_integration import DatasetEpochCallback, DISKTrainer, EpochStepScheduler
from DISK.utils.utils import drop_unused_quantile_levels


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
            "[main_fillmissing_trainer] training.load (checkpoint resume or transfer) is not supported -- "
            "use main_fillmissing.py."
        )
        sys.exit(1)

    drop_unused_quantile_levels(_cfg)
    logging.info(f'basedir: {basedir}')
    logging.info(f'{_cfg}')

    comparison_reference = run_comparison.resolve_reference(_cfg, basedir, outputdir)
    reached_targets = run_comparison.reached_reference_targets(_cfg, comparison_reference)

    """ DATA -- main_fillmissing.py's own functions """
    dataset_group, group_attn_mode = resolve_dataset_group(_cfg, net_type)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Device: {device}')
    enable_tf32(_cfg, device)

    (dataset_constants, skeleton_file_path, is_multi_skeleton, train_datasets, val_datasets,
     train_names, val_names, group_max_divider) = load_group_datasets(
        _cfg, basedir, outputdir, dataset_group, group_attn_mode, net_type)

    combined_train_ds = torch.utils.data.ConcatDataset(train_datasets) if len(train_datasets) > 1 else train_datasets[0]
    combined_val_ds = torch.utils.data.ConcatDataset(val_datasets) if len(val_datasets) > 1 else val_datasets[0]
    collate = functools.partial(chronos_collate_fn, max_divider=group_max_divider) if 'chronos_disk' in net_type else None
    train_loader, val_loader = build_loaders(_cfg, outputdir, train_datasets, val_datasets, train_names, val_names,
                                             combined_train_ds, combined_val_ds, collate)
    steps_per_epoch = len(train_loader)

    fixed_val = _cfg.training.get('fixed_val', True)
    if fixed_val and _cfg.feed_data.transforms.add_missing.get('seed', None) is None:
        logging.warning('feed_data.transforms.add_missing.seed is null: eval holes are redrawn at random '
                        'every epoch, so eval-RMSE curves are not comparable point to point.')

    """ MODEL """
    logging.info('Initializing prediction model...')
    model = construct_NN_model(_cfg, dataset_constants, skeleton_file_path, device, model_divider=group_max_divider)
    n_params_total = sum(p.numel() for p in model.parameters())  # before any LoRA wrap, as main_fillmissing.py
    write_model_params(model, _cfg, net_type, outputdir, n_params_total)
    model, _ = apply_freeze_or_lora(model, _cfg, net_type, device)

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

    # training.num_steps: Trainer's max_steps. Epochs as main_fillmissing.py counts them: the last one
    # stops at the budget.
    num_steps = _cfg.training.get('num_steps', None)
    n_epochs = math.ceil(int(num_steps) / steps_per_epoch) if num_steps is not None else int(_cfg.training.epochs)
    if num_steps is not None:
        logging.info(f'[num_steps] {num_steps} steps = {n_epochs} epochs of {steps_per_epoch} steps'
                     + (f' (the last one {int(num_steps) - (n_epochs - 1) * steps_per_epoch} steps)'
                        if int(num_steps) % steps_per_epoch else '') + ', replacing training.epochs')

    # Stepped once per epoch, as in main_fillmissing.py (see EpochStepScheduler)
    scheduler = EpochStepScheduler(build_scheduler(_cfg, optimizer, steps_per_epoch))

    """ TRAINER """
    print_every = _cfg.training.get('print_every', 1)
    flop_remeasure_every_n_steps = _cfg.training.get('flop_remeasure_every_n_steps', None) if is_multi_skeleton else None
    keep_every_n_best_epochs = _cfg.training.get('keep_every_n_best_epochs', 10)

    # training.fixed_val: the eval set is not reseeded per epoch (stays at epoch 0, fixed holes).
    callbacks = [DatasetEpochCallback(combined_train_ds, None if fixed_val else combined_val_ds,
                                      start_epoch_offset=0)]

    args = TrainingArguments(
        output_dir=outputdir,
        num_train_epochs=n_epochs,
        max_steps=int(num_steps) if num_steps is not None else -1,
        per_device_train_batch_size=_cfg.training.batch_size,
        per_device_eval_batch_size=_cfg.training.batch_size,
        seed=42 if _cfg.training.seed is None else _cfg.training.seed,
        remove_unused_columns=False,  # required -- see trainer_integration.py's module docstring
        eval_strategy="epoch",
        save_strategy="no",  # checkpointing is fully custom, see DISKTrainer._report_and_checkpoint
        load_best_model_at_end=False,
        logging_steps=100,
        max_grad_norm=25.0,  # matches main_fillmissing.py's clip_grad_norm_(..., 25, norm_type=2)
        # Precision is DISK's own: training.bf16 autocasts inside apply_model and network.tf32 is set by
        # enable_tf32 above, so Trainer's bf16/tf32 stay off (bf16 here would also autocast the loss).
        report_to=["tensorboard"],
        logging_dir=os.path.join(outputdir, "tensorboard"),
    )

    trainer = DISKTrainer(
        model=model,
        args=args,
        train_dataset=combined_train_ds,
        eval_dataset=combined_val_ds,
        optimizers=(optimizer, scheduler),
        callbacks=callbacks,
        train_loader=train_loader,
        val_loader=val_loader,
        n_dim=group_max_divider,
        disk_cfg=_cfg,
        criterion_seq=criterion_seq,
        dataset_group=dataset_group,
        dataset_constants=dataset_constants,
        outputdir=outputdir,
        keep_every_n_best_epochs=keep_every_n_best_epochs,
        comparison_reference=comparison_reference,
        reached_targets=reached_targets,
        flop_remeasure_every_n_steps=flop_remeasure_every_n_steps,
        is_multi_skeleton=is_multi_skeleton,
        print_every=print_every,
        n_epochs=n_epochs,
        n_params_total=n_params_total,
    )

    trainer.train()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                         format='[%(levelname)s][%(asctime)s] %(message)s',
                         datefmt='%d-%b-%y %H:%M:%S')
    my_app()
