"""training_perfs.json: what a run's training cost (parameters, steps, FLOPs) and where it ended.

Layout. A run trained from scratch -- resumed or not -- has a single dict, 'total_training'. A run
that started from another run's checkpoint (a transfer) has three:
  - 'transfer': its own training (plus 'lora' first, when LoRA was used): epochs first_epoch..
    final_epoch, numbered from scratch like the run's log and checkpoints (a transfer continues
    its source's epoch count), with relative_best_epoch/relative_last_epoch counted from the
    loaded checkpoint;
  - 'pre_training': the source run's 'total_training' up to the loaded checkpoint;
  - 'total_training': both together.
'total_training' always starts at epoch 1, so it has no first_epoch.
A resume adds its epochs to the dict describing the run's own training: 'total_training', or
'transfer' (and so 'total_training') for a transfer run. 'pre_training' never changes.
A source that was itself a transfer needs no nesting: its 'total_training' already includes its
own pre-training.

Records written before this layout are one flat dict describing the run's latest launch only.
"""
import json
import os

from omegaconf import OmegaConf

FILENAME = 'training_perfs.json'


def read(run_dir):
    """run_dir's training_perfs.json as written (new layout or older flat), or None."""
    path = os.path.join(run_dir, FILENAME)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def own_training(perfs):
    """The dict describing the epochs the run itself trained (the ones in its log and eval curve):
    'transfer' for a transfer run, else 'total_training'; an older flat record is its own."""
    if 'transfer' in perfs and 'total_training' in perfs:
        return perfs['transfer']
    return perfs.get('total_training', perfs)


def total_training(perfs):
    """The dict describing the model's whole training from scratch; an older flat record is taken
    as it is (for a run that was loaded from a checkpoint, it only covers the latest launch)."""
    return perfs.get('total_training', perfs)


def cut(block, final_epoch):
    """`block` (one of the dicts above) as it stood at the end of `final_epoch`, in the block's
    own numbering: the epochs after it -- the patience epochs that usually follow a best
    checkpoint, which loading that checkpoint discards -- are removed at the block's own average
    steps/FLOPs per epoch. An early stop no longer applies to a record that goes on from there."""
    n_epochs = block['final_epoch'] - block.get('first_epoch', 1) + 1
    n_removed = block['final_epoch'] - final_epoch
    out = {k: v for k, v in block.items() if k != 'early_stop'}
    out['final_epoch'] = final_epoch
    if 'relative_last_epoch' in block:
        out['relative_last_epoch'] = block['relative_last_epoch'] - n_removed
    if block.get('total_steps_run') is not None:
        out['total_steps_run'] = round(block['total_steps_run'] * (1 - n_removed / n_epochs))
    if block.get('total_training_flops') is not None:
        out['total_training_flops'] = block['total_training_flops'] * (1 - n_removed / n_epochs)
    return out


def record_until(run_dir, epoch):
    """run_dir's record in the new layout, cut back to the end of (absolute) `epoch` -- what a run
    loading that run's checkpoint of `epoch` builds on, as a resume or a transfer. Read it before
    this run writes its own training_perfs.json (a resume loads from its own directory).
    None when there is no usable record: no file, no FLOPs, or an older flat record of a run that
    was itself loaded from a checkpoint (its earlier launches were never written down) -- which
    includes a run being resumed now, whose .hydra/config.yaml this launch has already rewritten."""
    perfs = read(run_dir)
    if perfs is None:
        return None
    if 'total_training' not in perfs:
        # Older flat record: complete only for a run trained from scratch, which started at epoch 1.
        if perfs.get('flops_per_epoch_avg') is None:
            return None
        cfg_path = os.path.join(run_dir, '.hydra', 'config.yaml')
        if not os.path.exists(cfg_path) or OmegaConf.load(cfg_path).training.get('load'):
            return None
        block = {k: v for k, v in perfs.items() if k not in ('stopped_early', 'patience', 'min_delta')}
        # Older records only have final_epoch with early stopping; flops_per_epoch_avg is the
        # total over the epochs run, so it gives their count back.
        block.setdefault('final_epoch', round(perfs['total_training_flops'] / perfs['flops_per_epoch_avg']))
        return {'total_training': cut(block, epoch)}
    if 'transfer' not in perfs:
        return {'total_training': cut(perfs['total_training'], epoch)}
    pre = perfs['pre_training']
    transfer = cut(perfs['transfer'], epoch)
    return {'transfer': transfer, 'pre_training': pre, 'total_training': combine(pre, transfer)}


def combine(pre, transfer):
    """'total_training' of a transfer run: its pre-training followed by its own ('transfer') epochs."""
    def add(key):
        a, b = pre.get(key), transfer.get(key)
        return a + b if a is not None and b is not None else None
    return {
        'n_params_total': transfer.get('n_params_total', pre.get('n_params_total')),
        'final_epoch': transfer['final_epoch'],
        'best_epoch': transfer.get('best_epoch'),
        'best_val_rmse': transfer.get('best_val_rmse'),
        'total_steps_run': add('total_steps_run'),
        'total_training_flops': add('total_training_flops'),
    }
