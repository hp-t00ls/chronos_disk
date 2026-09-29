"""
Fill in a run's training_perfs.json after the fact: best epoch/val RMSE (from its best checkpoint)
and parameter counts (by rebuilding the model from its saved config), creating the file if the run
doesn't have one. The training loops write training_perfs.json themselves at the end of a run; this is
for runs that don't have one, or whose parameter counts need refreshing.

Usage:
    python -m DISK.compute_training_perfs <run> [--basedir <repo>] [--out <path>] [--skip-params]

<run> accepts a run's output directory (e.g. results/models/chronos_disk/train/<run_name>) or a
direct path to its model_epoch* checkpoint file (resolved to its containing directory).

FLOPs/steps (flops_per_step, flops_per_step_avg, flops_per_sample_avg, flops_per_epoch_avg,
total_steps_run, total_training_flops) are only measured live, inside the training loop (via
FlopCounterMode) -- this script cannot recompute them, so a freshly created training_perfs.json
carries them as null, and an existing one keeps whatever it already has for them.

To compare two runs, use DISK/compare_runs.py.
"""
import argparse
import json
import logging
import os

import torch

from DISK.main_fillmissing import get_data_paths
from DISK.utils import milestone
from DISK.utils.train_fillmissing import construct_NN_model
from DISK.utils.utils import (apply_freeze, find_checkpoint_file, get_checkpoint_model_divider,
                              get_group_max_divider, load_checkpoint, read_constant_file,
                              read_constants_from_h5)

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _resolve_run_dir(path):
    """Accept either a run's output directory or a direct path to a file inside it (typically
    its model_epoch* checkpoint) and return the directory either way."""
    path = os.path.abspath(path)
    return os.path.dirname(path) if os.path.isfile(path) else path


def _fill_base_info(run_dir, basedir, training_perfs, skip_params=False):
    """Sets best_epoch/best_val_rmse from run_dir's own checkpoint, and -- unless skip_params --
    n_params_total/n_params_trainable by reconstructing the model from the run's saved config
    and checkpoint (cheap: needs the dataset's constants, not its data). Mutates and returns
    training_perfs. FLOPs/total_steps_run fields are left exactly as found (see module
    docstring); a brand new dict gets them explicitly as null rather than simply absent, so a
    consumer can tell "never measured" apart from "this key didn't exist yet"."""
    best = milestone.raw_best(run_dir)
    if best is not None:
        training_perfs['best_epoch'] = best['epoch']
        training_perfs['best_val_rmse'] = best['rmse']
    else:
        logging.warning(f'{run_dir} has no best checkpoint (model_epoch*) with ave_rmse_eval yet -- '
                        f'best_epoch/best_val_rmse left unfilled.')

    for key in ('flops_per_step', 'flops_per_step_avg', 'flops_per_sample_avg', 'flops_per_epoch_avg',
                'total_steps_run', 'total_training_flops'):
        training_perfs.setdefault(key, None)

    if skip_params:
        return training_perfs

    cfg = milestone.load_run_config(run_dir)
    if cfg is None:
        logging.warning(f'{run_dir} has no readable .hydra/config.yaml -- skipping n_params_total/trainable.')
        return training_perfs
    ckpt_path = find_checkpoint_file(run_dir)
    if ckpt_path is None:
        logging.warning(f'{run_dir} has no checkpoint -- skipping n_params_total/trainable.')
        return training_perfs

    net_type = cfg.network.type.lower()
    dataset_group = list(cfg.dataset.group) if cfg.dataset.get('group') else [cfg.dataset.name]
    primary_name = dataset_group[0]
    _, data_file, const_file, ext = get_data_paths(basedir, primary_name)
    if os.path.exists(const_file):
        dataset_constants = read_constant_file(const_file)
    elif ext == 'h5' and os.path.exists(data_file):
        dataset_constants = read_constants_from_h5(data_file)
    else:
        logging.warning(f'Could not resolve dataset {primary_name!r} under {basedir} -- skipping '
                        f'n_params_total/trainable (pass --basedir if the datasets live elsewhere, '
                        f'or --skip-params to silence this).')
        return training_perfs

    skeleton_rel = cfg.dataset.get('skeleton_file', None)
    skeleton_file_path = os.path.join(basedir, 'datasets', skeleton_rel) if skeleton_rel else None

    model_divider = None
    if 'chronos_disk' in net_type:
        # The weights are authoritative where the config is not (e.g. a checkpoint fine-tuned
        # onto a narrower dataset than it was trained at) -- see get_checkpoint_model_divider.
        model_divider = get_checkpoint_model_divider(ckpt_path)
        if model_divider is None:
            model_divider = get_group_max_divider(basedir, dataset_group, get_data_paths)

    device = torch.device('cpu')
    model = construct_NN_model(cfg, dataset_constants, skeleton_file_path, device, model_divider=model_divider)
    load_checkpoint(model, None, ckpt_path, device)

    # Mirrors main_fillmissing.py's own freeze-then-count sequence: n_params_trainable reflects
    # requires_grad AFTER freezing, not the model's construction-time default.
    freeze_requested = (
        ('hierarchical' in net_type and getattr(cfg.network, 'freeze_w0', False)) or
        ('chronos_disk' in net_type and getattr(cfg.network, 'freeze_time_attn', False))
    )
    if freeze_requested:
        apply_freeze(model, net_type)

    training_perfs['n_params_total'] = sum(p.numel() for p in model.parameters())
    training_perfs['n_params_trainable'] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return training_perfs


def _log_summary(training_perfs):
    if training_perfs.get('best_epoch') is not None:
        logging.info(f'  best_epoch={training_perfs["best_epoch"]} '
                    f'best_val_rmse={training_perfs["best_val_rmse"]:.6f}')
    if training_perfs.get('n_params_total') is not None:
        logging.info(f'  n_params_total={training_perfs["n_params_total"]} '
                    f'n_params_trainable={training_perfs["n_params_trainable"]}')


def main():
    parser = argparse.ArgumentParser(
        description="Fill/update a run's training_perfs.json: parameter counts and best epoch/RMSE. "
                    "Safe to rerun any time.")
    parser.add_argument('run', help="Run output directory, or a direct path to its model_epoch* checkpoint.")
    parser.add_argument('--basedir', default=REPO_ROOT,
                        help="Project root, for resolving dataset.name/dataset.group under datasets/ "
                             f"when reconstructing the model to count parameters. Default: {REPO_ROOT}")
    parser.add_argument('--out', default=None,
                        help="Output json path. Default: <run>/training_perfs.json.")
    parser.add_argument('--skip-params', action='store_true',
                        help="Skip reconstructing the model to count parameters (n_params_total/"
                             "trainable) -- e.g. when datasets/ isn't available on this machine.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    run_dir = _resolve_run_dir(args.run)
    if not os.path.isdir(run_dir):
        parser.error(f'{run_dir} is not a directory.')
    basedir = os.path.abspath(args.basedir)
    out_path = args.out or os.path.join(run_dir, 'training_perfs.json')

    if os.path.exists(out_path):
        with open(out_path) as f:
            training_perfs = json.load(f)
        logging.info(f'Updating existing {out_path}')
    else:
        training_perfs = {}
        logging.info(f'{out_path} does not exist yet -- creating it.')

    # Filled into 'total_training' (layout: DISK/utils/training_perfs.py); an older flat record
    # stays flat. A transfer run's parameter counts belong to its 'transfer' part, which a model
    # rebuilt from the config (without its LoRA wrapping or freezing history) can't reproduce, and
    # the training loop always records them for such runs -- so they are left as they are.
    block = training_perfs.setdefault('total_training', {}) if not training_perfs or 'total_training' in training_perfs \
        else training_perfs
    skip_params = args.skip_params or 'transfer' in training_perfs
    _fill_base_info(run_dir, basedir, block, skip_params=skip_params)

    with open(out_path, 'w') as f:
        json.dump(training_perfs, f, indent=2)
    logging.info(f'Wrote {out_path}')
    _log_summary(block)


if __name__ == '__main__':
    main()
