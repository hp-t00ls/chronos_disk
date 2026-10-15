"""
Readers for what a training run leaves on disk -- its .hydra/config.yaml, its training_losses*.txt
eval-RMSE history and its best model_epoch* checkpoint -- plus the same-val-set check and the
replace-confirmation prompt, shared by DISK/utils/run_comparison.py, DISK/compare_runs.py and
DISK/compute_training_efficiency.py. Works on a finished run and on one still training.
"""
import glob
import logging
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from DISK.utils.utils import find_checkpoint_file, read_training_losses

# Fields that determine "which data, in which order, with which holes" a run's eval loader
# actually saw -- not an exhaustive config diff, just what makes two runs' eval-RMSE curves
# comparable frame-for-frame.
# The val subset (training.sampling) is compared separately, see _val_sampling.
# dataset.alias is not one: it only names the run directory (hydra.run.dir).
_EQUIVALENCE_FIELDS = ('dataset.name', 'dataset.group',
                       'training.seed', 'feed_data.transforms.add_missing.seed')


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


def load_run_config(run_dir):
    """The config a run was launched with, as hydra snapshot it into run_dir/.hydra/config.yaml
    before the run's own code started running -- available for a finished run, and just as much
    for a run's own outputdir mid-training. None if not found/readable."""
    path = os.path.join(run_dir, '.hydra', 'config.yaml')
    if not os.path.exists(path):
        return None
    try:
        return OmegaConf.load(path)
    except Exception as e:
        logging.error(f'[MILESTONE] Could not read {path}: {e}')
        return None


def _val_sampling(cfg):
    """The settings that determine which val windows a run scores, normalised so that "sampling
    off" and a run from before training.sampling existed both mean "the whole val set" (None)."""
    sampling = _cfg_get_path(cfg, 'training.sampling')
    if sampling is None or not sampling.get('enabled', False) or \
            (sampling.get('val_fraction', None) is None and sampling.get('val_windows', None) is None):
        return None
    # The val budget depends on train_alpha (the balanced pass), its split on val_alpha (null =
    # train_alpha). Runs from before the split into train_alpha/val_alpha have a single 'alpha'.
    train_alpha = sampling.get('train_alpha', sampling.get('alpha', None))
    val_alpha = sampling.get('val_alpha', None)
    val_alpha = train_alpha if val_alpha is None else val_alpha
    if sampling.get('val_windows', None) is not None:  # an absolute size: train_alpha no longer matters
        return {'val_windows': sampling.get('val_windows'), 'val_alpha': val_alpha,
                'val_hole_copies': bool(sampling.get('val_hole_copies', sampling.get('hole_copies', False)))}
    return {'train_alpha': train_alpha, 'val_alpha': val_alpha,
            'val_fraction': sampling.get('val_fraction'),
            'val_hole_copies': bool(sampling.get('val_hole_copies', sampling.get('hole_copies', False)))}


def check_equivalence(run_dir, reference_dir):
    """Mismatches (human-readable strings) between run_dir's and reference_dir's config, in the
    fields that affect eval-RMSE comparability (see _EQUIVALENCE_FIELDS). A config that can't be
    read on either side comes back as one mismatch entry explaining why, rather than an empty
    (falsely reassuring) list."""
    run_cfg = load_run_config(run_dir)
    ref_cfg = load_run_config(reference_dir)
    if run_cfg is None or ref_cfg is None:
        missing = run_dir if run_cfg is None else reference_dir
        return [f"{missing}'s saved config (.hydra/config.yaml) could not be read -- cannot "
                f"verify it used the same dataset/seeds as the other run."]
    mismatches = []
    for field in _EQUIVALENCE_FIELDS:
        this_val = _cfg_get_path(run_cfg, field)
        ref_val = _cfg_get_path(ref_cfg, field)
        if this_val != ref_val:
            mismatches.append(f'{field}: this run={this_val!r} vs reference run={ref_val!r}')
    if _val_sampling(run_cfg) != _val_sampling(ref_cfg):
        mismatches.append(f'val set (training.sampling): this run={_val_sampling(run_cfg)!r} vs '
                          f'reference run={_val_sampling(ref_cfg)!r} (None = whole val set)')
    return mismatches


def find_report_file(run_dir):
    """The file holding this run's per-epoch eval-RMSE history: training_losses.txt for a
    single-dataset run, or -- for a chronos_disk dataset.group run, which writes one file per
    dataset instead of a single training_losses.txt (see main_fillmissing.py's
    _report_filename) -- any one training_losses_*.txt, since columns 0-3 (the overall
    ave_loss/rmse train/eval, not per-dataset) are written identically to every one of them.
    None if run_dir has neither."""
    plain = os.path.join(run_dir, 'training_losses.txt')
    if os.path.exists(plain):
        return plain
    per_dataset = sorted(glob.glob(os.path.join(run_dir, 'training_losses_*.txt')))
    return per_dataset[0] if per_dataset else None


def read_eval_rmse_curve(run_dir, print_every=None):
    """(epochs, rmse) of every evaluated epoch in run_dir, as parallel np.ndarrays in epoch
    order. None if there is no report file yet, or it has no ave_rmse_eval column (index 3).

    print_every: training.print_every of the run that wrote the file -- governs which epoch
    number each row is (see below). Read from run_dir's own config when not given.
    """
    path = find_report_file(run_dir)
    if path is None:
        return None
    losses = read_training_losses(path)
    if losses.shape[1] < 4 or losses.shape[0] == 0:
        return None
    rmse = losses[3].to_numpy(dtype=float)

    if print_every is None:
        cfg = load_run_config(run_dir)
        print_every = int(_cfg_get_path(cfg, 'training.print_every', 1) or 1) if cfg is not None else 1

    # The eval loop only runs on ith_epoch % print_every == 0, and additionally skips
    # ith_epoch == start_epoch -- which is epoch 1 for a run that was never resumed, the only
    # case this recovers exactly: print_every == 1 -> rows are epochs 2, 3, 4, ...; print_every
    # p > 1 -> epoch 1 already fails ith_epoch % p == 0, so rows are epochs p, 2p, 3p, ... A run
    # resumed from a checkpoint (start_epoch > 1) breaks this mapping the same way it already
    # did before this module existed -- not something this function tries to detect or repair.
    n = len(rmse)
    row_epochs = (np.arange(n) + 2) if print_every == 1 else ((np.arange(n) + 1) * print_every)
    return row_epochs, rmse


def raw_best(run_dir):
    """This run's best checkpoint, straight from disk: {'epoch', 'rmse'} = model_epoch<N>'s own
    'epoch'/'ave_rmse_eval' -- the actual model that was kept (checkpoint selection already
    applied whatever min_delta the run trained with), not necessarily the curve's raw argmin.
    None if there's no such checkpoint, or it doesn't carry ave_rmse_eval."""
    ckpt_path = find_checkpoint_file(run_dir)
    if ckpt_path is None:
        return None
    data = torch.load(ckpt_path, map_location='cpu')
    if 'ave_rmse_eval' not in data or 'epoch' not in data:
        return None
    return {'epoch': int(data['epoch']), 'rmse': float(data['ave_rmse_eval'])}


def _confirm_replace(description, assume_yes, tag='[MILESTONE]'):
    """Warn that `description` is about to replace an entry that was already recorded, and --
    unless assume_yes -- ask before doing it. Replacing is destructive (the old number becomes
    unrecoverable), so the prompt defaults to No, not Yes: only an explicit 'y' replaces; Enter,
    anything else, or no stdin, keeps the existing entry instead. Returns True if the replace
    should go ahead."""
    logging.warning(f'{tag} {description} was already recorded.')
    if assume_yes:
        logging.warning(f'{tag} Replacing it with the newly computed one.')
        return True
    try:
        answer = input(f'{tag} Replace it with the newly computed one? [y/N]: ').strip().lower()
    except (EOFError, OSError):
        logging.warning(f'{tag} No interactive input available -- keeping the existing entry.')
        return False
    if answer not in ('y', 'yes'):
        logging.info(f'{tag} Keeping the existing entry (declined).')
        return False
    return True
