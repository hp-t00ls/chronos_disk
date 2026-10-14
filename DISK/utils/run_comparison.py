"""
Comparing a training run against a reference run -- shared by the training loops (end of run,
training.comparison in conf_missing.yaml) and DISK/compare_runs.py (any two runs, any time).

Binned learning-curve comparison: the training both runs have in common is cut into `bins` equal
slices (or, if `bins` is a list, at those fractions of it). The axis is epochs when both runs
process the same number of train windows per epoch -- then both have the same number of evals (N)
in a slice -- and samples seen (windows drawn so far) otherwise (e.g. different epoch_fraction or
batch_size), so each row still compares equal amounts of training, N then differing between the
runs. In each slice, each run's eval RMSE is summarised by its median over its evals there, and
its cumulative training FLOPs at the end of the slice is reported next to it (cost stays
visible). Eval holes are fixed (the val set stays at epoch 0), so both runs are scored on
identical holes when they share the same val set (checked by milestone.check_equivalence).

A run that started from another run's checkpoint (a transfer, see DISK/utils/training_perfs.py)
is compared on its transfer part only: its curve starts at its own first epoch and total_flops_* is
that part's compute, pre-training excluded. Its best epoch is also given absolute (numbered from
scratch, like its checkpoints). A resumed run is not a transfer: it is compared on its whole training.

Results go to a TSV in the run dir, one per (reference_run, bins) --
comparison_vs_<reference>_<bins>bins.tsv, one row per bin, with the notable bins ("first better",
"better from here to the end", "reached reference best level ... for -X% FLOPs", each run's
best single eval) in its comment column. Recomputing
an existing one asks before replacing it (default No), unless assume_yes.
"""
import glob
import json
import logging
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd

from DISK.utils import milestone, training_perfs
from DISK.utils.utils import read_constant_file, read_constants_from_h5

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# chronos_disk runs launched before this logged train/eval RMSE per COORDINATE (divided by the
# number of missing coordinates, not keypoints) -- sqrt(D) smaller than the per-keypoint
# Euclidean RMSE every other model type and the test script use (see _rmse).
CHRONOS_RMSE_FIX = datetime(2026, 9, 24, 18, 45)

DEFAULT_BINS = 10

X_LABELS = {'flops': 'training FLOPs', 'step': 'training steps', 'samples': 'samples seen', 'epoch': 'epoch'}


def _launch_time(run_dir):
    """Start time of the run's last launch (its last config dump line in main_fillmissing.log)."""
    last = None
    log = os.path.join(run_dir, 'main_fillmissing.log')
    if os.path.exists(log):
        with open(log, errors='ignore') as f:
            for line in f:
                if "- {'network':" in line:
                    last = line
    return datetime.strptime(last[1:20], '%Y-%m-%d %H:%M:%S') if last else None


def legacy_rmse_scale(run_dir):
    """Factor turning run_dir's logged eval RMSE into per-keypoint Euclidean RMSE: sqrt(D) for a
    chronos_disk run launched before CHRONOS_RMSE_FIX, 1 otherwise. None if it can't be recovered
    exactly (a pre-fix run over datasets of different dimensionality)."""
    # Imported here: main_fillmissing imports this module.
    from DISK.main_fillmissing import get_data_paths
    cfg = milestone.load_run_config(run_dir)
    launched = _launch_time(run_dir)
    if cfg is None or cfg.network.type != 'chronos_disk' or launched is None or launched >= CHRONOS_RMSE_FIX:
        return 1.0
    names = list(cfg.dataset.group) if cfg.dataset.get('group') else [cfg.dataset.name]
    dividers = set()
    for name in names:
        _, data_file, constant_file, _ = get_data_paths(REPO_ROOT, name)
        consts = read_constant_file(constant_file) if os.path.exists(constant_file) else read_constants_from_h5(data_file)
        dividers.add(consts.DIVIDER)
    return float(np.sqrt(dividers.pop())) if len(dividers) == 1 else None


def run_stats(run_dir):
    """(steps_per_epoch, mean FLOPs/step). From training_perfs.json when the run has finished;
    otherwise from main_fillmissing.log, which a still-training run already has. hydra appends
    every launch in the same output dir to one log, so only the LAST launch (starting at its
    config dump line) is read. Either value is None if not found."""
    perfs = training_perfs.read(run_dir)
    if perfs is not None:
        # The run's own training (its 'transfer' part for a transfer run): the epochs its curve has.
        eff = training_perfs.own_training(perfs)
        curve = milestone.read_eval_rmse_curve(run_dir)
        if eff.get('total_steps_run') and eff.get('flops_per_step_avg') and curve is not None:
            # Older flat records: final_epoch only with early stopping, first_epoch assumed 1.
            final_epoch = eff.get('final_epoch') or int(curve[0][-1])
            epochs_run = final_epoch - eff.get('first_epoch', 1) + 1
            return eff['total_steps_run'] / epochs_run, float(eff['flops_per_step_avg'])
    log = os.path.join(run_dir, 'main_fillmissing.log')
    if not os.path.exists(log):
        return None, None
    steps_per_epoch, flops = None, []
    step_re, flop_re = re.compile(r'Step \d+/(\d+)'), re.compile(r'\] ([\d,]+) FLOPs/step')
    with open(log, errors='ignore') as f:
        for line in f:
            if "- {'network':" in line:  # a new launch starts: forget the previous one
                steps_per_epoch, flops = None, []
                continue
            m = step_re.search(line)
            if m:
                steps_per_epoch = int(m.group(1))
            m = flop_re.search(line)
            if m:
                flops.append(int(m.group(1).replace(',', '')))
    return steps_per_epoch, (float(np.mean(flops)) if flops else None)


def load_curve(run_dir, x):
    """(x values, eval RMSE on the per-keypoint scale) of every evaluated epoch of run_dir, x in
    epoch/step/samples/flops. Raises ValueError if the run has no curve or x can't be computed."""
    curve = milestone.read_eval_rmse_curve(run_dir)
    if curve is None:
        raise ValueError(f'No eval-RMSE history (training_losses*.txt) in {run_dir}')
    epochs, rmse = curve
    scale = legacy_rmse_scale(run_dir)
    if scale is None:
        logging.warning(f'{run_dir} is a chronos_disk run from before the RMSE fix over datasets of mixed '
                        f'dimensionality -- its eval RMSE (per coordinate) cannot be converted to per keypoint.')
    elif scale != 1.0:
        logging.info(f'{os.path.basename(run_dir)} logged per-coordinate eval RMSE (chronos_disk before the '
                     f'RMSE fix): multiplied by {scale:.3f} to put it on the per-keypoint scale.')
        rmse = rmse * scale
    if x == 'epoch':
        return epochs.astype(float), rmse
    steps_per_epoch, flops_per_step = run_stats(run_dir)
    if steps_per_epoch is None:
        raise ValueError(f'Could not find steps per epoch in {run_dir} (training_perfs.json or main_fillmissing.log)')
    steps = epochs * steps_per_epoch
    if x == 'step':
        return steps.astype(float), rmse
    if x == 'samples':
        return steps * float(milestone.load_run_config(run_dir).training.batch_size), rmse
    if flops_per_step is None:
        raise ValueError(f'No FLOPs/step measurement for {run_dir} -- use x=step')
    return steps * flops_per_step, rmse


def samples_per_epoch(run_dir):
    """Train windows the run processed per epoch (steps per epoch x batch size), from what it
    actually did (training_perfs.json or its log) -- not from settings, so older runs work too."""
    steps_per_epoch, _ = run_stats(run_dir)
    if steps_per_epoch is None:
        return None
    return steps_per_epoch * float(milestone.load_run_config(run_dir).training.batch_size)


def pre_training_epochs(run_dir):
    """Epochs of pre-training a transfer run started from (0 for any other run, resumed or not):
    its curve's epochs are counted from its own start, so its absolute epoch numbers are these
    plus the curve's."""
    perfs = training_perfs.read(run_dir)
    return perfs['pre_training']['final_epoch'] if perfs is not None and 'transfer' in perfs else 0


def _dataset_mismatches(run_dir, reference_dir):
    run_cfg, ref_cfg = milestone.load_run_config(run_dir), milestone.load_run_config(reference_dir)
    if run_cfg is None or ref_cfg is None:
        return []
    return [f'{f}: run={milestone._cfg_get_path(run_cfg, f)!r} vs reference={milestone._cfg_get_path(ref_cfg, f)!r}'
            for f in ('dataset.name', 'dataset.group')
            if milestone._cfg_get_path(run_cfg, f) != milestone._cfg_get_path(ref_cfg, f)]


def bin_edges(bins):
    """Bin edges as fractions of the shared epochs, from 0 to 1: `bins` equal slices if it is an
    int, else the given fractions (strictly between 0 and 1, increasing) with 0 and 1 added."""
    if isinstance(bins, int):
        return [round(k / bins, 6) for k in range(bins + 1)]
    inner = sorted(float(f) for f in bins)
    if not inner or inner[0] <= 0 or inner[-1] >= 1 or len(set(inner)) != len(inner):
        raise ValueError(f'bin edges must be distinct fractions strictly between 0 and 1, got {list(bins)}')
    return [0.0] + inner + [1.0]


def binned_comparison(run_dir, reference_dir, bins=DEFAULT_BINS):
    """Binned median eval RMSE of run_dir vs reference_dir over their shared training (see module
    docstring). Slices are cut on epochs when both runs process the same number of train windows
    per epoch, and on samples seen (windows drawn so far) otherwise, so each row compares equal
    amounts of training. Returns {'reference_run', 'axis', 'bin_edges', 'rows', 'first_better_bin',
    'better_from_bin', 'best_eval_run', 'best_eval_reference', 'reference_best_bin',
    'reference_best_bin_rmse', 'reached_reference_best_bin', 'reached_flops_change'} -- rows one dict
    per bin; first_better_bin is the first bin where this run's median is below the reference's,
    better_from_bin the bin from which it stays below until the last bin; best_eval_* the lowest
    single eval of each run within the shared range ({'rmse', 'epoch', 'bin'} -- a lucky epoch can set
    it, the bin medians are the robust view); reference_best_bin the bin where the reference's median
    is lowest (its last bin whenever it improves to the end) and reference_best_bin_rmse that median;
    reached_reference_best_bin the first bin where this run's median is at or below it (None if
    never) and reached_flops_change this run's cumulative FLOPs there relative to the reference's at
    its best bin (-0.5 = half the compute)."""
    for m in _dataset_mismatches(run_dir, reference_dir):
        logging.warning(f'[COMPARISON] The two runs train on different data -- {m}')
    spe_run, spe_ref = samples_per_epoch(run_dir), samples_per_epoch(reference_dir)
    axis = 'epoch'
    if spe_run is not None and spe_ref is not None and abs(spe_run / spe_ref - 1) > 0.01:
        axis = 'samples'
        logging.info(f'[COMPARISON] Epochs differ between the runs ({spe_run:.0f} vs {spe_ref:.0f} train windows '
                     f'per epoch): slicing on samples seen instead of epochs.')
    ep_run, r_run = load_curve(run_dir, axis)
    ep_ref, r_ref = load_curve(reference_dir, axis)

    def cumulative_flops(run):
        try:
            return load_curve(run, 'flops')[0]
        except ValueError:
            return None
    fl_run, fl_ref = cumulative_flops(run_dir), cumulative_flops(reference_dir)
    offset_run, offset_ref = pre_training_epochs(run_dir), pre_training_epochs(reference_dir)

    fractions = bin_edges(bins)
    edges = np.array(fractions) * min(ep_run.max(), ep_ref.max())
    n_bins = len(edges) - 1
    rows = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        sel_run, sel_ref = (ep_run > lo) & (ep_run <= hi), (ep_ref > lo) & (ep_ref <= hi)
        med_run = float(np.median(r_run[sel_run])) if sel_run.any() else None
        med_ref = float(np.median(r_ref[sel_ref])) if sel_ref.any() else None
        rows.append({'bin': i + 1, 'fraction_end': fractions[i + 1], f'{axis}_end': float(hi),
                     'n_evals_run': int(sel_run.sum()), 'n_evals_reference': int(sel_ref.sum()),
                     'total_flops_run': float(fl_run[sel_run][-1]) if fl_run is not None and sel_run.any() else None,
                     'total_flops_reference': float(fl_ref[sel_ref][-1]) if fl_ref is not None and sel_ref.any() else None,
                     'median_eval_rmse_run': med_run, 'median_eval_rmse_reference': med_ref,
                     'rmse_vs_reference': (med_run / med_ref - 1) if med_run is not None and med_ref is not None else None})
        fl_r, fl_f = rows[-1]['total_flops_run'], rows[-1]['total_flops_reference']
        rows[-1]['flops_vs_reference'] = (fl_r / fl_f - 1) if fl_r is not None and fl_f else None
    better = [r['rmse_vs_reference'] is not None and r['rmse_vs_reference'] < 0 for r in rows]
    first_better = next((r['bin'] for r, b in zip(rows, better) if b), None)
    better_from = None
    for i in range(n_bins - 1, -1, -1):
        if not better[i]:
            break
        better_from = rows[i]['bin']

    # Lowest single eval of each run within the shared range, with its epoch and bin.
    epochs_run, epochs_ref = milestone.read_eval_rmse_curve(run_dir)[0], milestone.read_eval_rmse_curve(reference_dir)[0]

    def best_eval(x, rmse, epochs, offset):
        in_range = np.where(x <= edges[-1])[0]
        i = in_range[np.argmin(rmse[in_range])]
        best = {'rmse': float(rmse[i]), 'epoch': int(epochs[i]) + offset,
                'bin': int(np.clip(np.searchsorted(edges, x[i], side='left'), 1, n_bins))}
        if offset:  # a transfer: epoch is numbered from scratch, relative_epoch from its own start
            best['relative_epoch'] = int(epochs[i])
        return best
    best_run = best_eval(ep_run, r_run, epochs_run, offset_run)
    best_ref = best_eval(ep_ref, r_ref, epochs_ref, offset_ref)

    # The level to reach: the reference's best bin median (its last bin if it improves to the end).
    ref_medians = [r['median_eval_rmse_reference'] for r in rows]
    valid = [i for i, v in enumerate(ref_medians) if v is not None]
    ref_best_bin = min(valid, key=lambda i: ref_medians[i]) + 1 if valid else None
    target = ref_medians[ref_best_bin - 1] if ref_best_bin else None
    reached = next((r['bin'] for r in rows if target is not None and r['median_eval_rmse_run'] is not None
                    and r['median_eval_rmse_run'] <= target), None)
    flops_change = None
    if reached is not None:
        f_run, f_ref = rows[reached - 1]['total_flops_run'], rows[ref_best_bin - 1]['total_flops_reference']
        flops_change = (f_run / f_ref - 1) if f_run is not None and f_ref else None

    notes = {i: [] for i in range(1, n_bins + 1)}
    if first_better is not None:
        notes[first_better].append('first better than reference')
    if better_from is not None:
        notes[better_from].append('better from here to the end')
    notes[best_ref['bin']].append(f"reference best eval RMSE {best_ref['rmse']:.6f} ({_epoch_label(best_ref)})")
    notes[best_run['bin']].append(f"run best eval RMSE {best_run['rmse']:.6f} ({_epoch_label(best_run)})")
    if reached is not None:
        notes[reached].append(f'reached reference best level ({target:.6f}, its bin {ref_best_bin})'
                              + (f' for {100 * flops_change:+.1f}% FLOPs' if flops_change is not None else ''))
    for r in rows:
        r['comment'] = '; '.join(notes[r['bin']])
    return {'reference_run': os.path.abspath(reference_dir), 'axis': axis, 'bin_edges': fractions, 'rows': rows,
            'first_better_bin': first_better, 'better_from_bin': better_from,
            'best_eval_run': best_run, 'best_eval_reference': best_ref,
            'reference_best_bin': ref_best_bin, 'reference_best_bin_rmse': target,
            'reached_reference_best_bin': reached, 'reached_flops_change': flops_change,
            'pre_training_epochs_run': offset_run, 'pre_training_epochs_reference': offset_ref}


def _epoch_label(best):
    """'epoch N', plus the epoch counted from its own start for a transfer run."""
    return f"epoch {best['epoch']}" + (f", relative {best['relative_epoch']}" if 'relative_epoch' in best else '')


def format_table(entry, run_name='run'):
    """Human-readable table of a binned_comparison entry."""
    fmt = lambda v: '-' if v is None else f'{v:.6f}'
    fmt_fl = lambda v: '-' if v is None else f'{v:.3g}'
    n_bins = len(entry['rows'])
    equal = entry['bin_edges'] == bin_edges(n_bins)
    axis = entry['axis']
    span = 'the shared epochs' if axis == 'epoch' else 'the shared samples seen (epochs differ between the runs)'
    lines = [f"Median eval RMSE per bin ({n_bins} equal bins of {span})" if equal else
             f"Median eval RMSE per bin ({n_bins} bins of {span}, edges at fractions {entry['bin_edges'][1:-1]})",
             f"  run:       {run_name}",
             f"  reference: {os.path.basename(entry['reference_run'])}",
             f"  best eval RMSE (lowest single eval, within the shared training): "
             f"reference {fmt(entry['best_eval_reference']['rmse'])} ({_epoch_label(entry['best_eval_reference'])}, "
             f"bin {entry['best_eval_reference']['bin']}) | run {fmt(entry['best_eval_run']['rmse'])} "
             f"({_epoch_label(entry['best_eval_run'])}, bin {entry['best_eval_run']['bin']}), "
             f"{100 * (entry['best_eval_run']['rmse'] / entry['best_eval_reference']['rmse'] - 1):+.1f}% vs reference",
             *[f"  {who} is a transfer: compared on its transfer part only (its curve and FLOPs start after "
               f"{n} epochs of pre-training, which are not counted)"
               for who, n in (('run', entry['pre_training_epochs_run']), ('reference', entry['pre_training_epochs_reference']))
               if n],
             f"  n: number of evals (epochs) inside the bin, i.e. the N of each median (run/ref when they differ)",
             f"  flops_run / flops_ref: cumulative training FLOPs of each run at the end of the bin (its transfer "
             f"part only, for a transfer run)",
             f"  run / reference: median eval RMSE inside the bin",
             f"  rmse vs ref / flops vs ref: run relative to reference (negative = lower eval RMSE / fewer FLOPs)",
             f"{'bin':>4} {axis:>9} {'n':>7} {'flops_run':>10} {'flops_ref':>10} "
             f"{'run':>10} {'reference':>10} {'rmse vs ref':>11} {'flops vs ref':>12}  comment"]
    for r in entry['rows']:
        rel = '-' if r['rmse_vs_reference'] is None else f"{100 * r['rmse_vs_reference']:+.1f}%"
        rel_fl = '-' if r.get('flops_vs_reference') is None else f"{100 * r['flops_vs_reference']:+.1f}%"
        n = r['n_evals_run'] if r['n_evals_run'] == r['n_evals_reference'] else f"{r['n_evals_run']}/{r['n_evals_reference']}"
        x_end = f"{r['epoch_end']:.0f}" if axis == 'epoch' else f"{r['samples_end']:.3g}"
        lines.append(f"{r['bin']:>4} {x_end:>9} {n:>7} {fmt_fl(r['total_flops_run']):>10} "
                     f"{fmt_fl(r['total_flops_reference']):>10} {fmt(r['median_eval_rmse_run']):>10} "
                     f"{fmt(r['median_eval_rmse_reference']):>10} {rel:>11} {rel_fl:>12}  {r['comment']}")
    reached, best_bin = entry['reached_reference_best_bin'], entry['reference_best_bin']
    flops = entry['reached_flops_change']
    lines.append(f"reached the reference's best level ({fmt(entry['reference_best_bin_rmse'])}, its bin {best_bin} median) "
                 f"in bin {reached}, i.e. within the first {100 * entry['rows'][reached - 1]['fraction_end']:.0f}% "
                 f"of the shared training"
                 + (f", for {100 * flops:+.1f}% FLOPs ({fmt_fl(entry['rows'][reached - 1]['total_flops_run'])} vs "
                    f"{fmt_fl(entry['rows'][best_bin - 1]['total_flops_reference'])} for the reference at its bin {best_bin})"
                    if flops is not None else "")
                 if reached else "never reached the reference's best level within the shared training")
    lines.append(f"first better in bin: {entry['first_better_bin']} | better from bin {entry['better_from_bin']} "
                 f"to the end" if entry['better_from_bin'] else
                 f"first better in bin: {entry['first_better_bin']} | not better at the end of the shared training")
    return '\n'.join(lines)


def save_table(run_dir, entry, assume_yes=False):
    """Writes the entry's rows as a TSV next to the run and returns its path -- or None if a TSV for
    the same reference and bins already exists and replacing it was declined (asked, default No,
    unless assume_yes)."""
    edges = entry['bin_edges']
    tag = f'{len(edges) - 1}bins' if edges == bin_edges(len(edges) - 1) else \
        'edges_' + '-'.join(f'{f:g}' for f in edges[1:-1])
    name = f"comparison_vs_{os.path.basename(entry['reference_run'])}_{tag}.tsv"
    path = os.path.join(run_dir, name)
    if os.path.exists(path) and not milestone._confirm_replace(f'{path}', assume_yes, tag='[COMPARISON]'):
        return None
    pd.DataFrame(entry['rows']).to_csv(path, sep='\t', index=False)
    return path


def resolve_reference(_cfg, basedir, outputdir):
    """training.comparison.reference_run as an absolute path, after the same-val-set check (asks
    Y/n on a mismatch, before any slow dataset loading). None if unset, missing or declined."""
    comparison_cfg = _cfg.training.get('comparison', None) or {}
    reference_run = comparison_cfg.get('reference_run', None)
    if not reference_run:
        return None
    reference_run = reference_run if os.path.isabs(reference_run) else os.path.join(basedir, reference_run)
    if not os.path.isdir(reference_run):
        logging.error(f'[COMPARISON] training.comparison.reference_run does not exist: {reference_run}. Skipping.')
        return None
    mismatches = milestone.check_equivalence(outputdir, reference_run)
    if mismatches:
        logging.warning('[COMPARISON] This run and the reference run do not share the same val set -- '
                        'their eval curves are not scored on identical holes:')
        for m in mismatches:
            logging.warning(f'[COMPARISON]   {m}')
        try:
            answer = input('[COMPARISON] Compare against this reference run anyway? [Y/n]: ').strip().lower()
        except (EOFError, OSError):
            logging.warning('[COMPARISON] No interactive input available -- skipping the comparison.')
            return None
        if answer not in ('', 'y', 'yes'):
            logging.info('[COMPARISON] Skipping the comparison (declined).')
            return None
    logging.info(f'[COMPARISON] Will compare against {reference_run} at the end of training.')
    return reference_run


def reached_reference_targets(_cfg, reference_run):
    """training.comparison.save_reached: eval-RMSE thresholds, as factors of the reference run's
    best eval RMSE (1.10 = within 10% of it, 0.90 = 10% below it), at which training keeps a
    checkpoint the first time it gets there. [{'factor', 'threshold'}], loosest first; [] if off,
    no reference, or the reference's best can't be read on this run's RMSE scale."""
    factors = (_cfg.training.get('comparison', None) or {}).get('save_reached', None)
    if reference_run is None or not factors:
        return []
    best, scale = milestone.raw_best(reference_run), legacy_rmse_scale(reference_run)
    if best is None or scale is None:
        logging.error(f'[COMPARISON] Cannot read the best eval RMSE of {reference_run} -- '
                      f'training.comparison.save_reached is skipped.')
        return []
    reference_rmse = best['rmse'] * scale
    targets = [{'factor': float(f), 'threshold': reference_rmse * float(f)}
               for f in sorted(factors, reverse=True)]
    logging.info(f'[COMPARISON] Reference best eval RMSE {reference_rmse:.6f} (epoch {best["epoch"]}): a '
                 f'checkpoint is kept the first time eval RMSE reaches '
                 + ', '.join(f'{t["factor"]:.2f}x ({t["threshold"]:.6f})' for t in targets))
    return targets


def write_end_of_run(_cfg, outputdir, reference_run):
    """End-of-training hook: binned comparison against reference_run (if any), logged and saved as
    a TSV in outputdir. Needs this run's training_perfs.json already written. Never blocks on input."""
    if reference_run is None:
        return
    comparison_cfg = _cfg.training.get('comparison', None) or {}
    try:
        bins = comparison_cfg.get('bins', None)
        bins = DEFAULT_BINS if bins is None else (int(bins) if isinstance(bins, int) else list(bins))
        entry = binned_comparison(outputdir, reference_run, bins=bins)
    except ValueError as e:
        logging.error(f'[COMPARISON] Could not compare against {reference_run}: {e}')
        return
    for line in format_table(entry, os.path.basename(outputdir)).split('\n'):
        logging.info(f'[COMPARISON] {line}')
    logging.info(f'[COMPARISON] table saved to {save_table(outputdir, entry, assume_yes=True)}')


# ---- final quality: paired test comparison --------------------------------------------------

def default_test_dir(run_dir):
    run_dir = os.path.abspath(run_dir)
    return os.path.join(os.path.dirname(os.path.dirname(run_dir)), 'test', f'test_{os.path.basename(run_dir)}')


def load_test_rows(test_dir, run_dir):
    """Per-window test RMSE of run_dir's model: one row per (repeat, id_sample)."""
    files = sorted(glob.glob(os.path.join(test_dir, 'total_metrics_repeat-*.tsv')))
    if not files:
        raise ValueError(f'No total_metrics_repeat-*.tsv in {test_dir} -- run the test script first.')
    dfs = []
    for f in files:
        df = pd.read_csv(f, sep='\t')
        df['repeat'] = int(re.search(r'repeat-(\d+)', f).group(1))
        dfs.append(df)
    df = pd.concat(dfs)
    df = df[df['id_hole'] == -1]
    # A test dir can hold several models (test_fillmissing's `checkpoints` list): keep this run's.
    if df['method_param'].nunique() > 1:
        df = df[df['method_param'].astype(str).str.endswith(os.path.basename(os.path.abspath(run_dir)))]
    return df.set_index(['repeat', 'id_sample'])[['RMSE', 'length_hole']]


def paired_test_difference(rows_ref, rows_run, n_boot=5000, seed=0):
    """Test RMSE of run vs reference, paired over windows, with a bootstrap 95% CI over windows
    (holes of one window are not independent, so windows are the unit)."""
    both = rows_ref.join(rows_run, lsuffix='_ref', rsuffix='_run', how='inner')
    if len(both) == 0:
        raise ValueError('The two test results share no (repeat, id_sample) rows.')
    same_holes = float(np.mean(both['length_hole_ref'] == both['length_hole_run']))
    per_window = both.groupby(level='id_sample')[['RMSE_ref', 'RMSE_run']].mean()
    ref, run = per_window['RMSE_ref'].to_numpy(), per_window['RMSE_run'].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(ref), size=(n_boot, len(ref)))
    rel = run[idx].mean(axis=1) / ref[idx].mean(axis=1) - 1
    return {'n_windows': len(ref), 'n_rows': len(both), 'same_holes': same_holes,
            'rmse_reference': ref.mean(), 'rmse_run': run.mean(), 'rel_diff': run.mean() / ref.mean() - 1,
            'ci': (np.percentile(rel, 2.5), np.percentile(rel, 97.5))}
