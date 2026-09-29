"""
Compare a training run against a reference run (two architectures, or two settings of one), any
time -- the same comparison a run makes at the end of training when training.comparison is set in
conf_missing.yaml (see DISK/utils/run_comparison.py for the method):

1. Learning progression: the epochs both runs have in common, cut into --bins equal slices
   (default 10; same N evals per slice for both runs). Per slice: each run's median eval RMSE and
   cumulative FLOPs, and the run relative to the reference; notable slices (first better, better
   from here to the end, reached the reference's best level and at what FLOPs change, each run's
   best single eval) are marked. Printed, and saved as a
   TSV next to the run, spreadsheet-ready (an existing one for the same reference/bins is only
   replaced after confirmation, or with -y). Plus an overlay plot of both eval curves.

2. Final quality: paired difference of test RMSE, window by window over the same test windows
   and holes, with a bootstrap 95% CI -- if both runs have been tested.

Usage:
    python -m DISK.compare_runs <reference_run> <run> [--bins 10] [--x flops|step|samples|epoch]
        [--test-ref <test_dir>] [--test-run <test_dir>] [--out compare.png] [-y]

Runs are training output dirs (results/models/<type>/train/<run>). Test dirs default to
results/models/<type>/test/test_<run>, the test script's naming.
"""
import argparse
import logging
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from DISK.utils import milestone, run_comparison as rc


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('reference_run')
    parser.add_argument('run')
    parser.add_argument('--bins', default=None, help='Number of equal bins (default 10).')
    parser.add_argument('--x', choices=list(rc.X_LABELS), default='flops', help='x-axis of the overlay plot.')
    parser.add_argument('--test-ref', default=None)
    parser.add_argument('--test-run', default=None)
    parser.add_argument('--out', default=None, help='Plot path (default: compare_vs_<reference>.png in the run dir).')
    parser.add_argument('-y', '--yes', action='store_true', help='Replace an existing identical comparison without asking.')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    ref_name, run_name = (os.path.basename(os.path.abspath(r)) for r in (args.reference_run, args.run))

    mismatches = milestone.check_equivalence(args.run, args.reference_run)
    if mismatches:
        print('WARNING: the runs do not share the same val set, so their eval curves are not on identical holes:')
        for m in mismatches:
            print(f'  {m}')

    # 1. Learning progression
    if args.bins is None:
        bins = rc.DEFAULT_BINS
    elif ',' in args.bins or '.' in args.bins:
        bins = [float(f) for f in args.bins.split(',') if f]
    else:
        bins = int(args.bins)
    entry = rc.binned_comparison(args.run, args.reference_run, bins=bins)
    print('\n' + rc.format_table(entry, run_name))
    path = rc.save_table(args.run, entry, assume_yes=args.yes)
    print(f'table: {path}' if path else 'table: existing TSV kept')

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, run in ((ref_name, args.reference_run), (run_name, args.run)):
        xs, rmse = rc.load_curve(run, args.x)
        ax.plot(xs, rmse, label=name, linewidth=1.0, alpha=0.8)
    if args.x == entry['axis']:  # bin edges are on the table's axis (epochs, or samples when epochs differ)
        for r in entry['rows']:
            ax.axvline(r[f"{entry['axis']}_end"], color='grey', linewidth=0.4, alpha=0.5)
    ax.set_xlabel(rc.X_LABELS[args.x])
    ax.set_ylabel('eval RMSE')
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis='y')
    out = args.out or os.path.join(args.run, f'compare_vs_{ref_name}.png')
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f'plot: {out}')

    # 2. Final quality
    print('\n== Test RMSE, paired over windows ==')
    try:
        rows_ref = rc.load_test_rows(args.test_ref or rc.default_test_dir(args.reference_run), args.reference_run)
        rows_run = rc.load_test_rows(args.test_run or rc.default_test_dir(args.run), args.run)
        r = rc.paired_test_difference(rows_ref, rows_run)
    except ValueError as e:
        print(f'skipped: {e}')
        return
    if r['same_holes'] < 1:
        print(f'WARNING: only {100 * r["same_holes"]:.1f}% of paired rows have the same hole length -- '
              f'the two test runs may not have used the same holes (test seed / dataset).')
    lo, hi = r['ci']
    verdict = 'better' if hi < 0 else 'worse' if lo > 0 else 'not significantly different'
    print(f'reference {ref_name}: {r["rmse_reference"]:.6f}')
    print(f'run       {run_name}: {r["rmse_run"]:.6f}')
    print(f'run vs reference: {100 * r["rel_diff"]:+.2f}% [95% CI {100 * lo:+.2f}%, {100 * hi:+.2f}%] -> {verdict} '
          f'({r["n_windows"]} windows, {r["n_rows"]} window x repeat rows)')


if __name__ == '__main__':
    main()
