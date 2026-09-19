"""
Standalone dataset-difficulty probe.

For each dataset given on the command line, this:
  1. loads that dataset's own missingness statistics (proba_missing /
     proba_missing_length -- either embedded in the h5 file's metadata group, or
     the sibling CSVs for legacy npz datasets),
  2. runs the clean ('_w-0-nans') supervised test split through the SAME transform pipeline
     used at train/eval time (ViewInvariant -> AddMissing_LengthProba -> NormalizeCube, per
     init_transforms()'s standard order and conf_missing.yaml/conf_test.yaml's defaults),
  3. computes the linear-interpolation baseline in that normalized space (no model, no
     training, no tsv results),
  4. reports RMSE / MPJPE binned by hole length, per dataset -- directly comparable across
     datasets since every sample is normalized into the same [-1,1]^3 cube.

This deliberately does NOT go through hydra / main_fillmissing.py / test_fillmissing.py --
it only reuses the low-level pieces (ViewInvariant, AddMissing_LengthProba, NormalizeCube,
compute_interp, find_holes, load_datasets) so it can run directly against a dataset directory.

Usage:
    python DISK/dataset_difficulty.py --datasets bogna_60_stride30_300Hz_to_60Hz_flatten_z \
        rat7M_60_stride30_30Hz_to_30Hz_like_in_paper_seq CalMS21_task_1_stride30_length60_30Hz_to_30Hz \
        --n-repeat 3 --outdir results/big_picture/dataset_difficulty
"""
import os
import argparse
import bisect
import logging

import h5py
import numpy as np
import pandas as pd
import tqdm

from DISK.utils.utils import read_constant_file, read_constants_from_h5, load_proba_from_h5, \
    compute_interp, find_holes
from DISK.utils.transforms import AddMissing_LengthProba, NormalizeCube, ViewInvariant
from DISK.utils.dataset_utils import load_datasets
from DISK.test_fillmissing import get_data_paths

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def load_proba_tables(data_dir, data_file, ext):
    """Mirrors main_fillmissing.py's h5-metadata-then-CSV-fallback loading."""
    proba_df, length_proba_df = None, None
    if ext == 'h5' and os.path.exists(data_file):
        with h5py.File(data_file, 'r') as h5f:
            if 'metadata' in h5f and len(h5f['metadata'].keys()) > 0:
                target_config = list(h5f['metadata'].keys())[0]
                proba_df, length_proba_df = load_proba_from_h5(data_file, config_name=target_config)

    if proba_df is None or length_proba_df is None:
        p_missing_path = os.path.join(data_dir, 'proba_missing.csv')
        p_length_path = os.path.join(data_dir, 'proba_missing_length.csv')
        if os.path.exists(p_missing_path) and os.path.exists(p_length_path):
            proba_df = pd.read_csv(p_missing_path)
            length_proba_df = pd.read_csv(p_length_path)
        else:
            raise FileNotFoundError(
                f'No missingness stats found for this dataset: no h5 metadata and no '
                f'{p_missing_path} / {p_length_path}')
    return proba_df, length_proba_df


def set_epoch(eval_ds, epoch):
    for d in getattr(eval_ds, 'datasets', [eval_ds]):
        d.set_epoch(epoch)


def compute_dataset_difficulty(name, basedir, seed=42, n_repeat=3):
    # pad=(1, 1) is not configurable: it's what guarantees every hole has a valid
    # linear-interpolation anchor on both sides (see the skip below), so RMSE/MPJPE are
    # computed over every drawn hole with nothing dropped at the sequence boundary.
    pad = (1, 1)
    data_dir, data_file, constant_file_path, ext = get_data_paths(basedir, name)

    if os.path.exists(constant_file_path):
        ds_constants = read_constant_file(constant_file_path)
    elif ext == 'h5' and os.path.exists(data_file):
        ds_constants = read_constants_from_h5(data_file)
    else:
        raise ValueError(f'Neither constants.py nor dataset found for {name}')

    proba_df, length_proba_df = load_proba_tables(data_dir, data_file, ext)

    # Mirrors init_transforms()'s standard pipeline order and defaults (conf_missing.yaml /
    # conf_test.yaml: viewinvariant: true, normalize: false, normalizecube: true):
    #   ViewInvariant -> AddMissing_LengthProba -> NormalizeCube
    # ViewInvariant must run first (on the clean, hole-free sequence) since it uses an SVD
    # over all keypoints at the sequence's middle frame to rotate the pose into a canonical
    # facing direction -- this is the actual space the model trains/evaluates in, so RMSE
    # computed here is directly comparable across datasets without an analysis-only scale.
    viewinvariant = ViewInvariant(proba=1, divider=ds_constants.DIVIDER, verbose=0,
                                   index_frame=int(ds_constants.SEQ_LENGTH / 2), outputdir='')
    addmissing = AddMissing_LengthProba(
        length_proba_df, list(ds_constants.KEYPOINTS), proba_df,
        indep_keypoints=True, pad=pad, seed=seed,
        proba=1, divider=ds_constants.DIVIDER, verbose=0, outputdir='',
    )
    normalizecube = NormalizeCube(proba=1, divider=ds_constants.DIVIDER, verbose=0, outputdir='')

    train_ds, val_ds, test_ds = load_datasets(
        dataset_name=name, dataset_constants=ds_constants, dataset_type='supervised',
        suffix='_w-0-nans', root_path=basedir, transform=[viewinvariant, addmissing, normalizecube],
    )
    eval_ds = test_ds if test_ds is not None and len(test_ds) > 0 else val_ds
    if eval_ds is None or len(eval_ds) == 0:
        raise ValueError(f'No usable test/val split for {name} (w-0-nans)')
    n_train_samples = len(train_ds) if train_ds is not None else 0

    n_dim = ds_constants.DIVIDER

    # so a sample's underlying keypoint list is looked up per-index (heterogeneous configs
    # like bogna_*_flatten_z carry a different keypoint set per underlying sub-dataset)
    sub_datasets = getattr(eval_ds, 'datasets', [eval_ds])
    cumulative_sizes = getattr(eval_ds, 'cumulative_sizes', [len(eval_ds)])

    def keypoints_for(idx):
        d_idx = bisect.bisect_right(cumulative_sizes, idx)
        return list(getattr(sub_datasets[d_idx], 'keypoint_names', ds_constants.KEYPOINTS))

    rows = []
    # holes placed per sample draw (n_missing controls keypoints-per-loop-iteration, not
    # holes-per-sample -- AddMissing_LengthProba's internal while-loop can place 0, 1, or
    # several hole+gap pairs across one sequence; see disk-n-missing-not-hole-count memory)
    hole_count_rows = []
    for i_repeat in range(n_repeat):
        set_epoch(eval_ds, i_repeat)
        for idx in tqdm.trange(len(eval_ds), desc=f'{name} [repeat {i_repeat}]'):
            sample = eval_ds[idx]
            kp_names = keypoints_for(idx)

            data_with_holes_np = sample['X'].numpy()[None]       # (1, T, K, D)
            full_data_np = sample['x_supp'].numpy()[None]        # (1, T, K, D)
            mask_holes_np = sample['mask_holes'].numpy()[None]   # (1, T, K)

            holes = find_holes(mask_holes_np[0], kp_names, indep=True)
            if len(holes) == 0:
                hole_count_rows.append(dict(dataset=name, repeat=i_repeat, sample_index=idx,
                                             n_holes=0))
                continue

            linear_interp_data = compute_interp(data_with_holes_np, mask_holes_np, kp_names, n_dim)
            sq_err = np.sum((linear_interp_data - full_data_np) ** 2, axis=3)          # (1, T, K)
            euclidean = np.sqrt(sq_err)

            for start, length, kpname in holes:
                # pad=(1, 1) guarantees start != 0 and start+length < T, so every hole
                # has a valid linear-interpolation anchor on both sides -- nothing to drop here.
                k = kp_names.index(kpname)
                rmse = float(np.sqrt(np.mean(sq_err[0, start:start + length, k])))
                mpjpe = float(np.mean(euclidean[0, start:start + length, k]))
                rows.append(dict(dataset=name, repeat=i_repeat, sample_index=idx,
                                  keypoint=kpname, hole_length=length,
                                  rmse=rmse, mpjpe=mpjpe))

            hole_count_rows.append(dict(dataset=name, repeat=i_repeat, sample_index=idx,
                                         n_holes=len(holes)))

    df = pd.DataFrame(rows)
    hole_count_df = pd.DataFrame(hole_count_rows)
    return df, hole_count_df, n_train_samples


def summarize(df):
    return (df.groupby('dataset')
              .agg(n_holes=('rmse', 'size'),
                   mean_hole_length=('hole_length', 'mean'),
                   rmse_mean=('rmse', 'mean'),
                   mpjpe_mean=('mpjpe', 'mean'))
              .reset_index()
              .sort_values('rmse_mean', ascending=False))


def summarize_hole_counts(hole_count_df):
    """Per-dataset mean holes-per-sample-draw (n_missing is keypoints-per-loop-iteration, NOT
    holes-per-sample -- see disk-n-missing-not-hole-count memory)."""
    out = (hole_count_df.groupby('dataset')
             .agg(n_sample_draws=('n_holes', 'size'),
                  holes_per_sample_mean=('n_holes', 'mean'),
                  n_holes_drawn=('n_holes', 'sum'))
             .reset_index())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--datasets', nargs='+', required=True, help='dataset names (folder under datasets/)')
    parser.add_argument('--basedir', default=os.getcwd(), help='project root containing datasets/ (default: cwd)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-repeat', type=int, default=3, help='independent hole draws per sample')
    parser.add_argument('--outdir', default='results/big_picture/dataset_difficulty')
    parser.add_argument('--name', default='ranking', help='basename for the ranking TSV (written as <name>.tsv)')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    all_dfs = []
    all_hole_count_dfs = []
    n_train_samples_rows = []
    for name in args.datasets:
        logger.info(f'--- {name} ---')
        try:
            df, hole_count_df, n_train_samples = compute_dataset_difficulty(
                name, args.basedir, seed=args.seed, n_repeat=args.n_repeat)
        except Exception as e:
            logger.error(f'Skipping {name}: {e}')
            continue
        all_hole_count_dfs.append(hole_count_df)
        n_train_samples_rows.append(dict(dataset=name, n_train_samples=n_train_samples))
        if len(df) == 0:
            logger.warning(f'No holes computed for {name}, skipping')
            continue
        all_dfs.append(df)

    if not all_dfs:
        logger.error('No dataset produced results.')
        return

    full_df = pd.concat(all_dfs, ignore_index=True)
    overall = summarize(full_df)

    hole_count_df = pd.concat(all_hole_count_dfs, ignore_index=True)
    overall = overall.merge(summarize_hole_counts(hole_count_df), on='dataset', how='left')
    overall = overall.merge(pd.DataFrame(n_train_samples_rows), on='dataset', how='left')

    # one ranking TSV across all datasets, with what matters for comparing difficulty:
    # the RMSE/MPJPE difficulty score, how many holes it's based on, and their typical length
    # (per-dataset hole-length-binned profiles aren't written anymore -- that's what the
    # hist_length_original_vs_fake plots from create_proba_missing_files.py are for)
    ranking_cols = ['dataset', 'rmse_mean', 'mpjpe_mean', 'mean_hole_length',
                     'n_holes', 'holes_per_sample_mean', 'n_train_samples']
    ranking = overall[ranking_cols].round(4)
    ranking_path = os.path.join(args.outdir, f'{args.name}.tsv')
    ranking.to_csv(ranking_path, sep='\t', index=False)

    pd.set_option('display.width', 160)
    logger.info('\nDifficulty ranking (linear-interp RMSE in ViewInvariant+NormalizeCube '
                'space, higher = harder):\n' + ranking.to_string(index=False))
    logger.info(f'\nSaved {ranking_path}')


if __name__ == '__main__':
    main()
