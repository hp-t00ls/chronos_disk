"""
Data side of training and evaluation.

load_datasets picks a dataset's h5 file (dataset_w-0-nans / w-all-nans) and builds its train/val/test datasets:
SupervisedDataset (fixed windows), TimeAugDataset (random crops of whole recordings: length, rate and start),
FullLengthDataset / ImputeDataset (whole recordings, for impute_dataset.py). ParentDataset assembles one sample
(transforms, hole mask, target mask, normalisation outputs). Samplers and sampling maths balance the datasets
of a group (training.sampling); chronos_collate_fn turns a batch of windows into one row per keypoint with
group_ids for chronos_disk.
"""
import functools
import zlib
import bisect
import time
import json
import multiprocessing as mp

import torch
from torch.utils import data
import numpy as np
from scipy.spatial.distance import pdist
import os
import importlib.util
import logging
from tqdm import tqdm
import re
import pandas as pd
from pathlib import Path
import h5py

from DISK.utils.coordinates_utils import f2m, create_skeleton_plot, create_seq_plot
from DISK.utils.transforms import transform_x
from DISK.utils.utils import find_holes
from DISK.models.graph import Graph

def create_dataset_summary(dataset_path, file_format='npz'):
    """
    Generate and save a summary TSV file for a dataset.
    
    Args:
        dataset_path: Path to directory containing the files
        file_format: Format of the dataset files ('npz' or 'h5')
    """
    dataset_path = Path(dataset_path)
    dataset_name = dataset_path.name
    data_list = []
    
    if not dataset_path.exists():
        logging.error(f"Dataset path does not exist: {dataset_path}")
        return
 
    if file_format == 'npz':
        filename_pattern = re.compile(r"^(.*)_dataset_(.*)\.npz$")
        for file_path in dataset_path.glob("*.npz"):
            match = filename_pattern.match(file_path.name)
            if not match: continue
            
            split_name, variant = match.groups()
            try:
                data = np.load(file_path)
                X = data['X']
                
                mean_length = f"{data['lengths'].mean():.2f}" if 'lengths' in data else f"{X.shape[1]:.2f}"
                missing_mask = np.any(np.isnan(X), axis=2) 
                missing_prop = np.sum(missing_mask) / (X.shape[0] * X.shape[1]) if X.shape[0] > 0 else 0.0
 
                data_list.append({
                    'Split': split_name, 'Variant': variant, 'Config': 'N/A',
                    'Num_Samples': X.shape[0], 'Seq_Length': X.shape[1] if X.ndim > 1 else 0,
                    'Num_Features': X.shape[2] if X.ndim > 2 else 0,
                    'Mean_Length': mean_length, 'Missing_Proportion': missing_prop
                })
            except Exception as e:
                logging.error(f"Error reading {file_path.name}: {e}")
 
    config_keypoints = {}  # config_name -> list of keypoint names, for the legend printed below
    if file_format == 'h5':
        for h5_path in dataset_path.glob('dataset_w-*-nans.h5'):
            variant = h5_path.stem.replace('dataset_', '')
            try:
                with h5py.File(h5_path, 'r') as h5f:
                    # Added fulllength splits to the tuple loop
                    for split in ('train', 'val', 'test', 'fulllength_train', 'fulllength_val', 'fulllength_test'):
                        if split not in h5f: continue
                        for config_name in h5f[split].keys():
                            grp = h5f[split][config_name]

                            if config_name not in config_keypoints and 'keypoints' in grp.attrs:
                                try:
                                    config_keypoints[config_name] = json.loads(grp.attrs['keypoints'])
                                except (TypeError, ValueError):
                                    pass

                            if split.startswith('fulllength_'):
                                # One X_i/time_i pair per raw source file (create_dataset.py's
                                # _append_to_h5_partition, is_full_length=True) -- not a single
                                # stacked 'X' array like the windowed splits below, so counting
                                # them doubles as this config's file count for this split. Full
                                # recordings aren't nan-count-filtered (that only applies to the
                                # windowed chop), so missing_prop is computed for real here
                                # regardless of variant, rather than the w-0-nans shortcut below.
                                file_idxs = sorted(int(k.split('_', 1)[1]) for k in grp.keys() if k.startswith('X_'))
                                if not file_idxs:
                                    continue
                                lengths, missing_props = [], []
                                for i in file_idxs:
                                    x_i = grp[f'X_{i}']  # shape (K, T_i, C)
                                    lengths.append(x_i.shape[1])
                                    missing_props.append(np.mean(np.isnan(x_i[..., 0])))
                                data_list.append({
                                    'Split': split, 'Variant': variant, 'Config': config_name,
                                    'Num_Samples': len(file_idxs), 'Seq_Length': None, 'Num_Features': None,
                                    'Mean_Length': f"{np.mean(lengths):.2f}",
                                    'Missing_Proportion': float(np.mean(missing_props)),
                                })
                                continue

                            if 'X' not in grp: continue
                            X = grp['X'] # Shape: (N, K, T, C)
                            N, K, T, C = X.shape
                            mean_len = f"{grp['lengths'][:].mean():.2f}" if 'lengths' in grp else f"{T:.2f}"

                            # Compute missing proportion
                            if variant == 'w-0-nans':
                                missing_prop = 0.0
                            else:
                                x_coords = X[..., 0]
                                missing_prop = np.sum(np.isnan(x_coords)) / (N * K * T) if N > 0 else 0.0

                            data_list.append({
                                'Split': split, 'Variant': variant, 'Config': config_name,
                                'Num_Samples': N, 'Seq_Length': T, 'Num_Features': C,
                                'Mean_Length': mean_len, 'Missing_Proportion': missing_prop,
                            })
            except Exception as e:
                logging.error(f"Error reading {h5_path.name}: {e}")
 
    # Process dataframe
    df = pd.DataFrame(data_list)
    if df.empty:
        logging.warning(f"No data found for dataset: {dataset_name}")
        return
 
    df.sort_values(by=['Split', 'Variant', 'Config'], inplace=True)
    cols_to_use = ['Split', 'Variant', 'Config', 'Num_Samples', 'Mean_Length', 'Missing_Proportion']

    # Config is only informative when the dataset actually mixes keypoint sets (e.g. data_salad).
    # For a single-config dataset it's the same value on every row, so drop it from what's
    # printed/written -- note this is display-only: the underlying h5 group is still named
    # 'skeleton_00' (load_proba_from_h5 and friends default to that name), this doesn't rename it.
    single_config = df['Config'].nunique() <= 1
    display_cols = [c for c in cols_to_use if not (single_config and c == 'Config')]

    # Log and print summary
    summary_header = f"Dataset: {dataset_name}"
    summary_divider = "=" * len(summary_header)
    summary_table = df[display_cols].to_string(index=False)

    logging.info(summary_header)
    logging.info(summary_divider)
    for line in summary_table.split('\n'):
        logging.info(line)
    logging.info("")

    # Keypoint legend: printed once per unique config (not once per Split/Variant row, which
    # would repeat the same list many times over) -- this is what actually distinguishes configs
    # from each other when a dataset was built from heterogeneous skeletons (e.g. data_salad).
    legend_lines = []
    if config_keypoints:
        legend_lines.append("Config keypoints:" if not single_config else "Keypoints:")
        for config_name in sorted(config_keypoints):
            kps = config_keypoints[config_name]
            prefix = '' if single_config else f'[{config_name}] '
            legend_lines.append(f"  {prefix}{len(kps)} keypoints: {', '.join(str(k) for k in kps)}")
        for line in legend_lines:
            logging.info(line)
        logging.info("")

    # Save TSV
    output_path = dataset_path / f'{dataset_name}_SUMMARY.tsv'
    with open(output_path, 'w') as f:
        f.write(f"Dataset: {dataset_name}\n")
        df[display_cols].to_csv(f, sep='\t', index=False)
        if legend_lines:
            f.write("\n" + "\n".join(legend_lines) + "\n")
 
    logging.info(f"Created: {output_path}")
 
def _warn_skipped_configs(suffix, split_name, skipped_configs):
    if not skipped_configs:
        return
    names = ', '.join(f'{c} ({reason})' for c, reason in skipped_configs)
    logging.warning(
        f"[load_datasets] suffix='{suffix}' split='{split_name}': "
        f"the following configs contributed ZERO samples and are silently excluded "
        f"from this dataset: {names}"
    )

def _leaf_datasets(dataset):
    """The actual datasets under `dataset`, however deeply ConcatDatasets are nested: a
    dataset.group run is a ConcatDataset of one ConcatDataset per group entry (h5 files give one
    dataset per skeleton config), so a single level of unwrapping misses them."""
    if dataset is None:
        return []
    if hasattr(dataset, 'datasets'):
        return [leaf for ds in dataset.datasets for leaf in _leaf_datasets(ds)]
    return [dataset]

def close_h5_handles(dataset):
    for ds in _leaf_datasets(dataset):
        if hasattr(ds, 'close'):
            ds.close()

def set_dataset_epoch(dataset, epoch):
    """
    Tell every ParentDataset backing `dataset` (a single dataset, or ConcatDatasets of them nested
    at any depth, e.g. one per entry in dataset.group) which epoch of *this* training run is
    starting, so seeded transforms draw the epoch-specific-but-reproducible holes described in
    ParentDataset.set_epoch. No-op for datasets that don't support it (nothing seeded, or a
    dataset_type without ParentDataset underneath).
    """
    for ds in _leaf_datasets(dataset):
        if hasattr(ds, 'set_epoch'):
            ds.set_epoch(epoch)

def dataset_shares(sizes, alpha):
    """Share of the draws each dataset gets under temperature sampling: proportional to
    n_i ** alpha (alpha=1: proportional to size, 0: equal; None is treated as 1)."""
    w = np.array(sizes, dtype=float) ** (1.0 if alpha is None else alpha)
    return w / w.sum()


def balanced_pass(sizes, alpha):
    """Number of draws in one "balanced pass" over datasets of the given sizes: K times the power
    mean of order alpha of their sizes. alpha=1 (or None) or a single dataset: sum(sizes), one
    plain pass over every window; alpha -> 0: K times the geometric mean."""
    sizes = np.array(sizes, dtype=float)
    if alpha is None or alpha == 1 or len(sizes) == 1:
        return int(sizes.sum())
    if alpha == 0:
        return int(round(len(sizes) * np.exp(np.log(sizes).mean())))
    return int(round(len(sizes) * np.mean(sizes ** alpha) ** (1.0 / alpha)))


def capped_draws(n_draws, shares, sizes, max_copy_pct):
    """Draws per dataset in an epoch of n_draws split by `shares`, with at most max_copy_pct % of a
    dataset's draws being repeats of its windows (training.sampling.train_max_copy_pct): dataset i
    gets min(share_i * n_draws, size_i / (1 - max_copy_pct / 100)) -- 50 = each window drawn at most
    twice, 0 = at most once. What a capped dataset gives up is dropped, not given to the others, so
    the epoch gets shorter."""
    if max_copy_pct is None:
        return [int(round(sh * n_draws)) for sh in shares]
    if not 0 <= max_copy_pct < 100:
        raise ValueError(f'training.sampling.train_max_copy_pct must be in [0, 100) or null, got {max_copy_pct}')
    return [int(min(round(sh * n_draws), size / (1 - max_copy_pct / 100))) for sh, size in zip(shares, sizes)]


def allocate_budget(budget, shares, capacities):
    """Split `budget` items across datasets in proportion to `shares`, each capped at its capacity.
    What a capped dataset can't take is NOT given to the others -- that would hand it to the
    biggest dataset and undo the balance -- so the total can come out below `budget`."""
    return [int(min(round(budget * sh), cap)) for sh, cap in zip(shares, capacities)]


class FixedSubsetSampler(data.Sampler):
    """
    Sampler over a ConcatDataset (laid out as consecutive blocks of `dataset_sizes`) that takes a
    FIXED random subset of `counts[i]` indices from block i, drawn once from `seed` and yielded in
    index order every epoch -- for validation: eval runs on the exact same windows each time (its
    curve stays comparable across epochs), and a huge dataset in a dataset.group doesn't dominate
    eval cost or the eval metric.
    scored[i] > counts[i] (training.sampling.val_hole_copies): block i is read scored[i] times in total
    -- all of its subset once, then again as copies 1, 2, ... (HoleCopiesDataset indices
    copy * total + index, each copy with its own fixed holes), the last copy covering only the
    remainder -- so a small dataset reaches exactly its val share without repeating identical inputs.
    """
    def __init__(self, dataset_sizes, counts, seed=0, scored=None):
        generator = torch.Generator().manual_seed(seed)
        offsets = np.cumsum([0] + list(dataset_sizes)[:-1]).tolist()
        perms = [offset + torch.randperm(n, generator=generator) for offset, n in zip(offsets, dataset_sizes)]
        blocks = [perm[:min(n, c)] for perm, n, c in zip(perms, dataset_sizes, counts)]
        total = int(sum(dataset_sizes))
        for perm, block, s in zip(perms, list(blocks), scored or counts):
            remaining, copy = int(s) - len(block), 1
            while remaining > 0:
                take = min(len(perm), remaining)
                blocks.append(copy * total + perm[:take])
                remaining, copy = remaining - take, copy + 1
        self.indices = torch.cat(blocks).sort().values.tolist()

    def __len__(self):
        return len(self.indices)

    def __iter__(self):
        return iter(self.indices)

class CopyNumberingSampler(data.Sampler):
    """
    Wraps a sampler that can repeat indices within an epoch (WeightedRandomSampler with
    replacement) and numbers the repeats: the k-th time window i comes up in the epoch it is
    yielded as HoleCopiesDataset index k * total + i, so every repeat gets its own holes
    (training.sampling.train_hole_copies). The first draw (k = 0) keeps the window's usual holes.
    Deterministic given the wrapped sampler's (seeded) order.
    """
    def __init__(self, sampler, total):
        self.sampler, self.total = sampler, int(total)

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        seen = {}
        for index in self.sampler:
            k = seen.get(index, 0)
            seen[index] = k + 1
            yield k * self.total + index


class PerDatasetDrawSampler(data.Sampler):
    """
    Sampler over a ConcatDataset (laid out as consecutive blocks of `dataset_sizes`) that draws
    exactly counts[i] windows of block i per epoch, shuffled together -- used instead of
    WeightedRandomSampler when training.sampling.train_max_copy_pct caps the draws (capped_draws).
    Block i is drawn as passes over fresh random permutations of its windows, so a window repeats
    only once the whole block has been drawn: a dataset drawn c times out of n windows has exactly
    max(0, c - n) repeats (the fewest possible), which is what the cap counts. A new order every
    epoch, deterministic given the generator.
    """
    def __init__(self, dataset_sizes, counts, generator):
        self.sizes, self.counts, self.generator = list(dataset_sizes), list(counts), generator

    def __len__(self):
        return sum(self.counts)

    def __iter__(self):
        offset, blocks = 0, []
        for n, c in zip(self.sizes, self.counts):
            if n and c:
                passes = -(-c // n)
                blocks.append(offset + torch.cat([torch.randperm(n, generator=self.generator)
                                                  for _ in range(passes)])[:c])
            offset += n
        order = torch.cat(blocks)
        return iter(order[torch.randperm(len(order), generator=self.generator)].tolist())


class HoleCopiesDataset(data.Dataset):
    """
    A dataset whose windows can be read several times, each copy with its own holes
    (training.sampling.train_hole_copies / val_hole_copies): index copy * len(dataset) + i is window i of `dataset`, drawn
    with hole key copy (copy 0 = the window's usual holes). Holes are keyed by window, so without
    this a repeated window is an identical input -- in validation only a re-weighting, in training
    no new example; distinct holes make each copy a new one. Indices come from FixedSubsetSampler
    (validation) or CopyNumberingSampler (training).
    Nested ConcatDatasets (dataset.group, per-config splits) are resolved down to the window's own
    dataset, whose __getitem__ receives the copy number.
    """
    def __init__(self, dataset):
        self.dataset = dataset
        self.n = len(dataset)

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        copy, index = divmod(int(index), self.n)
        dataset = self.dataset
        while isinstance(dataset, data.ConcatDataset):
            i = bisect.bisect_right(dataset.cumulative_sizes, index)
            index -= dataset.cumulative_sizes[i - 1] if i > 0 else 0
            dataset = dataset.datasets[i]
        return dataset.__getitem__(index, copy=copy)


def load_datasets(dataset_name, dataset_constants, suffix='', dataset_type='supervised',
                   root_path='', file_format=None, return_per_config=False, time_aug=None, real_gaps_windows=None,
                   **kwargs):
    """
    Supports both legacy .npz files and new hierarchical .h5 files.
    :param file_format: 'h5', 'npz', or None (auto-detects based on file existence)
    :param time_aug: None, or TimeAugDataset's keyword arguments (min_length, max_length, min_rate,
        seed): the training split is then cut from the full recordings at every draw
        (feed_data.time_aug); validation and test keep their fixed windows. h5 'supervised' only.
    """
    data_path = os.path.join(root_path, 'datasets', dataset_name)
    
    # Auto-detect format if not explicitly passed
    if file_format is None:
        if os.path.exists(os.path.join(data_path, f'dataset{suffix}.h5')) or os.path.exists(os.path.join(data_path, 'dataset_w-0-nans.h5')):
            file_format = 'h5'
        else:
            file_format = 'npz'

    if file_format == 'h5':
        h5_filename = f'dataset{suffix}.h5' if os.path.exists(os.path.join(data_path, f'dataset{suffix}.h5')) else f'dataset{suffix.replace("_", "")}.h5'
        h5_path = os.path.join(data_path, h5_filename)

        def get_h5_datasets(split_name, DatasetClass, path=None):
            path = path or h5_path
            datasets = []
            skipped_configs = []
            if os.path.exists(path):
                with h5py.File(path, 'r') as f:
                    if split_name in f:
                        for config_name in f[split_name].keys():
                            grp = f[split_name][config_name]
                            if len(grp.keys()) == 0:
                                skipped_configs.append((config_name, 'empty group'))
                                continue
                            ds = DatasetClass(path, dataset_constants, group_name=f"{split_name}/{config_name}", **kwargs)
                            if len(ds) > 0:
                                datasets.append(ds)
                            else:
                                skipped_configs.append((config_name, 'zero samples'))
            return datasets, skipped_configs

        if dataset_type == 'supervised':
            if time_aug:
                # feed_data.real_gaps with time_aug: the full recordings WITH their real missing values (w-all-nans): they stay
                # NaN (masked input, no loss) instead of being cut out, so a recording is not split at every gap
                train_path = os.path.join(data_path, 'dataset_w-all-nans.h5') if time_aug.get('real_gaps') else None
                if train_path is not None and not os.path.exists(train_path):
                    raise FileNotFoundError(f'feed_data.real_gaps needs {train_path}')
                train_ds_list, train_skipped = get_h5_datasets(
                    'fulllength_train', functools.partial(TimeAugDataset, **time_aug), path=train_path)
            elif real_gaps_windows is not None:
                # feed_data.real_gaps.min_observed_frames, fixed windows: the fixed training windows of dataset_w-all-nans.h5 (real missing
                # values kept: masked in the input, no loss), those with >= min_observed_frames of frames observed;
                # validation and test keep the gap-free windows
                train_ds_list, train_skipped = get_h5_datasets(
                    'train', functools.partial(SupervisedDataset, min_observed=real_gaps_windows),
                    path=os.path.join(data_path, 'dataset_w-all-nans.h5'))
            else:
                train_ds_list, train_skipped = get_h5_datasets('train', SupervisedDataset)
            val_ds_list, val_skipped = get_h5_datasets('val', SupervisedDataset)
            test_ds_list, test_skipped = get_h5_datasets('test', SupervisedDataset)

            _warn_skipped_configs(suffix, 'train', train_skipped)
            _warn_skipped_configs(suffix, 'val', val_skipped)
            _warn_skipped_configs(suffix, 'test', test_skipped)

            train_dataset = data.ConcatDataset(train_ds_list) if train_ds_list else None
            val_dataset = data.ConcatDataset(val_ds_list) if val_ds_list else None
            test_dataset = data.ConcatDataset(test_ds_list) if test_ds_list else None

            if return_per_config:
                return train_dataset, val_dataset, test_dataset, train_ds_list

        elif dataset_type == 'full_length':
            train_ds_list, train_skipped = get_h5_datasets('fulllength_train', FullLengthDataset)
            val_ds_list, val_skipped = get_h5_datasets('fulllength_val', FullLengthDataset)
            test_ds_list, test_skipped = get_h5_datasets('fulllength_test', FullLengthDataset)
            _warn_skipped_configs(suffix, 'fulllength_train', train_skipped)
            _warn_skipped_configs(suffix, 'fulllength_val', val_skipped)
            _warn_skipped_configs(suffix, 'fulllength_test', test_skipped)

            train_dataset = data.ConcatDataset(train_ds_list) if train_ds_list else None
            val_dataset = data.ConcatDataset(val_ds_list) if val_ds_list else None
            test_dataset = data.ConcatDataset(test_ds_list) if test_ds_list else None

            if return_per_config:
                return train_dataset, val_dataset, test_dataset, test_ds_list
            
        elif dataset_type == 'impute':
            train_ds_list, train_skipped = get_h5_datasets('fulllength_train', ImputeDataset)
            val_ds_list, val_skipped = get_h5_datasets('fulllength_val', ImputeDataset)
            test_ds_list, test_skipped = get_h5_datasets('fulllength_test', ImputeDataset)
            
            _warn_skipped_configs(suffix, 'fulllength_train', train_skipped)
            _warn_skipped_configs(suffix, 'fulllength_val', val_skipped)
            _warn_skipped_configs(suffix, 'fulllength_test', test_skipped)
            
            train_dataset = data.ConcatDataset(train_ds_list) if train_ds_list else None
            val_dataset = data.ConcatDataset(val_ds_list) if val_ds_list else None
            test_dataset = data.ConcatDataset(test_ds_list) if test_ds_list else None
        else:
            raise ValueError(f'[load_datasets] dataset_type = {dataset_type} not recognized for H5.')

    else:
        if time_aug:
            raise ValueError('feed_data.time_aug needs the h5 dataset format (full recordings in fulllength_train)')
        # --- LEGACY NPZ PIPELINE ---
        def get_npz_dataset(DatasetClass, filename):
            filepath = os.path.join(data_path, filename)
            return DatasetClass(filepath, dataset_constants, **kwargs) if os.path.exists(filepath) else None

        if dataset_type == 'supervised':
            if real_gaps_windows is not None:
                # feed_data.real_gaps.min_observed_frames, fixed windows: as in the h5 branch above
                train_path = os.path.join(data_path, 'train_dataset_w-all-nans.npz')
                if not os.path.exists(train_path):
                    raise FileNotFoundError(f'feed_data.real_gaps needs {train_path}')
                train_dataset = SupervisedDataset(train_path, dataset_constants, min_observed=real_gaps_windows, **kwargs)
            else:
                train_dataset = get_npz_dataset(SupervisedDataset, f'train_dataset{suffix}.npz')
            test_dataset = get_npz_dataset(SupervisedDataset, f'test_dataset{suffix}.npz')
            val_dataset = get_npz_dataset(SupervisedDataset, f'val_dataset{suffix}.npz')
        elif dataset_type == 'full_length':
            train_dataset = get_npz_dataset(FullLengthDataset, f'train_fulllength_dataset{suffix}.npz')
            test_dataset = get_npz_dataset(FullLengthDataset, f'test_fulllength_dataset{suffix}.npz')
            val_dataset = get_npz_dataset(FullLengthDataset, f'val_fulllength_dataset{suffix}.npz')
        elif dataset_type == 'impute':
            train_dataset = get_npz_dataset(ImputeDataset, f'train_fulllength_dataset{suffix}.npz')
            test_dataset = get_npz_dataset(ImputeDataset, f'test_fulllength_dataset{suffix}.npz')
            val_dataset = get_npz_dataset(ImputeDataset, f'val_fulllength_dataset{suffix}.npz')
        else:
            raise ValueError(f'[load_datasets] dataset_type = {dataset_type} not recognized for NPZ.')

    return train_dataset, val_dataset, test_dataset

def parse_group_keypoints(grp, fallback_keypoints, n_keypoints):
    """Keypoint names of one h5 config group, forced to length n_keypoints (the tensor's K).

    Shared by ParentDataset (what a loaded dataset calls its keypoints) and read_h5_skeletons (what
    the file headers say before anything is loaded) so the two cannot disagree."""
    if 'keypoints' in grp.attrs:
        raw_kps = grp.attrs['keypoints']
        if isinstance(raw_kps, str):
            # keypoints is written as a JSON-encoded list (see json.dumps in create_dataset.py's
            # _append_to_h5_partition) -- parse it as JSON, not by naively splitting the raw string
            # on commas (which would mangle it into fragments like '["nose"', ' "left_ear"', ...).
            names = json.loads(raw_kps)
        else:
            names = [k.decode('utf-8') if isinstance(k, bytes) else str(k) for k in raw_kps]
    else:
        names = fallback_keypoints

    # SAFETY CLAMP: force the names list to perfectly match the tensor dimension K
    if len(names) != n_keypoints:
        names = names[:n_keypoints]
        while len(names) < n_keypoints:
            names.append(f'kp_{len(names)}')
    return names


def read_h5_skeletons(h5_path, dataset_constants, splits=('train', 'val')):
    """Distinct skeletons -- ordered tuples of keypoint names, the key create_dataset.py uses to tell
    h5 configs apart -- that a run loading `h5_path` would see, read from group attributes and array
    shapes alone: no dataset objects, no transforms, no sample reads.

    Mirrors load_datasets' selection (only the split groups it loads; empty and zero-sample groups
    skipped). The file's metadata/skeleton_NN groups are deliberately NOT used: they can outlive
    the split groups (a stale skeleton_01 sat in INH2B_FL2's metadata with no split referencing it)."""
    skeletons = set()
    with h5py.File(h5_path, 'r') as f:
        for split in splits:
            if split not in f:
                continue
            for config_name in f[split].keys():
                grp = f[split][config_name]
                if len(grp.keys()) == 0 or grp['X'].shape[0] == 0:
                    continue
                x_shape = grp['X'].shape
                n_keypoints = x_shape[1] if len(x_shape) > 2 else dataset_constants.N_KEYPOINTS
                skeletons.add(tuple(parse_group_keypoints(grp, dataset_constants.KEYPOINTS, n_keypoints)))
    return skeletons


class ParentDataset(data.Dataset):
    """Base of every dataset: reads a dataset file (h5, lazily, or legacy npz) and assembles one sample from
    a window of coordinates (T, K, D): runs the transform pipeline (holes, augmentation, normalisation), fills
    the holes with the placeholder and returns x (input), x_supp (ground truth), mask_holes (1 = hidden from the
    model), target_mask (1 = ground truth exists; real gaps 0, no loss) and what untransform needs."""
    def __init__(self,
                 file: str,
                 dataset_constants: object,
                 transform: list = None,
                 outputdir: str = '',
                 skeleton_file: str = None,
                 group_name: str = None,
                 label_type: str = None,
                 verbose: int = 0,
                 **kwargs
                 ):
        
        self.data_dict = {}
        self.file_path = file
        self.group_name = group_name
        # 'train' / 'val' / 'test' (or 'fulllength_train', ...): training-only augmentations key on it
        self.split = group_name.split('/', 1)[0] if group_name else os.path.basename(file).split('_', 1)[0]
        # Identity used to route this sample's loss back to the right dataset when several
        # datasets/configs are trained together (dataset.group): the outer dataset name (its
        # folder under datasets/) plus, for h5, the config sub-group within it, since a single
        # h5 file can hold several configs with different keypoint sets (see 'keypoints' in
        # grp.attrs below). group_name is f'{split_name}/{config_name}' for h5, None for npz --
        # npz has no config nesting, so its dataset_origin is just the dataset name.
        _dataset_name = os.path.basename(os.path.dirname(file)) if file else 'dataset'
        _config_name = group_name.split('/', 1)[1] if group_name and '/' in group_name else None
        self.dataset_origin = f'{_dataset_name}__{_config_name}' if _config_name else _dataset_name
        self.h5_file = None  # Worker-specific file handle for lazy loading
        self.is_lazy = False # Flag for downstream child classes
        self.keypoint_names = dataset_constants.KEYPOINTS
        # frames per second of this dataset's windows (network.rate_aware_time); TimeAugDataset overrides it per window
        self.frame_rate = float(getattr(dataset_constants, 'FREQ', 0) or 0)
        
        if file.endswith('.npz'):
            # --- LEGACY NPZ LOADING (EAGER) ---
            with np.load(file, allow_pickle=True) as data:
                self.data_dict = {key: data[key] for key in data.files}
            self.X = self.data_dict['X']
            self.n_keypoints = dataset_constants.N_KEYPOINTS
            self.keypoint_names = dataset_constants.KEYPOINTS
            self.mask = self.get_mask()
            
        elif file.endswith('.h5'):
            # --- NEW HDF5 LOADING (LAZY) ---
            self.is_lazy = True
            with h5py.File(file, 'r') as f:
                grp = f[group_name]
                
                if 'fulllength' in group_name:
                    # h5py returns group keys in lexicographic order (e.g. '0','1','10','100',...,
                    # '2',...), NOT numeric order -- sort by int value so position i really is
                    # file i, matching how _get_sample below re-derives the real key from position.
                    ds_indices = sorted(
                        (k.split('_')[1] for k in grp.keys() if k.startswith('X_')),
                        key=int,
                    )
                    self.fulllength_key_suffixes = ds_indices

                    if ds_indices:
                        self.dataset_len = len(ds_indices)
                        first_x_shape = grp[f'X_{ds_indices[0]}'].shape
                        self.n_keypoints = first_x_shape[0]
                        
                        time_list = [grp[f'time_{i}'][:] for i in ds_indices]
                        max_T = max(len(t) for t in time_list)
                        
                        padded_time = np.full((self.dataset_len, max_T), -1.0, dtype=np.float64)
                        for i, t in enumerate(time_list):
                            padded_time[i, :len(t)] = t
                            
                        self.data_dict['time'] = padded_time
                    else:
                        self.dataset_len = 0
                        self.n_keypoints = dataset_constants.N_KEYPOINTS
                        self.data_dict['time'] = np.array([])
                else:
                    # Standard Supervised Dataset
                    self.dataset_len = grp['X'].shape[0]
                    self.n_keypoints = grp['X'].shape[1] if len(grp['X'].shape) > 2 else dataset_constants.N_KEYPOINTS
                    
                    if 'lengths' in grp:
                        self.data_dict['lengths'] = grp['lengths'][:]

                self.keypoint_names = parse_group_keypoints(grp, dataset_constants.KEYPOINTS, self.n_keypoints)

        # Common attributes setup...
        # Note: If y and files are in HDF5, they should ideally be handled lazily too, 
        # but we preserve your original dictionary check logic here.
        if 'y' in self.data_dict.keys():
            self.y = self.data_dict['y']
        else:
            self.y = None
            
        if 'files' in self.data_dict.keys():
            self.files = self.data_dict['files']
        else:
            self.files = None
            
        self.divider = dataset_constants.DIVIDER
        self.seq_length = dataset_constants.SEQ_LENGTH
        self.original_divider = self.divider + 1 if dataset_constants.W_RESIDUALS else self.divider
        
        if skeleton_file is not None:
            self.skeleton_graph = Graph(file=skeleton_file, strategy='uniform', max_hop=1, dilation=1)
        else:
            self.skeleton_graph = None

        self.transform = transform
        self.outputdir = outputdir
        self.label_type = label_type
        self.verbose = verbose

        # Current epoch, relative to the start of *this* run (0 at epoch 1 of a from-scratch run,
        # also 0 at the first epoch after a checkpoint load, resetting on every resume). Exposed
        # to seeded transforms (e.g. AddMissing_LengthProba) via __getitem__ below, so two runs
        # that set the same seed draw identical holes at the same point in their own training,
        # regardless of where a resumed run's absolute epoch counter starts.
        # mp.Value lives in shared memory: DataLoader workers fork from this process, so a
        # set_epoch() call in the main process before each epoch is visible to every worker
        # without needing to rebuild the loader or its workers.
        self.epoch = mp.Value('i', 0)

    def set_epoch(self, epoch):
        self.epoch.value = int(epoch)

    def _get_sample(self, index: int):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError

    def get_mask(self):
        mask = ~np.isnan(self.X)
        return mask

    def __getitem__(self, index: int, **kwargs):
        sample = self._get_sample(index)
        timepoints = sample['x'].shape[0]

        x_coordinates = sample['x'].reshape((timepoints, self.n_keypoints, self.original_divider))[..., :self.divider]
        m = np.all(sample['m'].reshape((timepoints, self.n_keypoints, self.original_divider)), axis=-1)

        x_prev = np.array(x_coordinates)
        verbose_sample = self.verbose == 2 or (self.verbose == 1 and np.random.rand() < 1e-3)

        self.kwargs.update({'min_sample': self.min_per_sample[index],
                            'max_sample': self.max_per_sample[index],
                            'index': index,
                            'epoch': self.epoch.value,
                            'frame_rate': sample.get('frame_rate', self.frame_rate),  # normalize.cube.mode=local
                            'copy': kwargs.get('copy', 0),  # HoleCopiesDataset: which hole draw of this window
                            'split': self.split,
                            'keypoints': self.keypoint_names,  # of this skeleton, for ViewInvariant_smart
                            'verbose_sample': verbose_sample,
                            'fillvalue_coordinates': 0,
                            'skeleton_graph': self.skeleton_graph})
                            
        x_supp = None
        if self.transform is not None and len(self.transform) > 0:
            x_coordinates, x_supp, self.kwargs = transform_x(x_coordinates, self.transform, **self.kwargs)

        keypoint_names = self.keypoint_names
        subset = self.kwargs.get('subset_keypoints')  # SubsetKeypoints already removed the others from the coordinates
        if subset is not None:
            m = m[:, subset]
            keypoint_names = [name for name, kept in zip(keypoint_names, subset) if kept]
        keep = self.kwargs.get('keep_keypoints')  # DropKeypoints: the keypoints left in this training window
        if keep is not None:
            x_coordinates, m = x_coordinates[:, keep], m[:, keep]
            x_supp = tuple(xx[:, keep] for xx in x_supp)
            keypoint_names = [name for name, kept in zip(self.keypoint_names, keep) if kept]

        # Fill the holes with the given placeholder (0.0 for neural network)
        mask_holes = np.isnan(x_coordinates)[..., 0] 
        x_coordinates[mask_holes] = self.kwargs['fillvalue_coordinates']
        
        final_x = np.zeros((timepoints, x_coordinates.shape[1], self.divider))
        final_x[..., :x_coordinates.shape[-1]] = x_coordinates

        final_x = torch.from_numpy(final_x).type(torch.float)
        m = torch.from_numpy(m).type(torch.int)
        new_m = torch.from_numpy(mask_holes).type(torch.int)

        z = torch.from_numpy(sample['z']).type(torch.long)
        torch_index = torch.from_numpy(np.array([index])).type(torch.long)
        torch_min = torch.from_numpy(self.kwargs['min_sample']).type(torch.float)
        torch_max = torch.from_numpy(self.kwargs['max_sample']).type(torch.float)

        output = dict(X=final_x,
                      original_mask=m,
                      mask_holes=new_m,
                      length_seq=z,
                      index=torch_index,
                      min_sample=torch_min,
                      max_sample=torch_max,
                      keypoints=keypoint_names,
                      dataset_origin=self.dataset_origin,
                      frame_rate=torch.tensor([sample.get('frame_rate', self.frame_rate)], dtype=torch.float))

        if 'VI_angle' in self.kwargs:
            torch_angle = torch.from_numpy(np.array([self.kwargs['VI_angle']])).type(torch.float)
            torch_barycenter = torch.from_numpy(self.kwargs['VI_barycenter']).type(torch.float)
            output['VI_angle'] = torch_angle
            output['VI_barycenter'] = torch_barycenter
        if 'nc_offset' in self.kwargs:  # NormalizeCube local, for untransform
            output['nc_offset'] = torch.from_numpy(np.asarray(self.kwargs['nc_offset'])).type(torch.float64)
            output['nc_amplitude'] = torch.tensor(float(self.kwargs['nc_amplitude']), dtype=torch.float64)
        if 'rot_angle' in self.kwargs:  # RandomRotation, for untransform
            output['rot_angle'] = torch.tensor([self.kwargs['rot_angle']], dtype=torch.float)
        if 'location' in self.kwargs:  # Location, for the model's location embedding
            output['location'] = torch.from_numpy(self.kwargs['location']).type(torch.float)
        if 'mirrored' in self.kwargs:  # Mirror, for untransform
            output['mirrored'] = torch.tensor([self.kwargs['mirrored']], dtype=torch.bool)
        if 'scale_factor' in self.kwargs:  # ScaleJitter, for untransform
            output['scale_factor'] = torch.tensor([self.kwargs['scale_factor']], dtype=torch.float)

        if x_supp is not None and len(x_supp) > 0:
            # target_mask: 1 where the ground truth exists. Real missing values (feed_data.real_gaps) are
            # NaN in the target too: they stay masked in the input (mask_holes) but get no loss; NaN -> 0 here.
            # Training splits only: validation and test targets are unchanged.
            if str(self.split).endswith('train'):
                target_missing = np.isnan(x_supp[0]).any(axis=-1)
                output['target_mask'] = torch.from_numpy(~target_missing).type(torch.int)
                output['x_supp'] = torch.from_numpy(np.nan_to_num(x_supp[0], nan=0.0)).type(torch.float)
            else:
                output['x_supp'] = torch.from_numpy(x_supp[0]).type(torch.float)
            if len(x_supp) == 2:
                output['x_swap'] = torch.from_numpy(x_supp[1]).type(torch.float)
                output['swap'] = sample['swap']
            else:
                output['x_swap'] = torch.from_numpy(np.zeros_like(x_supp[0])).type(torch.float)
                output['swap'] = sample['swap']

        if 'i_file' in sample.keys():
            output['indices_file'] = sample['i_file']
            output['indices_pos'] = sample['i_pos']

        if self.label_type is not None and 'y' in sample and sample['y'] is not None:
            output['label'] = torch.from_numpy(sample['y']).type(torch.float)

        return output

    def close(self):
        if getattr(self, 'h5_file', None) is not None:
            self.h5_file.close()
            self.h5_file = None
            self.h5_group = None

class LazySampleStats:
    """
    Dynamically computes min/max per sample to avoid pre-computing across 
    the entire dataset or saving massive metadata arrays to disk.
    """
    def __init__(self, dataset, stat_type='min'):
        self.dataset = dataset
        self.stat_type = stat_type

    def __getitem__(self, index):
        # ParentDataset.__getitem__ calls _get_sample(index) right before querying this.
        # We read the cached '_last_x' to avoid reading from the disk a second time!
        if getattr(self.dataset, '_last_index', None) == index:
            x = self.dataset._last_x
        else:
            x = self.dataset._get_sample(index)['x']

        # x is shape (T, K, C). Calculate stat across Time (0) and Keypoints (1)
        with np.errstate(all='ignore'): # Ignore warnings for all-NaN slices
            if self.stat_type == 'min':
                val = np.nanmin(x, axis=(0, 1))
            else:
                val = np.nanmax(x, axis=(0, 1))
            
        return val[:self.dataset.divider]

    def __len__(self):
        return len(self.dataset)

class SupervisedDataset(ParentDataset):
    """The fixed windows of a split (60 frames, stride 30), from an h5 group or an npz file. min_observed
    (feed_data.real_gaps.min_observed_frames, fixed windows): keep only windows with at least that share of observed frames, from
    the w-all-nans file."""
    def __init__(self, file: str, dataset_constants: object, transform: list = None, skeleton_file: str = None, outputdir: str = '', verbose: int = 0,
                 min_observed=None, **kwargs):
        super(SupervisedDataset, self).__init__(
            file=file, 
            dataset_constants=dataset_constants, 
            transform=transform, 
            outputdir=outputdir, 
            skeleton_file=skeleton_file, 
            verbose=verbose, 
            **kwargs
        )
        
        if not self.is_lazy:
            # --- LEGACY NPZ INIT ---
            if 'lengths' in self.data_dict:
                self.len_seq = self.data_dict['lengths']
            else:
                self.len_seq = np.full((self.X.shape[0],), self.X.shape[1])

            subsample = self.X[np.random.choice(self.__len__(), min(1000, self.__len__()), replace=False)].reshape((-1, self.n_keypoints, self.original_divider))
            # nan-aware: w-all-nans windows keep their real missing values as NaN
            max_dist_bw_keypoints = np.nanmax(list(map(pdist, subsample))) if len(subsample) > 0 else 1.0

            self.max_dataset = np.max(np.nanmax(self.X, axis=(0, 1)).reshape((-1, self.original_divider)), axis=0)
            self.min_dataset = np.max(np.nanmin(self.X, axis=(0, 1)).reshape((-1, self.original_divider)), axis=0)
            self.min_per_sample = np.nanmin(self.X.reshape(self.X.shape[0], self.X.shape[1], self.n_keypoints, self.original_divider), axis=(1, 2))
            self.max_per_sample = np.nanmax(self.X.reshape(self.X.shape[0], self.X.shape[1], self.n_keypoints, self.original_divider), axis=(1, 2))
        else:
            # --- NEW HDF5 INIT ---
            self.len_seq = self.data_dict.get('lengths', np.full((self.dataset_len,), self.seq_length))
            
            with h5py.File(self.file_path, 'r') as f:
                grp = f[self.group_name]
                
                # Fetch global stats from attributes. If missing, approximate or default.
                if 'max_dataset' in grp.attrs:
                    self.max_dataset = grp.attrs['max_dataset']
                    self.min_dataset = grp.attrs['min_dataset']
                else:
                    logging.warning(f"Global max_dataset/min_dataset missing in {self.group_name} attributes. Using arbitrary bounds.")
                    self.max_dataset = np.ones(self.original_divider)
                    self.min_dataset = np.zeros(self.original_divider)
                
                if 'max_dist_bw_keypoints' in grp.attrs:
                    max_dist_bw_keypoints = grp.attrs['max_dist_bw_keypoints']
                else:
                    # Eagerly load a tiny subset (100 sequences) to approximate it safely
                    num_samples = grp['X'].shape[0]
                    idx = np.sort(np.random.choice(num_samples, min(100, num_samples), replace=False))
                    subsample = np.transpose(grp['X'][idx], (0, 2, 1, 3)).reshape(-1, self.n_keypoints, self.original_divider)
                    max_dist_bw_keypoints = np.max(list(map(pdist, subsample))) if len(subsample) > 0 else 1.0

            # Dynamic on-the-fly stat calculation wrappers
            self.min_per_sample = LazySampleStats(self, 'min')
            self.max_per_sample = LazySampleStats(self, 'max')

        # min_observed (feed_data.real_gaps.min_observed_frames, fixed windows): windows with real missing values are kept, but only those where at
        # least this share of the frames has an observed keypoint (a window inside a long fully-missing stretch has
        # nothing to impute). None = every window.
        self._valid = None
        if min_observed is not None:
            keep = []
            if self.is_lazy:
                with h5py.File(self.file_path, 'r') as f:
                    X = f[self.group_name]['X']                       # (windows, K, T, D)
                    n_windows = X.shape[0]
                    for a in range(0, n_windows, 4096):
                        frame_ok = ~np.isnan(X[a:a + 4096]).all(axis=(1, 3))  # (windows, T): any keypoint observed
                        keep.append(np.where(frame_ok.mean(axis=1) >= float(min_observed))[0] + a)
            else:
                n_windows = self.X.shape[0]                           # (windows, T, K * D)
                frame_ok = ~np.isnan(self.X).all(axis=2)
                keep.append(np.where(frame_ok.mean(axis=1) >= float(min_observed))[0])
            self._valid = np.concatenate(keep) if keep else np.zeros(0, dtype=int)
            logging.info(f'[SupervisedDataset] {self.group_name or self.file_path}: {len(self._valid)} of {n_windows} windows '
                         f'have >= {float(min_observed):.0%} frames observed')

        self.kwargs = dict(min_coordinates_dataset=self.min_dataset, max_coordinates_dataset=self.max_dataset, max_dist_bw_keypoints=max_dist_bw_keypoints)
        self.kwargs.update(kwargs)

    def __len__(self):
        if getattr(self, '_valid', None) is not None:
            return len(self._valid)
        return self.dataset_len if getattr(self, 'is_lazy', False) else self.X.shape[0]

    def _get_sample(self, index):
        if getattr(self, '_valid', None) is not None:
            index = int(self._valid[index])
        if getattr(self, 'is_lazy', False):
            # Worker-safe lazy loading
            if self.h5_file is None:
                self.h5_file = h5py.File(self.file_path, 'r')
                self.h5_group = self.h5_file[self.group_name]
            
            # Read single index from disk
            raw_x = self.h5_group['X'][index]
            x = np.transpose(raw_x, (1, 0, 2))  # (K, T, C) -> (T, K, C)
            m = ~np.isnan(x)
        else:
            x = self.X[index]
            m = self.mask[index]
            
        y = self.y[index: index + 1, :] if self.y is not None else None
        z = self.len_seq[index: index + 1]
        sample = {'x': x, 'm': m, 'y': y, 'z': z,
                  'swap': True if 'swap_length' in self.kwargs else False,
                  'swap_gt': self.kwargs.get('swap_gt', np.zeros(x.shape) * np.nan)}
        
        # Cache for LazySampleStats to prevent double disk reading
        self._last_index = index
        self._last_x = x
        
        return sample


def interpolate_frames(recording, positions):
    """recording (K, T, C) (h5 dataset or array), positions (n,) fractional recorded-frame indices, increasing ->
    (K, n, C): each position linearly interpolated between the recorded frames around it; NaN if either of them is
    missing, so a real gap is never filled. A position on a recorded frame takes that frame as is."""
    lo = int(np.floor(positions[0] + 1e-9))
    hi = int(np.ceil(positions[-1] - 1e-9))
    raw = np.asarray(recording[:, lo: hi + 1, :], dtype=float)
    rel = positions - lo
    before = np.clip(np.floor(rel + 1e-9).astype(int), 0, raw.shape[1] - 1)
    weight = rel - before
    on_frame = weight < 1e-9
    after = np.where(on_frame, before, np.minimum(before + 1, raw.shape[1] - 1))
    weight = np.where(on_frame, 0., weight)[None, :, None]
    out = (1 - weight) * raw[:, before] + weight * raw[:, after]
    out[:, on_frame] = raw[:, before[on_frame]]   # exact recorded values (no 0 * NaN from the next frame)
    return out


class TimeAugDataset(ParentDataset):
    """
    feed_data.time_aug: the training windows of one config, cut afresh at every draw from its full
    recordings (the h5's fulllength_train group) instead of read from the fixed windows of 'train'.
    Each draw takes
      - a frame rate (rate_draw):
          divisor      an integer divisor uniform in 1 .. FREQ // min_rate, every k-th recorded frame, never an
                       interpolated one (50 Hz -> 50, 25, 16.7, 12.5, 10 Hz; 30 Hz -> 30, 15, 10 Hz for min_rate 10);
          interpolate  a rate log-uniform in [min_rate, FREQ * max_upsample]; the crop's frames fall between
                       recorded ones and are linearly interpolated from the two around them, NaN if either is
                       missing (not a Chronos-2 method: Chronos-2 only crops recorded values). max_upsample > 1
                       also gives rates above the recording's (e.g. 1.2: up to 60 Hz from 50 Hz, 36 Hz from 30 Hz),
      - a length, log-uniform in [min_length, max_length] frames (short windows, the tests' format,
        stay common),
      - a start, uniform over every position where the recorded frames the crop covers ((length - 1) * step
        + 1, step = FREQ / rate) lie inside one unbroken stretch of a recording (the w-0-nans recordings have their
        frames with missing keypoints cut out, which leaves breaks in their time stamps).
    It has as many windows as the config's fixed training windows, so dataset sizes, train_alpha
    shares and the epoch are unchanged; a window index only keys the draw, (seed, epoch, index, copy),
    so runs are reproducible and every epoch and hole copy cuts a new crop. A crop that fits nowhere
    (a recording shorter than its span) falls back to the native rate, then to min_length.
    """
    def __init__(self, file: str, dataset_constants: object, min_length: int = 60, max_length: int = 300,
                 min_rate: float = 10., seed=None, transform: list = None, skeleton_file: str = None,
                 outputdir: str = '', verbose: int = 0, real_gaps: bool = False, min_real=None,
                 missing_weighted: bool = False, rate_draw: str = 'divisor', max_upsample: float = 1., **kwargs):
        super().__init__(file=file, dataset_constants=dataset_constants, transform=transform,
                         outputdir=outputdir, skeleton_file=skeleton_file, verbose=verbose, **kwargs)
        if not self.is_lazy or 'fulllength' not in self.group_name:
            raise ValueError(f'TimeAugDataset reads an h5 fulllength group, got {file}:{self.group_name}')
        self.freq = float(dataset_constants.FREQ)
        self.min_length, self.max_length = int(min_length), int(max_length)
        self.max_divisor = max(1, int(self.freq / float(min_rate) + 1e-9))
        if rate_draw not in ('divisor', 'interpolate'):
            raise ValueError(f"feed_data.time_aug.rate_draw must be 'divisor' or 'interpolate', got {rate_draw!r}")
        if float(max_upsample) < 1 or (float(max_upsample) > 1 and rate_draw != 'interpolate'):
            raise ValueError(f'feed_data.time_aug.max_upsample must be >= 1, and > 1 only with rate_draw=interpolate '
                             f'(got {max_upsample} with {rate_draw})')
        self.rate_draw = rate_draw
        self.min_rate = min(float(min_rate), self.freq)
        self.max_rate = self.freq * float(max_upsample)
        self.seed = seed
        self._copy = 0
        # min_real (feed_data.real_gaps.min_observed_frames): None = a crop lies inside one unbroken stretch (every frame real).
        # A fraction f = the crop may overhang the stretch's ends as long as >= f of its frames are real; the part
        # outside is dropped (the crop is then shorter), as Chronos-2 shortens a context cut near a series' start.
        # real_gaps is read by load_datasets (which file the recordings come from), not here.
        self.min_real = None if min_real is None else float(min_real)
        # missing_weighted (feed_data.real_gaps.missing_weighted): see _get_sample
        self.missing_weighted = bool(missing_weighted)

        # The unbroken stretches of every recording, then the padded time array is dropped (it is
        # recordings x longest recording, 1.6 GB for s_DANNCE_RAT).
        seg_file, seg_start, seg_len = [], [], []
        for i_file, t in enumerate(self.data_dict.pop('time')):
            t = t[t > -1]
            if len(t) == 0:
                continue
            cuts = np.where(np.diff(t) > 1.5 / self.freq)[0] + 1
            starts = np.concatenate([[0], cuts])
            seg_file.append(np.full(len(starts), i_file))
            seg_start.append(starts)
            seg_len.append(np.diff(np.concatenate([starts, [len(t)]])))
        self.seg_file, self.seg_start, self.seg_len = (np.concatenate(a).astype(np.int64)
                                                      for a in (seg_file, seg_start, seg_len))

        train_group = 'train/' + self.group_name.split('/', 1)[1]
        with h5py.File(self.file_path, 'r') as f:
            if train_group not in f:   # full recordings but no fixed training windows (e.g. bogna config_07):
                self.dataset_len = 0   # an empty dataset, skipped by load_datasets like any config without windows
                return
            grp = f[train_group]
            self.dataset_len = grp['X'].shape[0]
            self.max_dataset = grp.attrs.get('max_dataset', np.ones(self.original_divider))
            self.min_dataset = grp.attrs.get('min_dataset', np.zeros(self.original_divider))
            max_dist_bw_keypoints = grp.attrs.get('max_dist_bw_keypoints', 1.0)
        self.min_per_sample = LazySampleStats(self, 'min')
        self.max_per_sample = LazySampleStats(self, 'max')
        self.kwargs = dict(min_coordinates_dataset=self.min_dataset, max_coordinates_dataset=self.max_dataset,
                           max_dist_bw_keypoints=max_dist_bw_keypoints)
        self.kwargs.update(kwargs)

    def __len__(self):
        return self.dataset_len

    def __getitem__(self, index: int, **kwargs):
        self._copy = kwargs.get('copy', 0)  # HoleCopiesDataset: a copy is a new crop too
        return super().__getitem__(index, **kwargs)

    def draw_crop(self, index, attempt=0):
        """(recording position, first frame, step, length) of this draw of window `index`: the crop's frames are at
        first + j * step recorded frames, j = 0 .. length - 1. step is an integer divisor (rate_draw=divisor) or
        FREQ / rate (interpolate), and then first is fractional too."""
        # the dataset is in the key too, or windows with the same index in different datasets of a
        # group would draw the same length, rate and start position
        key = [int(self.seed), int(self.epoch.value), int(index), 11, zlib.crc32(self.dataset_origin.encode())] \
            + ([int(self._copy)] if self._copy else []) + ([13, int(attempt)] if attempt else [])
        rng = np.random.default_rng(key) if self.seed is not None else np.random.default_rng()
        if self.rate_draw == 'divisor':
            step = int(rng.integers(1, self.max_divisor + 1))
        else:
            step = self.freq / float(np.exp(rng.uniform(np.log(self.min_rate), np.log(self.max_rate))))
        length = int(round(np.exp(rng.uniform(np.log(self.min_length), np.log(self.max_length)))))
        for step, length in ((step, length), (1, length), (1, self.min_length)):
            def extent(n):   # recorded frames n crop frames cover from an integer start
                return (n - 1) * step + 1 if isinstance(step, int) else int(np.floor((n - 1) * step + 1e-9)) + 1
            span = extent(length)                                   # recorded frames the crop covers
            if self.min_real is None:
                need, overhang = span, 0
            else:                                                   # recorded frames that must be real
                need = extent(max(1, int(np.ceil(self.min_real * length))))
                overhang = span - need                              # how far the crop may stick out at each end
            starts = np.where(self.seg_len >= need, self.seg_len - need + overhang + 1, 0)
            total = int(starts.sum())
            if total > 0:
                break
        else:
            raise ValueError(f'{self.dataset_origin}: no unbroken stretch of {self.min_length} frames')
        position = int(rng.integers(total))
        cumulative = np.cumsum(starts)
        segment = int(np.searchsorted(cumulative, position, side='right'))
        a = position - (int(cumulative[segment - 1]) if segment > 0 else 0) - overhang   # crop start, may be < 0
        seg_len = int(self.seg_len[segment])
        if isinstance(step, int):
            j0 = -(a // step) if a < 0 else 0                       # first crop frame inside: ceil(-a / step)
            j1 = min(length - 1, (seg_len - 1 - a) // step)         # last crop frame inside the stretch
            return int(self.seg_file[segment]), int(self.seg_start[segment] + a + j0 * step), step, int(j1 - j0 + 1)
        j0 = int(np.ceil(-a / step - 1e-9)) if a < 0 else 0
        j1 = min(length - 1, int(np.floor((seg_len - 1 - a) / step + 1e-9)))
        return int(self.seg_file[segment]), float(self.seg_start[segment] + a + j0 * step), step, int(j1 - j0 + 1)

    def _get_sample(self, index):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.file_path, 'r')
            self.h5_group = self.h5_file[self.group_name]
        # With real gaps (w-all-nans) a crop can fall in a long stretch where every keypoint is missing: draw again
        # (a new key per attempt) until at least min_real (default 0.75) of its frames have an observed keypoint.
        # missing_weighted: no threshold; the crop is kept with probability = its share of observed keypoint-values,
        # so crops are drawn in proportion to (1 - missing share). The acceptance draw is keyed like the crop.
        need = self.min_real if self.min_real is not None else 0.75
        for attempt in range(50):
            i_file, start, step, length = self.draw_crop(index, attempt)
            recording = self.h5_group[f'X_{self.fulllength_key_suffixes[i_file]}']
            if isinstance(step, int):
                raw_x = recording[:, start: start + (length - 1) * step + 1: step, :]
            else:
                raw_x = interpolate_frames(recording, start + step * np.arange(length))
            x = np.transpose(raw_x, (1, 0, 2))  # (K, T, C) -> (T, K, C)
            if self.missing_weighted:
                observed = np.mean(~np.isnan(x[..., 0]))
                key = [int(self.seed), int(self.epoch.value), int(index), 17, zlib.crc32(self.dataset_origin.encode()),
                       int(self._copy), int(attempt)]
                u = np.random.default_rng(key).random() if self.seed is not None else np.random.random()
                if u < observed:
                    break
            elif np.mean(~np.isnan(x).all(axis=(1, 2))) >= need:
                break
        sample = {'x': x, 'm': ~np.isnan(x), 'y': None, 'z': np.array([length]), 'frame_rate': self.freq / step,
                  'swap': 'swap_length' in self.kwargs,
                  'swap_gt': self.kwargs.get('swap_gt', np.zeros(x.shape) * np.nan)}
        self._last_index = index
        self._last_x = x
        return sample


class FullLengthDataset(ParentDataset):
    """Whole recordings (h5 'fulllength_*' groups) cut into consecutive windows, for imputing full files."""
    def __init__(self,
                 file: str,
                 dataset_constants: object,
                 transform: list = None,
                 skeleton_file: str = None,
                 freq: int = 60,
                 length_sample: int = 120,  # in number of frames
                 stride: int = 2,  # in number of frames, int
                 outputdir='',
                 verbose=1,
                 **kwargs):

        super(FullLengthDataset, self).__init__(
            file=file,
            dataset_constants=dataset_constants,
            transform=transform,
            outputdir=outputdir,
            skeleton_file=skeleton_file,
            verbose=verbose,
            **kwargs
        )
        self.time = self.data_dict['time']  # shape (batch, max_len time)

        self.freq = freq
        self.stride = stride
        self.length_sample = length_sample

        self.kwargs = kwargs
        self.window_offset = 0  # frames added to the start of every window, see set_window_offset
        self._index_windows()

        if not self.is_lazy:
            # --- LEGACY NPZ INIT ---
            subsample = self.X[self.time > -1]
            subsample = subsample[np.random.choice(len(subsample), min(10000, len(subsample)), replace=False)]\
                .reshape((-1, self.n_keypoints, self.original_divider))
            max_dist_bw_keypoints = np.max(list(map(pdist, subsample)))
        else:
            # --- NEW HDF5 INIT ---
            self.min_per_sample = LazySampleStats(self, 'min')
            self.max_per_sample = LazySampleStats(self, 'max')
            
            with h5py.File(self.file_path, 'r') as f:
                grp = f[self.group_name]
                if 'max_dist_bw_keypoints' in grp.attrs:
                    max_dist_bw_keypoints = grp.attrs['max_dist_bw_keypoints']
                else:
                    logging.warning(f"max_dist_bw_keypoints missing in {self.group_name} attributes. Defaulting to 1.0")
                    max_dist_bw_keypoints = 1.0

        self.kwargs = dict(max_dist_bw_keypoints=max_dist_bw_keypoints)
        self.kwargs.update(kwargs)

    def _index_windows(self):
        """Where the windows are, and what depends on it (lazy datasets read min/max from the window itself)."""
        self.possible_indices = self.get_possible_indices()
        self.possible_times = [self.time[index[0], index[1]] for index in self.possible_indices]
        if not self.is_lazy:
            self.min_per_sample = [np.nanmin(
                self.X[pi[0], pi[1]: pi[1] + self.length_sample].reshape(-1, self.n_keypoints, self.original_divider),
                axis=(0, 1))[..., :self.divider] for pi in self.possible_indices]
            self.max_per_sample = [np.nanmax(
                self.X[pi[0], pi[1]: pi[1] + self.length_sample].reshape(-1, self.n_keypoints, self.original_divider),
                axis=(0, 1))[..., :self.divider] for pi in self.possible_indices]

    def set_window_offset(self, offset):
        """Cut the windows `offset` frames later in each segment: same recordings, different cuts
        (evaluate.shift_windows). A segment too short for the offset loses its last window."""
        self.window_offset = int(offset)
        self._index_windows()

    def get_possible_indices(self):
        logging.debug('calling get_possible_indices from FullLengthDataset')
        possible_indices = []
        for i_file, file_time in enumerate(self.time):
            if len(file_time) == 0: continue
            
            file_time = file_time[file_time > -1]
            if len(file_time) == 0: continue
                
            breakpoints = np.where(np.diff(file_time) > 1 / self.freq + 1e-9)[0]
            if len(breakpoints) == 0 or (len(breakpoints) > 0 and breakpoints[0] != 0):
                breakpoints = np.insert(breakpoints, 0, 0)  # add first point = index 0
                
            end_point = len(file_time)
            breakpoints = np.insert(breakpoints, len(breakpoints), end_point)  # add last point
            good_segments = np.where(np.diff(breakpoints) >= self.length_sample)[0]

            for index_good_segment in good_segments:
                good_times = np.arange(breakpoints[index_good_segment] + 1 + self.window_offset,
                                       breakpoints[index_good_segment + 1] - self.length_sample, self.stride,
                                       dtype=int)
                if len(good_times) > 0:
                    possible_indices.extend(np.vstack([[i_file] * len(good_times), good_times]).T)
                    
        return np.array(possible_indices) if possible_indices else np.array([]) 

    def __len__(self):
        return len(self.possible_indices)

    def _get_sample(self, index):
        i_file = self.possible_indices[index, 0]
        i_pos = self.possible_indices[index, 1]
        
        if getattr(self, 'is_lazy', False):
            if self.h5_file is None:
                self.h5_file = h5py.File(self.file_path, 'r')
                self.h5_group = self.h5_file[self.group_name]

            # i_file is a POSITION in self.time (0..dataset_len-1); translate back to the real
            # h5 key suffix via fulllength_key_suffixes, since h5 key order (lexicographic) does
            # not match position order once there are 10+ files (see ParentDataset.__init__).
            key_suffix = self.fulllength_key_suffixes[i_file]
            # HDF5 FullLength holds data natively as (K, T, C). We slice T on the disk.
            raw_x = self.h5_group[f'X_{key_suffix}'][:, i_pos: i_pos + self.length_sample, :]
            x = np.transpose(raw_x, (1, 0, 2)) # (K, T, C) -> (T, K, C)
            m = ~np.isnan(x)
        else:
            x = self.X[i_file, i_pos: i_pos + self.length_sample]
            m = self.mask[i_file, i_pos: i_pos + self.length_sample]
            
        if self.y is not None:
            if len(self.y[i_file]) == len(self.time[i_file][self.time[i_file] > -1]):
                # case of MABe
                y = np.array([[self.y[i_file][(i_pos + i_pos + self.length_sample) // 2]]])
            else:
                y = np.array([self.y[i_file]])
        else:
            y = None
            
        z = np.array([self.length_sample])
        sample = {'x': x,
                  'm': m,
                  'z': z,
                  'y': y,
                  'i_file': i_file,
                  'i_pos': i_pos,
                  'swap': True if 'swap_length' in self.kwargs else False,
                  'swap_gt': self.kwargs.get('swap_gt', np.zeros((x.shape[0], self.n_keypoints, self.original_divider)) * np.nan)}
        
        self._last_index = index
        self._last_x = x
        
        return sample

class ImputeDataset(FullLengthDataset):

    def __init__(self,
                 file: str,
                 dataset_constants: object,
                 transform: list = None,
                 freq: int = 60,
                 skeleton_file: str = None,
                 length_sample: int = 120,  # in number of frames
                 stride: int = 2,  # in number of frames, int
                 padding: tuple = (1, 1),
                 outputdir: str = '',
                 verbose: int = 1, # 0, 1, or 2
                 all_segments: bool = False,
                 **kwargs):
        self.padding = padding
        self.all_segments = all_segments
        super(ImputeDataset, self).__init__(
            file=file, 
            dataset_constants=dataset_constants, 
            transform=transform, 
            skeleton_file=skeleton_file, 
            freq=freq, 
            length_sample=length_sample,
            stride=stride, 
            outputdir=outputdir, 
            verbose=verbose, 
            **kwargs
        )

    def get_possible_indices(self):
        logging.debug('calling the ImputeDataset get_possible_indices')

        # some recordings are shorter than others, so find the real end point for each recording
        end_times = [np.where(t == -1)[0][0] if -1 in t else len(t) for t in self.time]
        n_imputed = 0
        n_total = 0
        possible_indices = []
        for recording in tqdm(range(self.X.shape[0])):

            # some recordings have gaps in the time
            breakpoints = np.where(np.diff(self.time[recording]) > 1 / self.freq + 1e-9)[0]
            breakpoints = np.insert(breakpoints, 0, 0)  # add first point = index 0
            breakpoints = np.insert(breakpoints, len(breakpoints),
                                    end_times[recording])  # add first point = index 0

            for i in range(len(breakpoints) - 1):
                start = breakpoints[i] + 1
                stop = breakpoints[i + 1]
                if stop <= start + self.padding[0] + self.padding[1]:
                    # not long enough to make a segment with the correct padding on the right and on the left
                    continue
                mask = np.any(np.isnan(self.X[recording]), axis=1)[start: stop]
                holes = find_holes(mask[:, np.newaxis], ['all'], indep=False, target_val=True)
                n_total += np.sum([h[1] for h in holes])

                for ihole in range(len(holes)):
                    if not self.all_segments and len(holes[ihole][1].split(' ')) > 1:
                        # case where we want only one keypoint missing, but several are missing
                        continue
                    # center segment on each hole
                    end = holes[ihole + 1][0] if ihole < len(holes) - 1 else len(mask)
                    begin = holes[ihole - 1][0] + holes[ihole - 1][1] + 1 if ihole >= 1 else 0

                    if holes[ihole][1] <= self.seq_length - self.padding[0] - self.padding[1] and \
                            end - holes[ihole][0] - holes[ihole][1] >= self.padding[1] and \
                            holes[ihole][0] - begin >= self.padding[0] and \
                            np.all(~mask[holes[ihole][0] - self.padding[0]: holes[ihole][0]]) and \
                            np.all(~mask[holes[ihole][0] + holes[ihole][1]:holes[ihole][0] + holes[ihole][1] +
                                                                           self.padding[1]]):

                        # we can make a segment
                        start_segment = holes[ihole][0] - self.padding[0]
                        stop_segment = holes[ihole][0] + holes[ihole][1] + self.padding[1]

                        if np.all(~mask[:holes[ihole][0] - self.padding[0]:]):
                            possible_extension_left = len(mask[:holes[ihole][0] - self.padding[0]][::-1])
                        else:
                            possible_extension_left = np.where(mask[:holes[ihole][0] - self.padding[0]][::-1])[0][0]
                        if np.all(~mask[holes[ihole][0] + holes[ihole][1] + self.padding[1]:]):
                            possible_extension_right = len(mask[holes[ihole][0] + holes[ihole][1] + self.padding[1]:])
                        else:
                            possible_extension_right = np.where(mask[holes[ihole][0] + holes[ihole][1] + self.padding[1]:])[0][0]

                        length_to_split = self.seq_length - (stop_segment - start_segment)

                        if possible_extension_left >= length_to_split // 2:
                            if possible_extension_right >= length_to_split // 2:
                                ## enough space, right and left, center because limitign factor in SEQ_LENGTH
                                start_segment = start_segment - length_to_split // 2
                                stop_segment = stop_segment + length_to_split // 2
                            else:
                                start_segment = start_segment - min(length_to_split // 2 - possible_extension_right,
                                                                    possible_extension_left)
                                stop_segment = stop_segment + possible_extension_right
                        else:
                            if possible_extension_right >= length_to_split // 2:
                                start_segment = start_segment - possible_extension_left
                                stop_segment = stop_segment + min(length_to_split // 2 - possible_extension_left,
                                                                  possible_extension_right)

                            else:
                                start_segment = start_segment - possible_extension_left
                                stop_segment = stop_segment + possible_extension_right

                        len_sample = stop_segment - start_segment
                        n_imputed += holes[ihole][1]
                        assert len_sample <= self.seq_length
                        assert np.all(~mask[start_segment: start_segment + self.padding[0]])
                        assert np.all(~mask[stop_segment - self.padding[1]: stop_segment])
                        if not np.all(np.isclose(
                                np.diff((self.time[recording, start + start_segment: start + stop_segment] * self.freq)),
                                1)):
                            print('Problem in segment formation, gap in time')
                            print(self.time[recording, start + start_segment: start + stop_segment] * self.freq)
                            print(recording, start, start_segment, stop_segment, breakpoints)
                            import sys
                            sys.exit(1)

                        sample_x = np.zeros((self.seq_length, self.n_keypoints, self.divider))
                        sample_x[:len_sample] = self.X[recording, start + start_segment: start + stop_segment].reshape(
                            (len_sample, self.n_keypoints, self.original_divider))[..., :self.divider]

                        possible_indices.append([recording, start + start_segment, len_sample])

        if n_imputed == 0:
            return np.array([])

        logging.info(
            f'Found {n_imputed} imputable timepoints over the {n_total} total missing timepoints '
            f'({n_imputed / n_total * 100:.1f} %)')
        logging.info(f'Lengths of imputable segments (25th, 50th, 75th percentiles): '
                     f'{np.percentile(np.array(possible_indices)[:, -1], (25, 50, 75))}')
        return np.array(possible_indices)

    def __len__(self):
        return len(self.possible_indices)

    def _get_sample(self, index):
        i_file = self.possible_indices[index, 0]
        i_pos = self.possible_indices[index, 1]
        len_ = self.possible_indices[index, 2]

        x = np.ones((self.seq_length, self.n_keypoints * self.original_divider)) * np.nan
        x[:len_] = self.X[i_file, i_pos: i_pos + len_]
        m = np.zeros((self.seq_length, self.n_keypoints * self.original_divider), dtype=bool)
        m[:len_] = self.mask[i_file, i_pos: i_pos + len_] # False when missing
        logging.debug(f'[WARNING] Updating {i_file} at pos {i_pos + 1}: {i_pos + len_} '
                     f'with vector with {np.sum(np.isnan(x[:len_])) // 4} NaN')
        z = np.array([len_])  # we add this to fit the other supervised dataset item format
        sample = {'x': x,
                  'm': m,
                  'z': z,
                  'i_file': i_file,
                  'i_pos': i_pos,
                  'index': index}
        return sample

    def update_dataset(self, index, new_x, uncertainty=None, threshold=0):
        idx = index
        new_x_np = new_x.reshape(new_x.shape[0], new_x.shape[1], -1)
        i_file = self.possible_indices[idx, 0]
        i_pos = self.possible_indices[idx, 1]
        len_ = self.possible_indices[idx, 2]

        try:
            len(i_file)
            pass
        except Exception:
            i_file = [[i_file], ]
            i_pos = [[i_pos], ]
            len_ = [[len_], ]

        for ii in range(len(i_file)):
            m = self.mask[i_file[ii][0]][i_pos[ii][0]: i_pos[ii][0] + len_[ii][0]]

            if uncertainty is not None:
                unc = np.sum(uncertainty[ii, :len_[ii][0]]) / np.sum(m)
            else:
                unc = None

            if unc is None or unc <= threshold:
                logging.debug(
                f'[WARNING] Updating {i_file[ii][0]} at pos {i_pos[ii][0]}: {i_pos[ii][0] + len_[ii][0]} '
                f'with vector with {np.sum(m)} NaN and uncertainty {unc}')
                if self.original_divider == self.divider:
                    self.X[i_file[ii][0], i_pos[ii][0]: i_pos[ii][0] + len_[ii][0]][~m] = new_x_np[ii][:len_[ii][0]][~m]
                    self.mask[i_file[ii][0], i_pos[ii][0]: i_pos[ii][0] + len_[ii][0]][~m] = True
                else:  # only for Qualisys Mocap
                    dims = [i for i in range(self.X.shape[-1]) if i != 0 and i % self.divider == 0]
                    self.X[i_file[ii][0], i_pos[ii][0]: i_pos[ii][0] + len_[ii][0], dims][~m] = new_x_np[ii][:len_[ii][0]][~m]
                    self.mask[i_file[ii][0], i_pos[ii][0]: i_pos[ii][0] + len_[ii][0]][~m] = True
                    self.X[i_file[ii][0], i_pos[ii][0]: i_pos[ii][0] + len_[ii][0], self.divider::self.original_divider][~m] = 2
            else:
                logging.info(
                f'[WARNING] NOT Updating {i_file[ii][0]} at pos {i_pos[ii][0]}: {i_pos[ii][0] + len_[ii][0]} '
                f'with vector with {np.sum(m)} NaN and uncertainty {unc}')

def chronos_collate_fn(samples, max_divider=None):
    """
    Custom collate function for PyTorch DataLoader.
    Takes a list of standard samples (from ConcatDataset) and packs them
    into the flattened tokenized tensors expected by AlternSTTransformer.

    max_divider : fixed coordinate-channel width to pad every sample's 'X'/'x_supp' up to,
        so samples with different native dimensionality (e.g. a 2D dataset mixed with a 3D
        dataset in the same dataset.group) can be concatenated into one batch. Defaults to
        the max channel count found in this batch (i.e. a no-op when every sample already
        shares the same width). A 'channel_mask' key (N_tokens, max_divider) is always
        emitted marking which channels are real (1) vs zero-padding (0) for each row.
    """
    x_rows, mask_rows, group_ids, attention_masks = [], [], [], []
    max_T = max(s['X'].shape[0] for s in samples)
    batch_max_divider = max_divider if max_divider is not None else max(s['X'].shape[-1] for s in samples)
    x_supp_rows, orig_mask_rows, channel_mask_rows = [], [], []
    location_rows = []
    target_mask_rows = []  # one per keypoint-row: 1 where the ground truth exists (feed_data.real_gaps)
    frame_rate_rows = []   # one per keypoint-row: the window's frames per second (network.rate_aware_time)
    batch_kp_names = []
    batch_dataset_names = []  # one entry per keypoint-row, mirrors batch_kp_names
    indices = []  # one entry per sample, not per keypoint row

    for group_id, s in enumerate(samples):
        T_i, K_i, C = s['X'].shape
        x = s['X'].permute(1, 0, 2)               # (K_i, T_i, C)
        m = s['mask_holes'].permute(1, 0)         # (K_i, T_i) -- 1 = hole, 0 = observed
        valid = torch.ones(K_i, T_i, dtype=torch.float32)

        # Extract the keypoint names for this specific skeleton
        if 'keypoints' in s:
            batch_kp_names.extend(s['keypoints'])

        # Same dataset_origin repeated for every keypoint-row of this sample, so it lines up
        # 1:1 with batch_kp_names/group_ids -- lets loss aggregation split by dataset instead
        # of merging same-named keypoints across different datasets.
        if 'dataset_origin' in s:
            batch_dataset_names.extend([s['dataset_origin']] * K_i)

        # Track this sample's original dataset index (for downstream un-flattening)
        if 'index' in s:
            indices.append(s['index'].reshape(-1))  # s['index'] is shape (1,) from torch_index

        x_supp_i = s['x_supp'].permute(1, 0, 2) if 'x_supp' in s else None
        location_i = s['location'] if 'location' in s else None  # (T_i, F): one per frame, shared by the keypoints

        # Right-pad temporal dimension if this sequence is shorter than max_T
        if T_i < max_T:
            pad_len = max_T - T_i
            pad_x = torch.zeros(K_i, pad_len, C)
            pad_m = torch.zeros(K_i, pad_len, dtype=m.dtype)
            pad_valid = torch.zeros(K_i, pad_len, dtype=torch.float32)
            x = torch.cat([x, pad_x], dim=1)
            m = torch.cat([m, pad_m], dim=1)
            valid = torch.cat([valid, pad_valid], dim=1)
            if x_supp_i is not None:
                x_supp_i = torch.cat([x_supp_i, torch.zeros(K_i, pad_len, C)], dim=1)
            if location_i is not None:
                location_i = torch.cat([location_i, torch.zeros(pad_len, location_i.shape[1])], dim=0)

        # Zero-pad coordinate channels up to the group's shared width, and record which
        # channels are real vs padding (consumed downstream to keep padded channels out of
        # the loss/RMSE for lower-dimensionality samples).
        channel_mask = torch.zeros(K_i, batch_max_divider, dtype=torch.float32)
        channel_mask[:, :C] = 1.0
        if C < batch_max_divider:
            pad_c = batch_max_divider - C
            x = torch.cat([x, torch.zeros(K_i, max_T, pad_c)], dim=-1)
            if x_supp_i is not None:
                x_supp_i = torch.cat([x_supp_i, torch.zeros(K_i, max_T, pad_c)], dim=-1)

        # fuse mask into x as an extra channel at a fixed index (batch_max_divider), since
        # input_size expects (coords padded to batch_max_divider) + mask
        x = torch.cat([x, m.unsqueeze(-1).to(x.dtype)], dim=-1)  # (K_i, T, batch_max_divider+1)

        x_rows.append(x)
        mask_rows.append(m)
        attention_masks.append(valid)
        channel_mask_rows.append(channel_mask)
        # Assign unique group ID to this skeleton
        group_ids.append(torch.full((K_i,), group_id, dtype=torch.long))

        if x_supp_i is not None:
            x_supp_rows.append(x_supp_i)
        if location_i is not None:
            location_rows.append(location_i.unsqueeze(0).expand(K_i, -1, -1))
        if 'frame_rate' in s:
            frame_rate_rows.append(s['frame_rate'].reshape(1).expand(K_i))

        om = s['original_mask'].permute(1, 0)
        if T_i < max_T:
            om = torch.cat([om, torch.zeros(K_i, max_T - T_i, dtype=om.dtype)], dim=1)
        orig_mask_rows.append(om)
        if 'target_mask' in s:
            tm = s['target_mask'].permute(1, 0)
            if T_i < max_T:
                tm = torch.cat([tm, torch.zeros(K_i, max_T - T_i, dtype=tm.dtype)], dim=1)
            target_mask_rows.append(tm)

    batch = {
        'X': torch.cat(x_rows, dim=0),
        'mask_holes': torch.cat(mask_rows, dim=0),
        'group_ids': torch.cat(group_ids, dim=0),
        'attention_mask': torch.cat(attention_masks, dim=0),
        'channel_mask': torch.cat(channel_mask_rows, dim=0),
        'original_mask': torch.cat(orig_mask_rows, dim=0),
    }
    if x_supp_rows:
        batch['x_supp'] = torch.cat(x_supp_rows, dim=0)
    if location_rows:
        batch['location'] = torch.cat(location_rows, dim=0)  # (N_tokens, T, F)
    if frame_rate_rows:
        batch['frame_rate'] = torch.cat(frame_rate_rows, dim=0)  # (N_tokens,)
    if target_mask_rows and len(target_mask_rows) == len(samples):
        batch['target_mask'] = torch.cat(target_mask_rows, dim=0)  # (N_tokens, T)
    if batch_kp_names:
        batch['batch_kp_names'] = batch_kp_names
    if batch_dataset_names:
        batch['batch_dataset_names'] = batch_dataset_names
    if indices:
        batch['index'] = torch.cat(indices, dim=0)  # (n_samples_in_batch,)

    return batch