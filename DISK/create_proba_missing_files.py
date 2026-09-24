"""
Updated create_proba_missing_files.py with HDF5 metadata storage

This version stores probability missing data in h5 metadata instead of external CSV files,
while maintaining backward compatibility with CSV fallback during transition.

Key changes:
1. Added h5py import and helper functions for storing/loading from h5 metadata
2. Modified proba writing to store in h5 metadata (with CSV fallback for now)
3. Modified proba reading to prefer h5 metadata, fallback to CSV
4. Tracks configuration registry for multi-config support
5. Config-specific probabilities stored per config in h5
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from glob import glob
import logging
import seaborn as sns
import torch
from torch.utils.data import DataLoader
import hydra
from omegaconf import DictConfig
import h5py
import datetime
import sys

from DISK.utils.dataset_utils import load_datasets, close_h5_handles
from DISK.utils.utils import read_constant_file, plot_save, find_holes, plot_distinct_missing_keypoints, read_constants_from_h5
from DISK.utils.transforms import AddMissing_LengthProba


# ==============================================================================
# H5 METADATA HELPER FUNCTIONS
# ==============================================================================

def store_proba_in_h5_metadata(
    h5_path: str,
    config_name: str,
    proba_missing_df: pd.DataFrame,
    proba_missing_length_df: pd.DataFrame,
    keypoints: list,
    config_attributes: dict = None
) -> bool:
    """
    Store probability data in h5 file metadata.
    
    Args:
        h5_path: Path to the h5 file
        config_name: Name of the configuration (e.g., 'skeleton_00')
        proba_missing_df: DataFrame with columns ['keypoint', 'proba']
        proba_missing_length_df: DataFrame with columns ['keypoint', 'length', 'proba']
        keypoints: List of keypoint names for this config
        config_attributes: Dict of attributes to store
    
    Returns:
        bool: True if successful, False if file not found or error occurred
    """
    
    if not os.path.exists(h5_path):
        logging.warning(f"H5 file not found: {h5_path}. Skipping h5 metadata storage.")
        return False
    
    try:
        with h5py.File(h5_path, 'a') as h5f:
            # Create metadata group if it doesn't exist
            if 'metadata' not in h5f:
                h5f.create_group('metadata')
            
            meta_group = h5f['metadata']
            
            # Create or update config group
            if config_name in meta_group:
                # Remove old data if regenerating
                if 'proba_missing' in meta_group[config_name]:
                    del meta_group[config_name]['proba_missing']
                if 'proba_missing_length' in meta_group[config_name]:
                    del meta_group[config_name]['proba_missing_length']
                cfg_group = meta_group[config_name]
            else:
                cfg_group = meta_group.create_group(config_name)
            
            # Store keypoints as string array
            str_dtype = h5py.string_dtype(encoding='utf-8')
            cfg_group.attrs['keypoints'] = np.array(keypoints, dtype=str_dtype)
            cfg_group.attrs['num_keypoints'] = len(keypoints)
            
            # 'keypoint' can arrive as either a plain string (e.g. the 'non_missing' sentinel) or
            # a tuple of keypoint names (an indep_keypoints single-keypoint hole comes through as
            # a 1-tuple like ('left_back',); merge_keypoints would produce longer tuples for a
            # simultaneously-missing set) -- np.array(..., dtype=[('keypoint','S50'),...]) needs a
            # scalar per row, and a tuple there is a sequence, which is exactly what "setting an
            # array element with a sequence" means. Join multi-keypoint tuples with '+' so the
            # label stays distinguishable; a 1-tuple joins down to just its own keypoint name.
            def _stringify_keypoint(value):
                return '+'.join(str(v) for v in value) if isinstance(value, tuple) else str(value)

            # Store proba_missing as structured dataset
            dtype_proba = np.dtype([('keypoint', 'S50'), ('proba', 'f8')])
            proba_array = np.array(
                list(zip(proba_missing_df['keypoint'].apply(_stringify_keypoint).str.encode('utf-8'), proba_missing_df['proba'].astype(float))),
                dtype=dtype_proba
            )
            cfg_group.create_dataset('proba_missing', data=proba_array, compression='gzip', compression_opts=4)

            # Store proba_missing_length as structured dataset
            length_dtype = np.dtype([('keypoint', 'S50'), ('length', 'i4'), ('proba', 'f8')])
            length_array = np.array(
                [(_stringify_keypoint(row['keypoint']), row['length'], row['proba'])
                 for _, row in proba_missing_length_df.iterrows()],
                dtype=length_dtype
            )
            cfg_group.create_dataset('proba_missing_length', data=length_array, compression='gzip', compression_opts=4)
            
            # Store generation configuration
            if config_attributes:
                for key, value in config_attributes.items():
                    try:
                        cfg_group.attrs[key] = value
                    except (TypeError, ValueError):
                        cfg_group.attrs[key] = str(value)
            
            cfg_group.attrs['generated_timestamp'] = datetime.datetime.now().isoformat()
            cfg_group.attrs['generated_by'] = 'create_proba_missing_files.py'
            
            logging.info(f"Stored proba metadata for {config_name} in {h5_path}")
            return True
    
    except Exception as e:
        logging.error(f"Failed to store proba in h5: {e}")
        return False


def load_proba_from_h5_metadata(
    h5_path: str,
    config_name: str
) -> tuple:
    """
    Load probability data from h5 metadata.
    
    Args:
        h5_path: Path to the h5 file
        config_name: Name of the configuration (e.g., 'skeleton_00')
    
    Returns:
        Tuple of (proba_missing_df, proba_missing_length_df) or (None, None) if not found
    """
    
    if not os.path.exists(h5_path):
        return None, None
    
    try:
        with h5py.File(h5_path, 'r') as h5f:
            if 'metadata' not in h5f or config_name not in h5f['metadata']:
                return None, None
            
            cfg_meta = h5f['metadata'][config_name]
            
            # Load proba_missing
            if 'proba_missing' in cfg_meta:
                proba_ds = cfg_meta['proba_missing'][:]
                proba_df = pd.DataFrame({
                    'keypoint': [p[0].decode() if isinstance(p[0], bytes) else p[0] 
                                for p in proba_ds],
                    'proba': [float(p[1]) for p in proba_ds]
                })
            else:
                proba_df = None
            
            # Load proba_missing_length
            if 'proba_missing_length' in cfg_meta:
                length_ds = cfg_meta['proba_missing_length'][:]
                length_proba_df = pd.DataFrame({
                    'keypoint': [p[0].decode() if isinstance(p[0], bytes) else p[0] 
                                for p in length_ds],
                    'length': [int(p[1]) for p in length_ds],
                    'proba': [float(p[2]) for p in length_ds]
                })
            else:
                length_proba_df = None
            
            return proba_df, length_proba_df
    
    except Exception as e:
        logging.debug(f"Could not load proba from h5: {e}")
        return None, None


def load_proba_from_csv_fallback(outputdir: str, suffix: str) -> tuple:
    """Load proba data from CSV files (fallback for legacy format)."""
    
    csv_proba_path = os.path.join(outputdir, f'proba_missing{suffix}.csv')
    csv_length_path = os.path.join(outputdir, f'proba_missing_length{suffix}.csv')
    
    if not os.path.exists(csv_proba_path) or not os.path.exists(csv_length_path):
        return None, None
    
    try:
        proba_df = pd.read_csv(csv_proba_path)
        length_proba_df = pd.read_csv(csv_length_path)
        logging.info(f"Loaded proba data from CSV files (legacy format)")
        return proba_df, length_proba_df
    except Exception as e:
        logging.error(f"Failed to load proba from CSV: {e}")
        return None, None


def create_uniform_proba(min_len, max_len, keypoints):
    assert 0 < min_len < max_len
    lengths = np.arange(min_len, max_len).astype('int')
    proba = np.ones(lengths.shape[0], dtype='float') / len(lengths)
    dfs = []
    for k in keypoints + ['non_missing']:
        dfs.append(pd.DataFrame(columns=['original', 'keypoint', 'length', 'proba'],
                          data=np.vstack([[True] * len(lengths), [k] * len(lengths), lengths, proba]).T))
    df_proba_init = pd.DataFrame(columns=['keypoint', 'proba'],
                                 data=np.vstack([keypoints + ['non_missing'], [1 / len(keypoints)] * len(keypoints) + [0]]).T)
    return pd.concat(dfs).reset_index().drop('index', axis=1), df_proba_init


def write_uniform_proba(outputdir, seq_length):
    """
    Store the uniform hole distribution (what create_proba_missing_files falls back to when the
    original data has no missing values) without scanning the dataset: with nothing missing,
    there is nothing to estimate, and the full two-pass scan only produces empty diagnostics.
    h5 datasets get it in every nan-variant file's metadata, per config (its own keypoints);
    npz datasets get proba_missing.csv / proba_missing_length.csv, the names training reads.
    """
    h5_paths = [os.path.join(outputdir, f'dataset_w-{n}-nans.h5') for n in ['0', '1', 'all']]
    h5_paths = [p for p in h5_paths if os.path.exists(p)]
    if not h5_paths:
        keypoints = read_constant_file(os.path.join(outputdir, 'constants.py')).KEYPOINTS
        proba_df, df_init_proba = create_uniform_proba(1, seq_length - 1, list(keypoints))
        df_init_proba.to_csv(os.path.join(outputdir, 'proba_missing.csv'), index=False)
        proba_df[['keypoint', 'length', 'proba']].sort_values(['keypoint', 'length']).to_csv(
            os.path.join(outputdir, 'proba_missing_length.csv'), index=False)
        return

    config_registry = {}
    with h5py.File(os.path.join(outputdir, 'dataset_w-all-nans.h5'), 'r') as h5f:
        for split in ('train', 'val', 'test'):
            for config_name, grp in h5f.get(split, {}).items():
                if 'keypoints' in grp.attrs:
                    config_registry.setdefault(config_name, json.loads(grp.attrs['keypoints']))
    for config_name, keypoints in config_registry.items():
        proba_df, df_init_proba = create_uniform_proba(1, seq_length - 1, list(keypoints))
        proba_sorted = proba_df[['keypoint', 'length', 'proba']].sort_values(['keypoint', 'length'])
        for h5_path in h5_paths:
            store_proba_in_h5_metadata(h5_path, config_name, df_init_proba, proba_sorted, list(keypoints),
                                       config_attributes={'indep_keypoints': True, 'merge_keypoints': False})


@hydra.main(version_base=None, config_path="conf", config_name="conf_proba_missing_files")
def create_proba_missing_files(_cfg: DictConfig) -> None:
    """Check if the artificial missing coordinates match the original coordinates"""
    basedir = hydra.utils.get_original_cwd()
    logging.info(f'[BASEDIR] {basedir}')
    """ LOGGING AND PATHS """

    logging.info(f'{_cfg}')
    outputdir = os.path.join(basedir, 'datasets', _cfg.dataset_name,)
    plots_dir = os.path.join(outputdir, 'plots')  # Save plots in a plots subfolder
    os.makedirs(plots_dir, exist_ok=True)

    if not os.path.exists(outputdir):
        os.mkdir(outputdir)

    constant_file_path = os.path.join(outputdir, 'constants.py')
    h5_path = os.path.join(outputdir, 'dataset_w-all-nans.h5')

    if os.path.exists(constant_file_path):
        dataset_constants = read_constant_file(constant_file_path)
    elif os.path.exists(h5_path):
        dataset_constants = read_constants_from_h5(h5_path)
    else:
        raise ValueError(f'Neither constants.py nor HDF5 dataset found in {outputdir}')

    suffix = f'_set_keypoints' if not _cfg.indep_keypoints else ''
    if _cfg.indep_keypoints:
        if _cfg.merge_keypoints:
            logging.info(f'merge_keypoints = True is not a valid option when indep_keypoints = True. '
                         f'merge_keypoints would be considered False')
            suffix += f'_merged'
    no_original_missing = False

    h5_mode = any(
        os.path.exists(os.path.join(outputdir, f'dataset_w-{n}-nans.h5'))
        for n in ['0', '1', 'all']
    )
    
    # Dataset information for plot titles - will be updated per iteration
    dataset_type = ''
    split_name = 'train'
    
    # Track configurations for multi-config support. Maps config_tuple (keypoints) -> config_name
    # (the real h5 group name, e.g. 'skeleton_00' or, for a data_salad-sourced dataset,
    # 'CP1A_FL2_skeleton_00'). Pre-populated directly from the dataset's own h5 file rather than
    # reconstructed from per-sample keypoints during the loop below: that reconstruction used to
    # match create_dataset.py's naming exactly (bare skeleton_NN, first-seen order) because both
    # scripts built names the same way independently, but data_salad-sourced datasets now get
    # source-prefixed names from create_dataset.py while this script had no way to know that --
    # it kept assigning bare skeleton_NN, so proba metadata got written under names
    # load_proba_from_h5 could never find at training time. Reading the names straight from the
    # h5 sidesteps needing the two scripts' naming schemes to agree at all.
    config_registry = {}
    if h5_mode:
        probe_path = os.path.join(outputdir, 'dataset_w-all-nans.h5')
        if os.path.exists(probe_path):
            with h5py.File(probe_path, 'r') as h5f:
                for split in ('train', 'val', 'test'):
                    if split not in h5f:
                        continue
                    for config_name in h5f[split].keys():
                        grp = h5f[split][config_name]
                        if 'keypoints' in grp.attrs:
                            config_registry.setdefault(tuple(json.loads(grp.attrs['keypoints'])), config_name)

    for initial in [True, False]:

        if not initial:
            logging.info("=" * 80)
            logging.info("ITERATION 2 (initial=False): Applying AddMissing transform with learned probabilities")
            logging.info("=" * 80)
            dataset_type = '_w-all-nans'
            
            # Try to load proba from h5 first, fallback to CSV
            h5_path = os.path.join(outputdir, 'dataset_w-all-nans.h5')
            length_proba_df = None
            init_proba = None
            
            # Try loading from h5 metadata
            if os.path.exists(h5_path):
                try:
                    # Use first available config for now (iteration 2 uses shared proba for all configs)
                    if config_registry:
                        config_name = list(config_registry.values())[0]
                        init_proba, length_proba_df = load_proba_from_h5_metadata(h5_path, config_name)
                        if init_proba is not None and length_proba_df is not None:
                            logging.info(f"Loaded proba from h5 metadata (config: {config_name})")
                except Exception as e:
                    logging.debug(f"Could not load proba from h5: {e}")
            
            # Fallback to CSV
            if init_proba is None or length_proba_df is None:
                init_proba, length_proba_df = load_proba_from_csv_fallback(outputdir, suffix)
                if init_proba is not None and length_proba_df is not None:
                    logging.info("Loaded proba from CSV files (legacy format)")
            
            if init_proba is None or length_proba_df is None:
                raise ValueError(f"Could not load proba data from h5 or CSV files in {outputdir}")
            
            logging.info("Proba files are loaded,\n"
            "- proba_missing_length{suffix}.csv - probability distribution of missing segment lengths per keypoint\n"
            "- proba_missing{suffix}.csv - initial probability of each keypoint being missing")

            # n_proba = pd.read_csv('/home/france/Mounted_dir/results_behavior/datasets/proba_n_missing_1_6.txt',
            #                       header=None)

            n_distinct_missing = _cfg.add_missing.n_distinct_missing if 'n_distinct_missing' in _cfg.add_missing else None

            addmissing_transform = AddMissing_LengthProba(length_proba_df, dataset_constants.KEYPOINTS, init_proba,
                                                        proba_n_missing=None,
                                                        n_distinct_missing=n_distinct_missing,
                                                        divider=dataset_constants.DIVIDER,
                                                        indep_keypoints=_cfg.indep_keypoints,
                                                        pad=(0, 0), verbose=0, proba=1)
            transform = [addmissing_transform]
        else:
            logging.info("=" * 80)
            logging.info("ITERATION 1 (initial=True): Collecting ORIGINAL missing data only")
            logging.info("=" * 80)
            dataset_type = '_w-all-nans'
            transform = None

        train_dataset, val_dataset, test_dataset = load_datasets(dataset_name=_cfg.dataset_name,
                                                                 suffix='_w-all-nans',
                                                                 dataset_constants=dataset_constants,
                                                                 transform=transform,
                                                                 dataset_type='supervised',
                                                                 root_path=basedir,
                                                                 outputdir=outputdir,
                                                                 skeleton_file=_cfg.skeleton_file,
                                                                 verbose=0)

        train_loader = DataLoader(train_dataset, batch_size=1, shuffle=False)

        logging.info(f'Datasets loaded successfully')
        logging.info(f'  - Train dataset size: {len(train_dataset)}')
        logging.info(f'  - Val dataset size: {len(val_dataset)}')
        logging.info(f'  - Test dataset size: {len(test_dataset)}')
        logging.info(f'  - Initial iteration: {initial}')
        logging.info(f'  - Transform applied: {transform is not None}')
        logging.info(f'Starting to process train data with {len(train_dataset)} samples...')

        # Accumulate rows in a plain list and build the DataFrame once at the end. Appending
        # via `df.loc[df.shape[0], :] = [...]` reallocates the whole frame per row, so cost
        # grows with the frame: measured 0.08 ms/append at 0 rows but 7.0 ms at 300k rows
        # (~90x). Over the ~200k-600k appends a full run makes, that quadratic blowup -- not
        # the AddMissing transform -- dominated this phase's runtime.
        df_rows = []
        i_data = 0

        for data_dict in tqdm(train_loader, desc=f"Processing Train (initial={initial})", file=sys.stdout):
            mask_holes = data_dict['mask_holes']
            mask_original = data_dict['original_mask']
            
            # Resolve current active keypoints list from batch data if present. DataLoader's
            # default collate transposes a per-sample list of strings at batch_size=1 into a
            # list of 1-tuples (e.g. 'left_back' -> ('left_back',)) -- unwrap that here, at the
            # source, rather than downstream: everything that consumes current_kps (find_holes,
            # the fallback-row safety check against dataset_constants.KEYPOINTS a few dozen
            # lines below, the final h5 stringification) assumes plain keypoint-name strings,
            # and a stray tuple silently fails any `==`/`in` comparison against one instead of
            # raising, which is exactly how this went unnoticed: the fallback loop's
            # `kp not in proba_df['keypoint'].unique()` check never matches a tuple-keyed row
            # against dataset_constants.KEYPOINTS' plain-string entries, so it fires for every
            # real keypoint and injects a spurious length=0/proba=1 row alongside the genuine
            # distribution -- doubling every keypoint's total probability mass once both get
            # stringified to the same final key at h5-storage time.
            current_kps = dataset_constants.KEYPOINTS
            if 'keypoints' in data_dict:
                current_kps = [kp[0] if isinstance(kp, (tuple, list)) else kp for kp in data_dict['keypoints']]
            
            # Track configuration
            kp_tuple = tuple(current_kps)
            if kp_tuple not in config_registry and initial:
                config_registry[kp_tuple] = f"skeleton_{len(config_registry):02d}"

            for b in range(mask_holes.shape[0]):
                if torch.any(mask_original[b] == 0):
                    '''original hole'''
                    out = find_holes(mask_holes[b], current_kps, indep=_cfg.indep_keypoints)
                    original = True
                    for (_, length_nan, keypoint_name) in out:
                        df_rows.append([i_data, int(length_nan), keypoint_name, original])
                    out = find_holes(torch.sum(mask_holes[b], dim=1).view(mask_holes.shape[1], 1),
                                     ['non_missing'], target_val=0)
                    for (_, length_nan, name) in out:
                        df_rows.append([i_data, int(length_nan), name, original])
                    i_data += 1
                elif not initial and torch.all(mask_original[b] == 1) and torch.any(mask_holes[b] == 1):
                    original = False

                    out = find_holes(mask_holes[b], current_kps, indep=_cfg.indep_keypoints)
                    for (_, length_nan, keypoint_name) in out:
                        df_rows.append([i_data, int(length_nan), keypoint_name, original])
                    out = find_holes(torch.sum(mask_holes[b], dim=1).view(mask_holes.shape[1], 1),
                                     ['non_missing'], target_val=0)
                    for (_, length_nan, name) in out:
                        df_rows.append([i_data, int(length_nan), name, original])
                    i_data += 1

        logging.info(f'Done with the loop(s)')
        close_h5_handles(train_dataset)
        close_h5_handles(val_dataset)
        close_h5_handles(test_dataset)
        df = pd.DataFrame(df_rows, columns=['index_sample', 'length', 'keypoint', 'original'])
        df = df.convert_dtypes()
        
        # Debug logging for distribution analysis
        if initial:
            logging.info(f'[ITERATION 1] Collected {len(df[df["original"]])} original missing entries')
            logging.info(f'[ITERATION 1] Max missing keypoints in single sequence: {df.loc[df["original"] & (df["keypoint"] != "non_missing"), :].groupby("index_sample")["keypoint"].nunique().max()}')
        else:
            fake_data = len(df[~df['original']])
            logging.info(f'[ITERATION 2] Collected {fake_data} artificially added missing entries')
            logging.info(f'[ITERATION 2] Max missing keypoints in single sequence: {df.loc[~df["original"] & (df["keypoint"] != "non_missing"), :].groupby("index_sample")["keypoint"].nunique().max()}')

        if initial:
            if len(df[df['original']]) == 0:
                no_original_missing = True
                ## no missing datapoints in the original files
                logging.info(f'No Missing keypoints in the original files. Create uniform missing proba.')
                proba_df, df_init_proba = create_uniform_proba(1, dataset_constants.SEQ_LENGTH - 1,
                                                               dataset_constants.KEYPOINTS)
                suffix = f'_uniform{suffix}'
            else:
                tmp = df.loc[df['original'], ['keypoint', 'original']].groupby('keypoint').count()
                set_keypoints = np.unique(df.loc[df['keypoint'] != 'non_missing', 'keypoint'])
                init_proba = tmp.loc[set_keypoints, 'original'].values.astype('float')
                init_proba /= np.sum(init_proba)
                set_keypoints = np.append(set_keypoints, 'non_missing')
                init_proba = np.append(init_proba, 0)
                df_init_proba = pd.DataFrame(columns=['keypoint', 'proba'], data=np.vstack([set_keypoints, init_proba]).T)

                if not h5_mode:
                    csv_path = os.path.join(outputdir, f'proba_missing{suffix}.csv')
                    df_init_proba.to_csv(csv_path, index=False)
                    logging.info(f"Wrote CSV (legacy): {csv_path}")

        if (not _cfg.indep_keypoints) and _cfg.merge_keypoints:
            """
            The idea here is to merge some keypoints in order to estimate better the missing probability.
            We use "merged_set" as a temporary variable to pool the corresponding keypoints, 
            estimate the corresponding probabilities, and attribute them to the original set of keypoints
            We replace the set_kp by their equivalent with full names of keypoints
            For the plots, we use the 'keypoint' column from df, so we substitute the 'set_kp' by the merged ones.
            
            """
            df.loc[:, 'merged_set'] = df['keypoint'].apply(lambda x: f'len_{len(x.split(" "))}' if len(x.split(" ")) > 1 else x)

            if initial:
                ## count only starts
                # count_starts = df.loc[(df['keypoint'] != 'non_missing') * df['original']].groupby('merged_set')['length'].count()
                # count_starts_merged = count_starts.reset_index()
                # count_starts_merged = count_starts_merged.rename({'length': 'proba'}, axis=1)
                # ## to reassign the probabilities to the original set_kp, we create a new df with the right number of rows
                # df_init_proba = pd.DataFrame(columns=['keypoint', 'merged_set'],
                #                              data=df.loc[(df['keypoint'] != 'non_missing') * (df['original']), ['keypoint', 'merged_set']].drop_duplicates())
                # df_init_proba = pd.merge(df_init_proba, count_starts_merged, how='left', on=['merged_set'])
                # count_starts_merged.loc[:, 'proba'] /= np.sum(count_starts_merged['proba'])
                # df_init_proba[['keypoint', 'proba']].to_csv(os.path.join(outputdir, f'proba_missing{suffix}.csv'), index=False)

                # keep the non_missing for the length proba
                total_count_keypoint = df.loc[df['original'], :].groupby(['merged_set'])['index_sample'].agg(
                    'count').reset_index().rename({'index_sample': 'total'}, axis=1)
                count_per_length_keypoint = df.loc[df['original'], :].groupby(['length', 'merged_set'])[
                    'index_sample'].agg('count').reset_index().rename({'index_sample': 'count'}, axis=1)
                proba_df = pd.DataFrame(columns=['keypoint', 'merged_set'],
                                        data=df.loc[df['original'], ['keypoint', 'merged_set']].drop_duplicates())
                proba_df = pd.merge(proba_df, pd.merge(count_per_length_keypoint, total_count_keypoint, on=['merged_set'],
                                                       how='left'), on=['merged_set'], how='left')
                proba_df.loc[:, 'proba'] = proba_df['count'] / proba_df['total']
                proba_sorted = proba_df[['keypoint', 'length', 'proba']].sort_values(['keypoint', 'length'])

                h5_write_success = False
                if h5_mode:
                    for nan_name in ['0', '1', 'all']:
                        h5_path = os.path.join(outputdir, f'dataset_w-{nan_name}-nans.h5')
                        for config_tuple, config_name in config_registry.items():
                            try:
                                store_proba_in_h5_metadata(
                                    h5_path, config_name,
                                    df_init_proba, proba_sorted,
                                    list(config_tuple),
                                    config_attributes={
                                        'indep_keypoints': _cfg.indep_keypoints,
                                        'merge_keypoints': _cfg.get('merge_keypoints', False)
                                    }
                                )
                            except Exception as e:
                                logging.debug(f"Could not store proba in h5: {e}")
                if not h5_mode or not h5_write_success:
                    csv_path = os.path.join(outputdir, f'proba_missing_length{suffix}.csv')
                    proba_sorted.to_csv(csv_path, index=False)
                    logging.info(f"Wrote CSV (legacy): {csv_path}")

            df.loc[:, 'keypoint'] = df['merged_set']

        elif (not _cfg.merge_keypoints) and initial:
            # the counts here are the counts of starting points
            if not no_original_missing:
                logging.info('Computing the output proba files')
                total_count_keypoint = df.loc[df['original'], :].groupby(['keypoint'])['index_sample'].agg('count').reset_index().rename({'index_sample': 'total'}, axis=1)
                count_per_length_keypoint = df.loc[df['original'], :].groupby(['length', 'keypoint'])['index_sample'].agg('count').reset_index().rename({'index_sample': 'count'}, axis=1)
                proba_df = pd.merge(count_per_length_keypoint, total_count_keypoint, on=['keypoint'], how='left')
                proba_df.loc[:, 'proba'] = proba_df['count'] / proba_df['total']
                for kp in dataset_constants.KEYPOINTS:
                    if kp not in proba_df['keypoint'].unique():
                        proba_df.loc[proba_df.shape[0], :] = [0, kp, 1, 1, 1]

            proba_sorted = proba_df[['keypoint', 'length', 'proba']].sort_values(['keypoint', 'length'])

            h5_write_success = False
            if h5_mode:
                for nan_name in ['0', '1', 'all']:
                    h5_path = os.path.join(outputdir, f'dataset_w-{nan_name}-nans.h5')
                    for config_tuple, config_name in config_registry.items():
                        try:
                            success = store_proba_in_h5_metadata(
                                h5_path, config_name,
                                df_init_proba, proba_sorted,
                                list(config_tuple),
                                config_attributes={
                                    'indep_keypoints': _cfg.indep_keypoints,
                                    'merge_keypoints': _cfg.get('merge_keypoints', False)
                                }
                            )
                            h5_write_success = h5_write_success or success
                        except Exception as e:
                            logging.debug(f"Could not store proba in h5: {e}")

            if not h5_mode or not h5_write_success:                    # <-- ADD THIS BLOCK
                csv_path = os.path.join(outputdir, f'proba_missing_length{suffix}.csv')
                proba_sorted.to_csv(csv_path, index=False)
                logging.info(f"Wrote CSV (legacy): {csv_path}")

        def hist_length_original_vs_fake():
            plt.figure()
            bins = np.arange(0, dataset_constants.SEQ_LENGTH + 2) - 0.5
            if no_original_missing:
                plt.bar((bins[1:] + bins[:-1]) / 2, [1 / (len(bins) - 1)] * (len(bins) - 1), alpha=.5, label='original',
                        color='cornflowerblue')
            else:
                plt.hist(df.loc[df['original'] & (df['keypoint'] != 'non_missing'), 'length'], bins=bins, alpha=.5,
                         label='original', density=True, color='cornflowerblue')
            if not initial:
                plt.hist(df.loc[~df['original'] & (df['keypoint'] != 'non_missing'), 'length'], bins=bins, alpha=.5,
                         label='fake', density=True, color='seagreen')
            plt.title(f'Histogram of Missing Segment Length ({split_name}{dataset_type})')
            plt.legend()

        plot_save(hist_length_original_vs_fake, ~initial,
                  title=f'hist_length_original_vs_fake{suffix}',
                  only_png=False, outputdir=plots_dir)

        def hist_length_per_keypoint():
            keypoints = df.loc[df['keypoint'] != 'non_missing', 'keypoint'].unique()
            n_rows = int(np.ceil(np.sqrt(len(keypoints))))
            n_cols = int(np.ceil(len(keypoints) / n_rows))
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
            axes = axes.flatten()
            bins = np.arange(0, dataset_constants.SEQ_LENGTH + 2) - 0.5
            for ikp, kp in enumerate(keypoints):
                if not no_original_missing:
                    distrib = df.loc[(df['original']) & (df['keypoint'] == kp), 'length'].values
                    weights = np.ones_like(distrib) / len(distrib)
                    axes[ikp].hist(distrib, bins=bins, histtype='step', weights=weights,
                                   label='original', linewidth=2)
                else:
                    axes[ikp].plot((bins[1:] + bins[:-1]) / 2, [1 / (len(bins) - 1)] * (len(bins) - 1),
                                   label='original', linewidth=2)
                if not initial:
                    distrib = df.loc[(~df['original']) & (df['keypoint'] == kp), 'length'].values
                    weights = np.ones_like(distrib) / len(distrib)
                    axes[ikp].hist(distrib, bins=bins, histtype='step', weights=weights,
                                   label='fake', linewidth=2)
                axes[ikp].set_title(kp)
                if ikp == 0:
                    axes[ikp].legend()
            fig.suptitle(f'Histogram of Missing Segment Length per Keypoint ({split_name}{dataset_type})', fontsize=14, y=1.00)
            plt.tight_layout()

        if not (no_original_missing and initial):
            plot_save(hist_length_per_keypoint, ~initial, title=f'hist_length_per_keypoint{suffix}', only_png=True,
                          outputdir=plots_dir)

        def count_vs_keypoint():
            keypoints = df['keypoint'].unique()
            pivot_df = df.sample(min(df.shape[0] - 1, 5000), replace=False).groupby(['keypoint', 'original'])['index_sample'].agg('count').reset_index().rename({'index_sample': 'count'}, axis=1)
            pivot_df['count'] = pivot_df['count'].astype(float)
            if not no_original_missing:
                pivot_df.loc[pivot_df['original'], 'count'] /= pivot_df.loc[pivot_df['original'], 'count'].sum()
            pivot_df.loc[~pivot_df['original'], 'count'] /= pivot_df.loc[~pivot_df['original'], 'count'].sum()
            print(pivot_df['count'])
            flat_df = pivot_df.reset_index()
            flat_df['keypoint'] = flat_df['keypoint'].astype(str)
            sns.catplot(data=flat_df, x='count', hue='original', y='keypoint', orient='h', alpha=0.9,
                        height=max(5, len(keypoints) // 10))
            if no_original_missing:
                plt.axvline(x=1 / len(keypoints), label='original')

        if not (no_original_missing and initial):
            plot_save(count_vs_keypoint, ~initial, title=f'count_vs_keypoint{suffix}', only_png=False,
                      outputdir=plots_dir)

        # Plot distinct missing keypoints histogram for both indep and set-based keypoints
        plot_distinct_missing_keypoints(df, dataset_constants, plots_dir, 
                                       initial=initial, no_original_missing=no_original_missing,
                                       split_name=split_name, dataset_type=dataset_type, 
                                       suffix=suffix)

        def mean_length_per_keypoint_original_vs_fake():
            """Plot mean segment length per keypoint comparing original vs fake"""
            # Filter out 'non_missing' entries as they're aggregates
            df_kp = df.loc[df['keypoint'] != 'non_missing', :].copy()
            
            if len(df_kp) == 0:
                return
            
            # Get unique keypoints
            keypoints_list = sorted(df_kp['keypoint'].dropna().unique())
            
            # Calculate mean length for original and fake
            mean_lengths_original = []
            mean_lengths_fake = []
            
            for kp in keypoints_list:
                # Original mean
                orig_lengths = df_kp.loc[(df_kp['original']) & (df_kp['keypoint'] == kp), 'length']
                if len(orig_lengths) > 0:
                    mean_lengths_original.append(orig_lengths.mean())
                else:
                    mean_lengths_original.append(0)
                
                # Fake mean (if not initial)
                if not initial:
                    fake_lengths = df_kp.loc[(~df_kp['original']) & (df_kp['keypoint'] == kp), 'length']
                    if len(fake_lengths) > 0:
                        mean_lengths_fake.append(fake_lengths.mean())
                    else:
                        mean_lengths_fake.append(0)
                else:
                    mean_lengths_fake.append(0)
            
            # Create bar plot
            fig, ax = plt.subplots(figsize=(max(12, len(keypoints_list) * 0.8), 5))
            
            x = np.arange(len(keypoints_list))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, mean_lengths_original, width, label='original', 
                          alpha=0.7, color='cornflowerblue')
            
            if not initial:
                bars2 = ax.bar(x + width/2, mean_lengths_fake, width, label='fake', 
                              alpha=0.7, color='seagreen')
            
            ax.set_xlabel('Keypoint')
            ax.set_ylabel('Mean Segment Length')
            ax.set_title(f'Mean Missing Segment Length per Keypoint ({split_name}{dataset_type})')
            ax.set_xticks(x)
            ax.set_xticklabels(keypoints_list, rotation=45, ha='right')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
        
        if _cfg.indep_keypoints:
            plot_save(mean_length_per_keypoint_original_vs_fake, ~initial,
                    title=f'mean_length_per_keypoint_original_vs_fake{suffix}',
                    only_png=False, outputdir=plots_dir)

        logging.info(f'Done with initial = {initial}')

    # =====================================================================
    # BONUS: Process TEST dataset with AddMissing transform (preview of test distribution)
    # =====================================================================
    logging.info("=" * 80)
    logging.info("BONUS: Processing TEST dataset with AddMissing transform")
    logging.info("  Preview of what test missing distribution will look like when testing")
    logging.info("=" * 80)
    
    # Load probability files that were just generated
    # Try to load from h5 first
    h5_path = os.path.join(outputdir, 'dataset_w-all-nans.h5')
    length_proba_df = None
    init_proba = None
    
    if os.path.exists(h5_path):
        try:
            if config_registry:
                config_name = list(config_registry.values())[0]
                init_proba, length_proba_df = load_proba_from_h5_metadata(h5_path, config_name)
                if init_proba is not None and length_proba_df is not None:
                    logging.info(f"Loaded test proba from h5 metadata (config: {config_name})")
        except Exception as e:
            logging.debug(f"Could not load proba from h5: {e}")
    
    # Fallback to CSV
    if init_proba is None or length_proba_df is None:
        init_proba, length_proba_df = load_proba_from_csv_fallback(outputdir, suffix)
        if init_proba is not None and length_proba_df is not None:
            logging.info("Loaded test proba from CSV files (legacy format)")
    
    if init_proba is None or length_proba_df is None:
        logging.warning(f"Could not load proba data for test processing")
    else:
        # Create AddMissing transform
        n_distinct_missing = _cfg.add_missing.n_distinct_missing if 'n_distinct_missing' in _cfg.add_missing else None
        addmissing_transform = AddMissing_LengthProba(length_proba_df, dataset_constants.KEYPOINTS, init_proba,
                                                    proba_n_missing=None,
                                                    n_distinct_missing=n_distinct_missing,
                                                    divider=dataset_constants.DIVIDER,
                                                    indep_keypoints=_cfg.indep_keypoints,
                                                    pad=(0, 0), verbose=0, proba=1)
        transform = [addmissing_transform]
        
        # Reload test dataset with the transform applied
        _, _, test_dataset_with_transform = load_datasets(dataset_name=_cfg.dataset_name,
                                                           suffix='_w-all-nans',
                                                           dataset_constants=dataset_constants,
                                                           transform=transform,
                                                           dataset_type='supervised',
                                                           root_path=basedir,
                                                           outputdir=outputdir,
                                                           skeleton_file=_cfg.skeleton_file,
                                                           verbose=0)
        
        test_loader = DataLoader(test_dataset_with_transform, batch_size=1, shuffle=False)
        
        df_test = pd.DataFrame(columns=['index_sample', 'length', 'keypoint', 'original'])
        i_data = 0
        
        logging.info(f'Starting to process test data with {len(test_dataset_with_transform)} samples...')
        
        # Process test data with same logic as train (collect both original and fake)
        for data_dict in tqdm(test_loader):
            mask_holes = data_dict['mask_holes']
            mask_original = data_dict['original_mask']
            if torch.any(mask_original == 0):
                '''original hole'''
                out = find_holes(mask_holes[0], dataset_constants.KEYPOINTS, indep=_cfg.indep_keypoints)
                original = True
                for (_, length_nan, keypoint_name) in out:
                    df_test.loc[df_test.shape[0], :] = [i_data, int(length_nan), keypoint_name, original]
                out = find_holes(torch.sum(mask_holes[0], dim=1).view(mask_holes.shape[1], 1),
                                ['non_missing'], target_val=0)
                for (_, length_nan, name) in out:
                    df_test.loc[df_test.shape[0], :] = [i_data, int(length_nan), name, original]
                i_data += 1
            elif torch.all(mask_original == 1) and torch.any(mask_holes == 1):
                original = False
                out = find_holes(mask_holes[0], dataset_constants.KEYPOINTS, indep=_cfg.indep_keypoints)
                for (_, length_nan, keypoint_name) in out:
                    df_test.loc[df_test.shape[0], :] = [i_data, int(length_nan), keypoint_name, original]
                out = find_holes(torch.sum(mask_holes[0], dim=1).view(mask_holes.shape[1], 1),
                                ['non_missing'], target_val=0)
                for (_, length_nan, name) in out:
                    df_test.loc[df_test.shape[0], :] = [i_data, int(length_nan), name, original]
                i_data += 1
        
        df_test = df_test.convert_dtypes()
        logging.info(f'Done with test dataset processing')
        logging.info(f'[TEST] Collected {len(df_test[df_test["original"]])} original missing entries')
        logging.info(f'[TEST] Collected {len(df_test[~df_test["original"]])} artificially added missing entries')
        
        # Set split_name to 'test' for plot titles
        split_name_test = 'test'
        
        # Generate same plots as train data
        def hist_length_original_vs_fake_test():
            plt.figure()
            bins = np.arange(0, dataset_constants.SEQ_LENGTH + 2) - 0.5
            plt.hist(df_test.loc[df_test['original'] * (df_test['keypoint'] != 'non_missing'), 'length'], bins=bins, alpha=.5,
                     label='original', density=True, color='cornflowerblue')
            plt.hist(df_test.loc[~df_test['original'] * (df_test['keypoint'] != 'non_missing'), 'length'], bins=bins, alpha=.5,
                     label='fake', density=True, color='seagreen')
            plt.title(f'Histogram of Missing Segment Length ({split_name_test}{dataset_type})')
            plt.legend()

        plot_save(hist_length_original_vs_fake_test, True,
                  title=f'hist_length_original_vs_fake_test{suffix}',
                  only_png=False, outputdir=plots_dir)

        def hist_length_per_keypoint_test():
            keypoints = df_test.loc[df_test['keypoint'] != 'non_missing', 'keypoint'].unique()
            n_rows = int(np.ceil(np.sqrt(len(keypoints))))
            n_cols = int(np.ceil(len(keypoints) / n_rows))
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
            axes = axes.flatten()
            bins = np.arange(0, dataset_constants.SEQ_LENGTH + 2) - 0.5
            for ikp, kp in enumerate(keypoints):
                distrib = df_test.loc[(df_test['original']) & (df_test['keypoint'] == kp), 'length'].values
                weights = np.ones_like(distrib) / len(distrib) if len(distrib) > 0 else []
                axes[ikp].hist(distrib, bins=bins, histtype='step', weights=weights,
                               label='original', linewidth=2)
                distrib = df_test.loc[(~df_test['original']) & (df_test['keypoint'] == kp), 'length'].values
                weights = np.ones_like(distrib) / len(distrib) if len(distrib) > 0 else []
                axes[ikp].hist(distrib, bins=bins, histtype='step', weights=weights,
                               label='fake', linewidth=2)
                axes[ikp].set_title(kp)
                if ikp == 0:
                    axes[ikp].legend()
            fig.suptitle(f'Histogram of Missing Segment Length per Keypoint ({split_name_test}{dataset_type})', fontsize=14, y=1.00)
            plt.tight_layout()

        plot_save(hist_length_per_keypoint_test, True, title=f'hist_length_per_keypoint_test{suffix}', only_png=True,
                      outputdir=plots_dir)

        def count_vs_keypoint_test():
            keypoints = df_test['keypoint'].unique()
            pivot_df = df_test.sample(min(df_test.shape[0] - 1, 5000), replace=False).groupby(['keypoint', 'original'])['index_sample'].agg('count').reset_index().rename({'index_sample': 'count'}, axis=1)
            pivot_df['count'] = pivot_df['count'].astype(float)
            pivot_df.loc[pivot_df['original'], 'count'] /= pivot_df.loc[pivot_df['original'], 'count'].sum()
            pivot_df.loc[~pivot_df['original'], 'count'] /= pivot_df.loc[~pivot_df['original'], 'count'].sum()
            flat_df = pivot_df.reset_index()
            sns.catplot(data=flat_df, x='count', hue='original', y='keypoint', orient='h', alpha=0.9,
                        height=max(5, len(keypoints) // 10))

        plot_save(count_vs_keypoint_test, True, title=f'count_vs_keypoint_test{suffix}', only_png=False,
                  outputdir=plots_dir)

        if _cfg.indep_keypoints:
            def mean_length_per_keypoint_original_vs_fake_test():
                """Plot mean segment length per keypoint comparing original vs fake"""
                df_kp = df_test.loc[df_test['keypoint'] != 'non_missing', :].copy()
                
                if len(df_kp) == 0:
                    return
                
                keypoints_list = sorted(df_kp['keypoint'].dropna().unique())
                
                mean_lengths_original = []
                mean_lengths_fake = []
                
                for kp in keypoints_list:
                    orig_lengths = df_kp.loc[(df_kp['original']) & (df_kp['keypoint'] == kp), 'length']
                    if len(orig_lengths) > 0:
                        mean_lengths_original.append(orig_lengths.mean())
                    else:
                        mean_lengths_original.append(0)
                    
                    fake_lengths = df_kp.loc[(~df_kp['original']) & (df_kp['keypoint'] == kp), 'length']
                    if len(fake_lengths) > 0:
                        mean_lengths_fake.append(fake_lengths.mean())
                    else:
                        mean_lengths_fake.append(0)
                
                fig, ax = plt.subplots(figsize=(max(12, len(keypoints_list) * 0.8), 5))
                
                x = np.arange(len(keypoints_list))
                width = 0.35
                
                bars1 = ax.bar(x - width/2, mean_lengths_original, width, label='original', 
                              alpha=0.7, color='cornflowerblue')
                bars2 = ax.bar(x + width/2, mean_lengths_fake, width, label='fake', 
                              alpha=0.7, color='seagreen')
                
                ax.set_xlabel('Keypoint')
                ax.set_ylabel('Mean Segment Length')
                ax.set_title(f'Mean Missing Segment Length per Keypoint ({split_name_test}{dataset_type})')
                ax.set_xticks(x)
                ax.set_xticklabels(keypoints_list, rotation=45, ha='right')
                ax.legend()
                ax.grid(axis='y', alpha=0.3)
                plt.tight_layout()
            
            plot_save(mean_length_per_keypoint_original_vs_fake_test, True,
                    title=f'mean_length_per_keypoint_original_vs_fake_test{suffix}',
                    only_png=False, outputdir=plots_dir)
        
        logging.info("=" * 80)
        logging.info("Test dataset analysis completed")
        logging.info("=" * 80)


if __name__ == '__main__':
    """ LOGGING """
    logging.basicConfig(level=logging.INFO,
                        format=f'[%(levelname)s][%(asctime)s] %(message)s',
                        datefmt='%d-%b-%y %H:%M:%S')
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("numpy").setLevel(logging.WARNING)

    create_proba_missing_files()