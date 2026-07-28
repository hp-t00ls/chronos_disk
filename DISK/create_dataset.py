import os
import tqdm
import shutil
import numpy as np
import scipy.io
import pandas as pd
import pickle
import h5py
import json
import gc
import logging
import hydra
import subprocess
import sys
from omegaconf import DictConfig
from DISK.utils.dataset_utils import create_dataset_summary

def chop_coordinates_in_timeseries(time_vect: np.array,
                                   coordinates: np.array,
                                   stride: int = 1,
                                   length: int = 1,
                                   th_std: float = 0):
    """
    :param time_vect: 1D numpy array
    :param coordinates: 3D numpy array (timepoints, keypoints, 3)
    Should be in _cfg:
    :param length: in timepoints
    :param stride: in timepoints
    :param th_std: to remove sequences that are too flat (used for DF3D)

    :return:
    dataset: numpy array of chopped sequences
    lengths: 1D numpy array of lengths of these sequences
    times: 1D numpy array of the starting timepoint of these sequences
    """

    breakpoints = np.where(np.diff(list(time_vect)) > 1)[0]
    breakpoints = np.insert(breakpoints, 0, 0)  # add first point = index 0
    breakpoints = np.insert(breakpoints, len(breakpoints),
                            len(time_vect))  # add last point = index len of the vector
    good_segments = np.where(np.diff(breakpoints) >= length)[0]  # is the segment longer than our lower bound
    dataset = []
    lengths = []
    times = []
    if len(good_segments) == 0:
        logging.debug('No long enough segments.')
    for index_good_segment in good_segments:
        data = coordinates[breakpoints[index_good_segment] + 1: breakpoints[index_good_segment + 1]]

        i = 0
        while len(data) - i * stride > length:
            subdata = data[int(i * stride): int(i * stride) + length, ...]
            # Standard sub_std calc (ignores NaNs naturally if present, or works on standard 3D)
            std_calc_data = subdata[..., :3] if subdata.shape[-1] >= 3 else subdata
            sub_std = np.max(np.nanmean(np.nanstd(std_calc_data, axis=0), axis=1)) if np.any(~np.isnan(std_calc_data)) else 0
            
            if th_std == 0 or (th_std > 0 and sub_std > th_std):
                times.append(time_vect[breakpoints[index_good_segment] + 1 + int(i * stride)])
                lengths.append(length)
                dataset.append(subdata.reshape(length, -1))
            i += 1
    dataset = np.array(dataset) if len(dataset) > 0 else np.array([])
    lengths = np.array(lengths) if len(lengths) > 0 else np.array([])
    times = np.array(times) if len(times) > 0 else np.array([])
    return dataset, lengths, times


def find_hole_nan(mask):
    # data shape (time, columns)
    out = []
    for ic in range(mask.shape[1]):
        start = 0
        while start < mask.shape[0]:
            if not np.any(np.isnan(mask[start:, ic])):
                break
            index_start_nan = np.where(np.isnan(mask[start:, ic]))
            start += index_start_nan[0][0]
            if np.any(~(np.isnan(mask[start:, ic]))):
                length_nan = np.where(~(np.isnan(mask[start:, ic])))[0][0]
            else:
                # the nans go until the end of the vector
                length_nan = mask.shape[0] - start
            out.append((start, length_nan, ic))
            start = start + length_nan
    return out  # returns a list of tuples (start, length_nan, keypoint_name)


def open_and_extract_data(f, file_type, dlc_likelihood_threshold):
    """
    :args f: (str) path to data file

    Supported formats:
       - .mat from QUALISYS software
       - .csv format with 3 columns per keypoints with names {kp}_x, {kp}_y, {kp}_z

    If keypoints not found in file, then they will be named '0', '1', '2', ...

    :return data: numpy array of shape (timesteps, n_keypoints, 2D or 3D)
    :return keypoints: list of keypoint names as strings
    """
    if file_type == 'mat_dannce':
        mat = scipy.io.loadmat(f)
        # for Rat7M dataset
        data = np.moveaxis(np.array(list(mat['mocap'][0][0])), 1, 0)
        keypoints = list(mat['mocap'][0][0].dtype.fields.keys())

    elif file_type == 'mat_qualisys':
        # for in house mouse data, QUALISYS software
        mat = scipy.io.loadmat(f)
        exp_name = [m for m in mat.keys() if m[:2] != '__'][0]  ## TOCHANGE
        data = np.moveaxis(mat[exp_name][0, 0]['Trajectories'][0, 0]['Labeled']['Data'][0, 0],
                           2, 0)
        keypoints = [label[0].replace('coordinate', 'coord') for label in
                     mat[exp_name][0, 0]['Trajectories'][0, 0]['Labeled']['Labels'][0, 0][0]]

        # very important
        # make sure the keypoints are always in the same order even if not saved so in the original files
        new_order = np.argsort(keypoints)
        keypoints = [keypoints[n] for n in new_order]
        data = data[:, new_order, :]

    elif file_type == 'simple_csv':
        ## for fish data from Liam
        df = pd.read_csv(f)  # columns time, keypoint_x, kp_y, kp_z
        # sort the keypoints with np.unique
        keypoints = list(np.unique([c.rstrip('_xyz') for c in df.columns if c.endswith('_x') or c.endswith('_y') or c.endswith('_z')]))
        columns = []
        for k in keypoints:
            columns.extend([k + '_x', k + '_y', k + '_z'])
        # get the columns corresponding to sorted keypoints so the data can be stacked
        data = df.loc[:, columns].values.reshape((df.shape[0], len(keypoints), -1))

    elif file_type == 'npy':
        ## for human MoCap files
        data = np.array(np.load(f))
        logging.info(f'[WARNING][CREATE_DATASET][OPEN_AND_EXTRACT_DATA function][NPY INPUT FILES] keypoints cannot be loaded from input files. '
                     f'Expected behavior: the columns correspond to the keypoints and are in fixed order')
        # WARNING - here no information about keypoint, so we expect that the columns match for every file
        keypoints = [f'{i:02d}' for i in range(data.shape[1])]

    elif file_type == 'df3d_pkl':
        ## for DeepFly data
        with open(f, 'rb') as openedf:
            pkl_content = pickle.load(openedf)
        data = pkl_content['points3d']
        logging.info(f'[WARNING][CREATE_DATASET][OPEN_AND_EXTRACT_DATA function][PKL INPUT FILES] keypoints cannot be loaded from input files. '
                     f'Expected behavior: the columns correspond to the keypoints and are in fixed order')
        keypoints = [f'{i:02d}' for i in range(data.shape[1])]

    elif file_type == 'dlc_csv':
        ## for csv from DeepLabCut
        df = pd.read_csv(f, header=[1, 2])
        keypoints = [bp for bp in df.columns.levels[0] if bp != 'bodyparts']
        keypoints.sort()
        coordinates = [c for c in df.columns.levels[1] if c != 'likelihood' and c != 'coords']
        likelihood_columns = []
        for k in keypoints:
            likelihood_columns.append((k, 'likelihood'))

        columns = []
        for k in keypoints:
            for c in coordinates:
                df.loc[df.loc[:, (k, 'likelihood')] <= dlc_likelihood_threshold, (k, c)] = np.nan
                columns.append((k, c))
        data = df.loc[:, columns].values.reshape((df.shape[0], len(keypoints), -1))

    elif file_type == 'dlc_h5':
        content = h5py.File(f)
        extracted_content = np.vstack([c[1] for c in content['df_with_missing']['table'][:]])
        mask_columns_likelihood = np.all((extracted_content <= 1) * (extracted_content >= 0), axis=0)
        likelihood_columns = extracted_content[:, mask_columns_likelihood] <= dlc_likelihood_threshold
        coordinates_columns = extracted_content[:, ~mask_columns_likelihood]
        n_dim = coordinates_columns.shape[1] / likelihood_columns.shape[1]
        assert int(n_dim) == n_dim
        n_dim = int(n_dim)
        for i_dim in range(n_dim):
            coordinates_columns[:, i_dim::n_dim][likelihood_columns] = np.nan
        data = coordinates_columns.reshape((coordinates_columns.shape[0], -1, n_dim))
        keypoints = [f'{i:02d}' for i in range(data.shape[1])]

    elif file_type == 'sleap_h5':
        ## compatibility with SLEAP analysis h5 files
        with h5py.File(f, 'r') as openedf:
            if 'tracks_3D_smooth' in openedf.keys():
                data = openedf['tracks_3D_smooth'][:]
                data = np.moveaxis(data, 1, 3)
                keypoints = [str(i) for i in range(data.shape[1])]
            else:
                data = openedf['tracks'][:].T
                keypoints = [n.decode() for n in openedf["node_names"][:]]

        if data.shape[3] > 1:
            new_keypoints = []
            for animal_id in range(data.shape[3]):
                new_keypoints.extend([f'animal{animal_id}_{k}' for k in keypoints])
            keypoints = new_keypoints
            data = np.moveaxis(data, 3, 1).reshape(data.shape[0], -1, data.shape[2])
        else:
            data = data[..., 0]

        new_order = np.argsort(keypoints)
        keypoints = [keypoints[n] for n in new_order]
        data = data[:, new_order]

    else:
        raise ValueError(f'File format not understood {f}, should be one of the following: mat_dannce, '
                         f'mat_qualisys,simple_csv, dlc_csv, npy, df3d_pkl, sleap_h5')

    keypoints = [k.replace(' ', '_') for k in keypoints]
    return data, keypoints


def _append_to_h5_partition(grp, config_name, keypoints_list, c_data, c_len=None, c_time=None, c_file=None, is_full_length=False):
    cfg_grp = grp.require_group(config_name)
    if 'keypoints' not in cfg_grp.attrs:
        cfg_grp.attrs['keypoints'] = json.dumps(keypoints_list)

    if is_full_length:
        ds_idx = len([k for k in cfg_grp.keys() if k.startswith('X_')])
        cfg_grp.create_dataset(f'X_{ds_idx}', data=c_data, dtype=np.float32)
        cfg_grp.create_dataset(f'time_{ds_idx}', data=c_time, dtype=np.float64)
        cfg_grp.attrs[f'file_{ds_idx}'] = c_file
    else:
        if 'X' not in cfg_grp:
            trailing = c_data.shape[1:]
            chunk_size = max(1, (1024 * 1024) // (np.prod(trailing) * 4))
            cfg_grp.create_dataset('X', shape=(0, *trailing), maxshape=(None, *trailing), chunks=(chunk_size, *trailing), dtype=np.float32)
            cfg_grp.create_dataset('lengths', shape=(0,), maxshape=(None,), chunks=(chunk_size,), dtype=np.int64)
            
        old_size = cfg_grp['X'].shape[0]
        n_new = c_data.shape[0]
        
        cfg_grp['X'].resize(old_size + n_new, axis=0)
        cfg_grp['X'][old_size:] = c_data
        
        cfg_grp['lengths'].resize(old_size + n_new, axis=0)
        cfg_grp['lengths'][old_size:] = c_len


@hydra.main(version_base=None, config_path="conf", config_name="conf_create_dataset")
def create_dataset(_cfg: DictConfig) -> None:
    basedir = hydra.utils.get_original_cwd()
    logging.info(f'[BASEDIR] {basedir}')
    outputdir = os.path.join(basedir, 'datasets', _cfg.dataset_name)
    os.makedirs(outputdir, exist_ok=True)
    constant_file_path = os.path.join(outputdir, 'constants.py')

    th_std = 0.2 if 'DF3D' in _cfg.dataset_name else 0
    logging.info(f'THRESHOLD TO REMOVE FLAT SAMPLES: {th_std}')

    p_train_val_test = np.array([0, 0.7, 0.85, 1])
    nan_modalities = [0, 1, np.inf]
    nan_modalities_names = ['0', '1', 'all']
    partitions = ['train', 'val', 'test']

    dataset_format = _cfg.get('format', 'h5')  # Auto-default to h5, fallback to npz if requested

    # Initialize storage structures depending on format
    if dataset_format == 'h5':
        h5_files = {}
        for nan_name in nan_modalities_names:
            h5_path = os.path.join(outputdir, f'dataset_w-{nan_name}-nans.h5')
            h5_files[nan_name] = h5py.File(h5_path, 'w')
            for p in partitions:
                h5_files[nan_name].require_group(p)
                h5_files[nan_name].require_group(f'fulllength_{p}')
        config_registry = {}
    else:
        dataset = {}
        data_lengths = {}
        fulllength_data = {}
        fulllength_time = {}
        fulllength_maxlength = {}
        fulllength_original_files = {}

        for n in nan_modalities_names:
            for t in partitions:
                dataset[(n, t)] = []
                data_lengths[(n, t)] = []
                fulllength_data[(n, t)] = []
                fulllength_original_files[(n, t)] = []
                fulllength_time[(n, t)] = []
                fulllength_maxlength[(n, t)] = []

    canonical_keypoint_order = None
    old_keypoints = None

    pbar = tqdm.tqdm(enumerate(_cfg.input_files), total=len(_cfg.input_files))
    for i_file, f in pbar:
        if i_file % 10 == 1:
            partition = 'val'
        elif i_file % 10 == 2:
            partition = 'test'
        else:
            partition = 'train'

        try:
            data, keypoints = open_and_extract_data(f, _cfg.file_type, _cfg.dlc_likelihood_threshold)
        except Exception as e:
            logging.error(f"[ERROR] Failed to extract data from {f}: {e}")
            continue

        begin = _cfg.discard_beginning * _cfg.original_freq if _cfg.discard_beginning > 0 else 0
        end = - _cfg.discard_end * _cfg.original_freq if _cfg.discard_end > 0 else len(data)
        data = data[begin: end, :, :3]

        if _cfg.drop_keypoints is not None:
            indices = [keypoints.index(k) for k in _cfg.drop_keypoints if k in keypoints]
            other_indices = [i for i in range(len(keypoints)) if i not in indices]
            data = data[:, other_indices]
            keypoints = [keypoints[i] for i in other_indices]

        if _cfg.get('random_kp', False):
            if canonical_keypoint_order is None:
                rng = np.random.RandomState(_cfg.get('keypoint_order_seed', 42))
                canonical_keypoint_order = list(keypoints)
                rng.shuffle(canonical_keypoint_order)
            reorder_indices = [keypoints.index(k) for k in canonical_keypoint_order]
            data = data[:, reorder_indices]
            keypoints = [keypoints[i] for i in reorder_indices]

        if dataset_format == 'h5':
                    # Dynamically group different skeleton layouts into config subgroups
                    kp_tuple = tuple(keypoints)
                    if kp_tuple not in config_registry:
                        config_registry[kp_tuple] = f"config_{len(config_registry):02d}"
                    config_name = config_registry[kp_tuple]
        else:
            # Legacy NPZ requires a strictly uniform skeleton layout across all files
            if old_keypoints is None:
                old_keypoints = list(keypoints)
            elif len(set(old_keypoints).symmetric_difference(set(keypoints))) > 0:
                raise ValueError(f'Legacy NPZ format requires uniform keypoints. '
                                f'Mismatch found: {old_keypoints} vs {keypoints} in {f}')

        if dataset_format == 'h5':
            kp_tuple = tuple(keypoints)
            if kp_tuple not in config_registry:
                config_registry[kp_tuple] = f"config_{len(config_registry):02d}"
            config_name = config_registry[kp_tuple]

        if _cfg.fill_gap > 0:
            flattened_data = data.reshape(data.shape[0], -1)
            out = find_hole_nan(flattened_data)
            for start, length, index_column in out:
                if length <= _cfg.fill_gap and start > 0 and start + length < data.shape[0]:
                    interp = np.linspace(flattened_data[start - 1, index_column], flattened_data[start + length, index_column], length)
                    flattened_data[start: start + length, index_column] = interp
            data = flattened_data.reshape(data.shape)

        if _cfg.subsampling_freq < _cfg.original_freq:
            factor = int(_cfg.original_freq / _cfg.subsampling_freq)
            data = np.nanmean(data[:(len(data) // factor) * factor].reshape(-1, factor, data.shape[1], data.shape[2]), axis=1)

        time_vect = np.arange(data.shape[0])
        nb_nans_per_timestep = np.sum(np.isnan(data[..., 0]), axis=1)

        for nb_allowed_nans, nan_name in zip(nan_modalities, nan_modalities_names):
            mask_rows = nb_nans_per_timestep <= nb_allowed_nans
            new_data = data[mask_rows]
            new_time_vect = time_vect[mask_rows]
            
            if len(new_data) == 0:
                continue

            if dataset_format == 'h5':
                # HDF5 Streaming implementation
                if _cfg.sequential:
                    total_len = len(new_data)
                    indices_ttv = (total_len * p_train_val_test).astype('int')
                    for i_part, seq_partition in enumerate(partitions):
                        start_idx = indices_ttv[i_part]
                        end_idx = indices_ttv[i_part + 1]
                        if end_idx <= start_idx: continue
                        slice_data, slice_time = new_data[start_idx:end_idx], new_time_vect[start_idx:end_idx]
                        
                        fl_data, fl_time = slice_data.transpose(1, 0, 2), slice_time / _cfg.subsampling_freq
                        _append_to_h5_partition(h5_files[nan_name][f'fulllength_{seq_partition}'], config_name, keypoints, fl_data, c_time=fl_time, c_file=os.path.basename(f), is_full_length=True)

                        chopped_data, len_, _ = chop_coordinates_in_timeseries(slice_time, slice_data, length=_cfg.length, stride=_cfg.stride, th_std=th_std)
                        if len(chopped_data) > 0:
                            # Reshape flat back to (N, K, T, C)
                            chopped_3d = chopped_data.reshape(len(chopped_data), _cfg.length, len(keypoints), -1).transpose(0, 2, 1, 3)
                            _append_to_h5_partition(h5_files[nan_name][seq_partition], config_name, keypoints, chopped_3d, len_)
                else:
                    chopped_data, len_, _ = chop_coordinates_in_timeseries(new_time_vect, new_data, length=_cfg.length, stride=_cfg.stride, th_std=th_std)
                    if len(chopped_data) > 0:
                        chopped_3d = chopped_data.reshape(len(chopped_data), _cfg.length, len(keypoints), -1).transpose(0, 2, 1, 3)
                        _append_to_h5_partition(h5_files[nan_name][partition], config_name, keypoints, chopped_3d, len_)
                    
                    _append_to_h5_partition(h5_files[nan_name][f'fulllength_{partition}'], config_name, keypoints, new_data.transpose(1, 0, 2), c_time=new_time_vect / _cfg.subsampling_freq, c_file=os.path.basename(f), is_full_length=True)
            else:
                # Legacy NPZ RAM-Accumulation implementation
                if _cfg.sequential:
                    total_len = len(new_data)
                    indices_ttv = (total_len * p_train_val_test).astype('int')
                    for i_partition, part in enumerate(partitions):
                        sub_slice = new_data[indices_ttv[i_partition]: indices_ttv[i_partition + 1]]
                        sub_time = new_time_vect[indices_ttv[i_partition]: indices_ttv[i_partition + 1]]
                        chopped_data, len_, _ = chop_coordinates_in_timeseries(sub_time, sub_slice, length=_cfg.length, stride=_cfg.stride, th_std=th_std)
                        if len(chopped_data) > 0:
                            dataset[(nan_name, part)].extend(chopped_data)
                            data_lengths[(nan_name, part)].extend(len_)
                        crop_len = len(sub_slice)
                        if crop_len > 0:
                            fulllength_data[(nan_name, part)].append(sub_slice.reshape(crop_len, -1))
                            fulllength_time[(nan_name, part)].append(sub_time / _cfg.subsampling_freq)
                            fulllength_maxlength[(nan_name, part)].append(crop_len)
                            fulllength_original_files[(nan_name, part)].append(os.path.basename(f))
                else:
                    chopped_data, len_, _ = chop_coordinates_in_timeseries(new_time_vect, new_data, length=_cfg.length, stride=_cfg.stride, th_std=th_std)
                    if len(chopped_data) > 0:
                        dataset[(nan_name, partition)].extend(chopped_data)
                        data_lengths[(nan_name, partition)].extend(len_)
                        fulllength_data[(nan_name, partition)].append(new_data.reshape(new_data.shape[0], -1))
                        fulllength_time[(nan_name, partition)].append(new_time_vect / _cfg.subsampling_freq)
                        fulllength_maxlength[(nan_name, partition)].append(new_data.shape[0])
                        fulllength_original_files[(nan_name, partition)].append(os.path.basename(f))

        del data, new_data
        gc.collect()

    # Finalize HDF5 vs NPZ Saving
    if dataset_format == 'h5':
        for h5f in h5_files.values():
            h5f.close()
        create_dataset_summary(outputdir, file_format='h5')
    else:
        for nb_allowed_nans, nan_name in zip(nan_modalities, nan_modalities_names):
            for i_ttv, partition in enumerate(partitions):
                if len(dataset[(nan_name, partition)]) == 0:
                    continue
                subdata = np.stack(dataset[(nan_name, partition)], axis=0)
                sublengths = np.array(data_lengths[(nan_name, partition)])

                sub_fulllength_data = np.ones((len(fulllength_maxlength[(nan_name, partition)]), max(fulllength_maxlength[(nan_name, partition)]), subdata.shape[-1])) * (-1)
                for i_length, length in enumerate(fulllength_maxlength[(nan_name, partition)]):
                    sub_fulllength_data[i_length, :length] = fulllength_data[(nan_name, partition)][i_length]

                sub_fulllength_time = np.ones((len(fulllength_maxlength[(nan_name, partition)]), max(fulllength_maxlength[(nan_name, partition)]))) * (-1)
                for i_length, length in enumerate(fulllength_maxlength[(nan_name, partition)]):
                    sub_fulllength_time[i_length, :length] = fulllength_time[(nan_name, partition)][i_length]

                outputfile = os.path.join(outputdir, f'{partition}_dataset_w-{nan_name}-nans')
                np.savez(outputfile, X=subdata, lengths=sublengths)

                outputfile = os.path.join(outputdir, f'{partition}_fulllength_dataset_w-{nan_name}-nans')
                np.savez(outputfile, X=sub_fulllength_data, time=sub_fulllength_time, files=np.array(fulllength_original_files[(nan_name, partition)]))
        create_dataset_summary(outputdir, file_format='npz')

    logging.info('Writing constants.py...')
    with open(constant_file_path, 'w') as opened_file:
        txt = f"NUM_FEATURES = {len(keypoints) * 3}\n"
        txt += f"KEYPOINTS = {keypoints}\n"
        txt += f"N_KEYPOINTS = {len(keypoints)}\n"
        txt += f"DIVIDER = 3\n"
        txt += f"ORIG_FREQ = {_cfg.original_freq}\n"
        txt += f"FREQ = {_cfg.subsampling_freq}\n"
        txt += f"SEQ_LENGTH = {_cfg.length}\n"
        txt += f"STRIDE = {_cfg.stride}\n"
        txt += f"W_RESIDUALS = False\n"
        txt += f"FILE_TYPE = '{_cfg.file_type}'\n"
        txt += f"DLC_LIKELIHOOD_THRESHOLD = {_cfg.dlc_likelihood_threshold}\n"
        txt += f"RANDOMIZED_KEYPOINT_ORDER = {_cfg.get('random_kp', False)}\n"
        txt += f"KEYPOINT_ORDER_SEED = {_cfg.get('random_kp_seed', 42)}\n"
        opened_file.write(txt)
    
    ### AUTO PROBA MISSING FILES GENERATION
    auto_create_proba = _cfg.get('auto_create_proba_missing_files', True)
    if auto_create_proba:
        logging.info("==================================================")
        logging.info("Starting automatic probability missing files generation...")
        
        script_path = os.path.join(basedir, "DISK", "create_proba_missing_files.py")
        
        # Build the command with explicit overrides and format matching
        cmd = [
            sys.executable,
            script_path,
            f"dataset_name={_cfg.dataset_name}",
            "indep_keypoints=True",
            "merge_keypoints=False",
            "hydra.run.dir=.hydra_proba_temp",  
            "hydra.job.chdir=False",  
        ]
        
        logging.info(f"Running command: {' '.join(cmd)}")
        
        try:
            subprocess.run(cmd, cwd=basedir, check=True)
            logging.info("Probability missing files generation completed successfully.")
        except subprocess.CalledProcessError as e:
            logging.error(f"[ERROR][CREATE_DATASET] create_proba_missing_files subprocess failed with exit code {e.returncode}")
            logging.warning("You can still run create_proba_missing_files manually later if needed.")

    print('______ End of create_dataset ______')


if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG, format='[%(levelname)s][%(asctime)s] %(message)s', datefmt='%d-%b-%y %H:%M:%S')
    create_dataset()