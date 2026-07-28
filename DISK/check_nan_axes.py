import os
import numpy as np
import hydra
from omegaconf import DictConfig

from DISK.utils.utils import read_constant_file
from DISK.utils.dataset_utils import load_datasets


@hydra.main(version_base=None, config_path="conf", config_name="conf_create_dataset")
def check_nan_axes(_cfg: DictConfig) -> None:
    basedir = hydra.utils.get_original_cwd()
    outputdir = os.path.join(basedir, 'datasets', _cfg.dataset_name)
    constant_file_path = os.path.join(outputdir, 'constants.py')
    dataset_constants = read_constant_file(constant_file_path)

    train_dataset, val_dataset, test_dataset = load_datasets(
        dataset_name=_cfg.dataset_name,
        suffix='_w-all-nans',
        dataset_constants=dataset_constants,
        transform=None,
        dataset_type='supervised',
        root_path=basedir,
        outputdir=outputdir,
        skeleton_file=None,
        verbose=0,
    )

    # train_dataset is a ConcatDataset of per-config SupervisedDataset objects (H5 path)
    sub_datasets = train_dataset.datasets if hasattr(train_dataset, 'datasets') else [train_dataset]

    n_partial_total = 0
    n_checked_total = 0

    for ds_idx, ds in enumerate(sub_datasets):
        n_partial = 0
        n_checked = 0
        n_to_check = min(2000, len(ds))
        for i in range(n_to_check):
            x = ds._get_sample(i)['x']  # shape (T, K, C)
            n_checked += 1
            nan_per_channel = np.all(np.isnan(x), axis=(0, 1))  # shape (C,)
            if not (nan_per_channel.all() or not nan_per_channel.any()):
                n_partial += 1
                if n_partial == 1:
                    # print one concrete example for inspection
                    print(f'[example] sub-dataset {ds_idx}, sample {i}: '
                          f'per-channel all-NaN = {nan_per_channel}')

        print(f'sub-dataset {ds_idx} ({getattr(ds, "group_name", "npz")}): '
              f'{n_partial}/{n_checked} samples with axis-inconsistent all-NaN pattern')
        n_partial_total += n_partial
        n_checked_total += n_checked

    print(f'\nTOTAL: {n_partial_total}/{n_checked_total} samples flagged across all sub-datasets')


if __name__ == '__main__':
    check_nan_axes()