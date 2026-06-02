import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import umap
import seaborn as sns
import importlib.util
from tqdm import tqdm
from matplotlib.lines import Line2D

from DISK.utils.dataset_utils import load_datasets
from DISK.utils.transforms import ViewInvariant, NormalizeCube

OUTPUT_DIR = "/home/hippolyte/projects/my_DISK/results/big_picture/output_raw_umaps"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Full paths to each dataset directory
DATASET_PATHS = [
    '/home/hippolyte/projects/my_DISK/datasets/INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper',
    '/home/hippolyte/projects/my_DISK/datasets/INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper',
]
DATASET_SUFFIX   = '_w-0-nans'
SAMPLES_PER_DATASET = 2000


class ConstantsWrapper:
    def __init__(self, module):
        self.KEYPOINTS   = module.KEYPOINTS
        self.N_KEYPOINTS = len(module.KEYPOINTS)
        self.DIVIDER     = module.DIVIDER
        self.SEQ_LENGTH  = module.SEQ_LENGTH
        self.W_RESIDUALS = module.W_RESIDUALS


def load_constants(dataset_path):
    """Load constants.py from the dataset directory given its full path."""
    path = os.path.join(dataset_path, 'constants.py')
    spec = importlib.util.spec_from_file_location("constants", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return ConstantsWrapper(module)


def get_transforms(constants):
    idx_frame = int(constants.SEQ_LENGTH / 2)
    return [
        ViewInvariant(proba=1, divider=constants.DIVIDER, verbose=0,
                      outputdir='./output', index_frame=idx_frame),
        NormalizeCube(proba=1, divider=constants.DIVIDER, verbose=0,
                      outputdir='./output')
    ]


def extract_samples(dataset, n_samples):
    """Return one feature vector per sample: all keypoints concatenated.

    Input  X shape : (T, K, 3)   [frames, keypoints, coords]
    Output shape   : (n_samples, T * K * 3)
    """
    features = []
    print(f"  -> Extracting {n_samples} samples (K keypoints × T frames × 3 coords)...")
    indices = np.random.permutation(len(dataset))[:n_samples]

    for idx in tqdm(indices, leave=False):
        x = dataset[idx]['X']
        if isinstance(x, torch.Tensor):
            x = x.numpy()

        # flatten all frames, keypoints, and coords into a single vector
        features.append(x.reshape(-1))

    return np.array(features)


def plot_umap(features, dataset_labels, output_path, title=None):
    """Compute and plot the UMAP embedding, one point per sample coloured by dataset."""
    if len(features) < 5:
        print("  [WARNING] Not enough points for UMAP. Skipping.")
        return

    print(f"Running UMAP on {len(features)} points...")
    n_neighbors = 15 if len(features) < 1000 else 50
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, random_state=42)
    embedding = reducer.fit_transform(features)

    plt.figure(figsize=(12, 9))
    unique_datasets = np.unique(dataset_labels)

    # one colour + shape per dataset
    palette    = sns.color_palette("tab10", n_colors=len(unique_datasets))
    markers    = ['o', '^', 's', 'D']
    color_map  = {ds: palette[i]              for i, ds in enumerate(unique_datasets)}
    marker_map = {ds: markers[i % len(markers)] for i, ds in enumerate(unique_datasets)}

    for ds in unique_datasets:
        mask = (dataset_labels == ds)
        plt.scatter(
            embedding[mask, 0], embedding[mask, 1],
            c=[color_map[ds]], marker=marker_map[ds],
            s=30, alpha=0.2, linewidth=0.0, 
            zorder=2
        )

    if title:
        plt.title(title, fontsize=14, fontweight='bold', pad=20)

    # one entry per dataset (colour + shape)
    legend_handles = [
        Line2D([0], [0], marker=marker_map[ds], color='w',
               markerfacecolor=color_map[ds], markersize=10,
               label=os.path.basename(ds))
        for ds in unique_datasets
    ]
    plt.legend(handles=legend_handles, bbox_to_anchor=(1, 1), loc='upper left',
               title="Datasets", fontsize=10)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Saved plot: {output_path}\n")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    all_features   = []
    all_ds_labels  = []

    # load and extract features for each dataset
    for dataset_path in DATASET_PATHS:
        dataset_name = os.path.basename(dataset_path)
        print(f"\nProcessing {dataset_name}...")

        constants  = load_constants(dataset_path)
        transforms = get_transforms(constants)

        print(f"\n--- Keypoint order for {dataset_name} ({constants.N_KEYPOINTS} kps) ---")
        for i, name in enumerate(constants.KEYPOINTS):
            print(f"  [{i:02d}] {name}")
        print("-" * 30)

        # load_datasets does os.path.join(root_path, dataset_name) internally,
        # so root_path must be the grandparent (two levels up from the dataset dir)
        train_ds, _, _ = load_datasets(
            dataset_name=dataset_name, dataset_constants=constants, dataset_type='supervised',
            suffix=DATASET_SUFFIX, root_path=os.path.dirname(os.path.dirname(dataset_path)),
            transform=transforms, outputdir='./output', skeleton_file=None
        )
        n_samples_to_use = min(len(train_ds), SAMPLES_PER_DATASET)

        # one vector per sample: T * K * 3 dimensions
        feats = extract_samples(train_ds, n_samples_to_use)

        all_features.append(feats)
        # use the full path as a stable unique key; basename used only for display
        all_ds_labels.append(np.full(len(feats), dataset_path))

    # concatenate all datasets and project to UMAP
    if len(all_features) > 0:
        combined_features  = np.concatenate(all_features)
        combined_ds_labels = np.concatenate(all_ds_labels)

        output_path = os.path.join(OUTPUT_DIR, "umap_per_sample.png")

        dataset_names_short = [os.path.basename(p) for p in DATASET_PATHS]
        plot_title = (
            f"UMAP: Samples coloured by dataset: {' vs '.join(dataset_names_short)}\n"
            f"(Features: K × T × 3 per sample | Samples per dataset: {SAMPLES_PER_DATASET})"
        )

        plot_umap(combined_features, combined_ds_labels, output_path, title=plot_title)