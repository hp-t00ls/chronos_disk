import glob
import importlib.util
import os
import numpy as np
from omegaconf import OmegaConf
from scipy.io import loadmat

# -------------------------------------------------------------------------
# CONFIGURATION & HYDRA RESOLUTION
# -------------------------------------------------------------------------
IMPUTED_DIR = "/home/hippolyte/projects/my_DISK/results/imputed_datasets/INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper/imputed_original_data_format"

# 1. Load Imputation Config
run_dir = os.path.dirname(IMPUTED_DIR)
config_impute_path = os.path.join(run_dir, "config_impute.yaml")

if not os.path.exists(config_impute_path):
  raise FileNotFoundError(f"Could not find Hydra config at {config_impute_path}")

cfg_impute = OmegaConf.load(config_impute_path)

# 2. Find Dataset Directory
base_dir = cfg_impute.get("basedir", "/home/hippolyte/projects/my_DISK")
dataset_name = cfg_impute.dataset.name
dataset_path = os.path.join(base_dir, "datasets", dataset_name)

# 3. Load Dataset Constants to extract exact modeled keypoints
constants_path = os.path.join(dataset_path, "constants.py")
if os.path.exists(constants_path):
  spec = importlib.util.spec_from_file_location("constants", constants_path)
  dataset_constants = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(dataset_constants)
  MODELED_KEYPOINTS = getattr(dataset_constants, "KEYPOINTS", None)
else:
  MODELED_KEYPOINTS = None

# 4. Extract original_input_files from dataset's .hydra/config.yaml
dataset_config_file = os.path.join(dataset_path, ".hydra", "config.yaml")
if not os.path.exists(dataset_config_file):
  raise FileNotFoundError(
      f"Could not find dataset Hydra config at {dataset_config_file}"
  )

cfg_dataset = OmegaConf.load(dataset_config_file)
original_input_files = cfg_dataset.get("input_files", None)

print(f"Imputation Config : {config_impute_path}")
print(f"Dataset Path      : {dataset_path}")
print(f"Modeled Keypoints : {MODELED_KEYPOINTS}")
print("-" * 50)


# -------------------------------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------------------------------
def resolve_file_list(input_spec):
  if not input_spec:
    return []
  if isinstance(input_spec, OmegaConf) or hasattr(input_spec, "__iter__"):
    specs = (
        [str(x) for x in input_spec]
        if not isinstance(input_spec, str)
        else [input_spec]
    )
  else:
    specs = [str(input_spec)]

  files = []
  for spec in specs:
    if os.path.isdir(spec):
      files.extend(glob.glob(os.path.join(spec, "**", "*.mat"), recursive=True))
    elif os.path.isfile(spec):
      files.append(spec)
    else:
      files.extend(glob.glob(spec, recursive=True))
  return sorted(list(set(files)))


def count_nans_filtered(file_list, target_keypoints, label):
  print(f"\n--- Analyzing {label} (Filtered for Modeled Keypoints) ---")
  print(f"Files found: {len(file_list)}")

  if not file_list:
    print("❌ No data files resolved.")
    return 0, 0

  total_nans = 0
  total_elements = 0

  for fpath in file_list:
    try:
      mat = loadmat(fpath)
    except Exception as e:
      print(f"Error loading {fpath}: {e}")
      continue

    exp_name = [k for k in mat.keys() if not k.startswith("_")][0]

    try:
      traj_struct = mat[exp_name][0, 0]["Trajectories"][0, 0]["Labeled"]
      orig_labels_raw = traj_struct["Labels"][0, 0]
      orig_labels = [
          (
              str(item[0])
              if isinstance(item, np.ndarray) and len(item) > 0
              else str(item)
          )
          for item in orig_labels_raw[0]
      ]
      X = traj_struct["Data"][0, 0]
    except KeyError as e:
      print(f"Skipping non-Qualisys struct in {fpath}: {e}")
      continue

    # Determine axis positions for trajectory labels and coordinates
    num_labels = len(orig_labels)
    shape = X.shape

    traj_axis = None
    coord_axis = None
    for idx, dim in enumerate(shape):
      if dim == num_labels:
        traj_axis = idx
      elif dim in (3, 4):
        coord_axis = idx

    if traj_axis is None or coord_axis is None:
      print(f"Could not match shape {shape} with labels for file {fpath}")
      continue

    # Map target modeled keypoints to original indices
    if target_keypoints:
      kpt_indices = [
          orig_labels.index(k) for k in target_keypoints if k in orig_labels
      ]
    else:
      kpt_indices = list(range(num_labels))

    # Slice strictly: modeled keypoint indices along traj_axis, X/Y/Z (slice 0:3) along coord_axis
    idx_tuple = [slice(None)] * 3
    idx_tuple[traj_axis] = kpt_indices
    idx_tuple[coord_axis] = slice(0, 3)

    sliced_X = X[tuple(idx_tuple)].astype(float)
    total_nans += np.isnan(sliced_X).sum()
    total_elements += sliced_X.size

  print(f"Results    : {total_nans:,} NaNs out of {total_elements:,} total values")
  return total_nans, total_elements


# -------------------------------------------------------------------------
# EXECUTION
# -------------------------------------------------------------------------
orig_files = resolve_file_list(original_input_files)
imp_files = resolve_file_list(IMPUTED_DIR)

orig_nans, orig_total = count_nans_filtered(
    orig_files, MODELED_KEYPOINTS, "ORIGINAL DATA"
)
imp_nans, imp_total = count_nans_filtered(
    imp_files, MODELED_KEYPOINTS, "IMPUTED DATA"
)

print("\n" + "=" * 50)
print("TARGETED SANITY CHECK RESULTS (Modeled Keypoints XYZ only)")
print("=" * 50)
print(f"Original NaNs : {orig_nans:,} / {orig_total:,}")
print(f"Imputed NaNs  : {imp_nans:,} / {imp_total:,}")

if orig_nans > 0:
  imputed_count = orig_nans - imp_nans
  pct_reduction = (imputed_count / orig_nans) * 100
  print(
      f"\n✅ Successfully imputed {imputed_count:,} missing values"
      f" ({pct_reduction:.2f}% reduction)."
  )
else:
  print("\n⚠️ No NaNs detected in original files. Check dataset path resolution.")