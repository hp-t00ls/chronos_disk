import os
import numpy as np
from glob import glob

# 1. Point this to the original_data_format folder where the imputed clips were just saved
imputed_dir = "/home/hippolyte/projects/my_DISK/datasets/ruoyu_FL2_stride30_30Hz_to_30Hz_like_in_paper/original_data_format_imputed"

# 2. Output files
out_file = os.path.join(imputed_dir, "imputed_data_4D.npy")

# 3. Get all clip files and sort them alphabetically to preserve original order
clip_files = sorted(glob(os.path.join(imputed_dir, "clip_*.npy")))

print(f"Found {len(clip_files)} clips in {imputed_dir}")

# 4. Load all the clips into a list
clips = []
for f in clip_files:
    clips.append(np.load(f))

# 5. Reconstruct the 4D array: shape (199, 3600, 10, 3)
data_4d = np.stack(clips, axis=0)
print(f"Reconstructed 4D shape: {data_4d.shape}")
np.save(out_file, data_4d)
print(f"Saved 4D file to: {out_file}")