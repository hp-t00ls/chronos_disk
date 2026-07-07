import os
import numpy as np

infile = "/home/hippolyte/projects/behavior_data/npy bogna/data_CLB.npy"
out_dir = "/home/hippolyte/projects/behavior_data/npy bogna/ruoyu_split_CLB"

# Create the output directory if it doesn't exist
os.makedirs(out_dir, exist_ok=True)

# Load the original 4D array
arr = np.load(infile)
print(f"Loaded original array of shape: {arr.shape}")

yaml_list = []

# Save each clip as an independent file
for i in range(arr.shape[0]):
    clip = arr[i]  # shape will be (3600, 10, 3)
    
    # Create filename: e.g., clip_000.npy, clip_001.npy
    filename = f"clip_{i:03d}.npy"
    filepath = os.path.join(out_dir, filename)
    
    np.save(filepath, clip)
    yaml_list.append(f"- {filepath}")

print(f"\nSuccessfully saved {arr.shape[0]} individual .npy files to: {out_dir}")
print("\n=== COPY THIS INTO YOUR conf_create_dataset.yaml ===")
print("input_files:")
print("\n".join(yaml_list))