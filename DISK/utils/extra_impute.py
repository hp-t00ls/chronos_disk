import numpy as np
import pandas as pd
import glob

# Path to the folder containing your imputed clips
folder_path = "datasets/ruoyu_FL2_stride30_30Hz_to_30Hz_like_in_paper/imputed_original_data_format"

for file in glob.glob(f"{folder_path}/*.npy"):
    data = np.load(file)
    shape = data.shape
    
    # Flatten to 2D (Time, Keypoints * Dims) for Pandas interpolation
    data_2d = data.reshape(shape[0], -1)
    df = pd.DataFrame(data_2d)
    
    # Interpolate across the gaps, then fill any remaining edge cases with the nearest value
    df.interpolate(method='linear', limit_direction='both', inplace=True)
    
    # Reshape back to (Time, Keypoints, 3)
    data_filled = df.to_numpy().reshape(shape)
    
    # Overwrite the file
    np.save(file, data_filled)
    print(f"Filled remaining NaNs in {file.split('/')[-1]}")