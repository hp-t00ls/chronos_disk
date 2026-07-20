import numpy as np
import matplotlib.pyplot as plt
import os
import argparse

def analyze_and_plot(imputed_path, original_path=None, kp_index=0, time_limit=500):
    print("=" * 60)
    print(f"Analyzing Imputed File: {os.path.basename(imputed_path)}")
    print("=" * 60)

    # 1. Load imputed data
    data_imp = np.load(imputed_path)
    
    # Check if it was saved as a structured array or a standard 3D array
    is_structured = data_imp.dtype.names is not None
    if is_structured:
        print(f"Format: Structured Array with fields: {data_imp.dtype.names}")
        # Convert to standard (Time, Keypoints, Coords) for easier plotting
        kp_names = data_imp.dtype.names
        data_imp_matrix = np.stack([data_imp[name] for name in kp_names], axis=1)
    else:
        print(f"Format: Standard Numpy Array")
        data_imp_matrix = data_imp
        kp_names = [f"Keypoint_{i}" for i in range(data_imp_matrix.shape[1])]

    print(f"Shape (Time, Keypoints, Dimensions): {data_imp_matrix.shape}")
    print(f"Total NaNs remaining: {np.isnan(data_imp_matrix).sum()}")
    print(f"Total exact zeros: {(data_imp_matrix == 0).sum()}")

    # 2. Load original data (if provided) for comparison
    data_orig_matrix = None
    if original_path and os.path.exists(original_path):
        print(f"\nLoading original file for comparison: {os.path.basename(original_path)}")
        data_orig = np.load(original_path)
        if data_orig.dtype.names is not None:
            data_orig_matrix = np.stack([data_orig[name] for name in data_orig.dtype.names], axis=1)
        else:
            data_orig_matrix = data_orig
            
        nans_orig = np.isnan(data_orig_matrix).sum()
        zeros_orig = (data_orig_matrix == 0).sum()
        print(f"Original NaNs: {nans_orig} | Original Zeros: {zeros_orig}")

    # 3. Visualization
    time_limit = min(time_limit, data_imp_matrix.shape[0])
    t_steps = np.arange(time_limit)
    
    kp_name = kp_names[kp_index]
    dimensions = data_imp_matrix.shape[2]
    
    fig, axes = plt.subplots(dimensions, 1, figsize=(14, 3 * dimensions), sharex=True)
    if dimensions == 1: axes = [axes] # Handle 1D edge case safely
    
    dim_labels = ['X', 'Y', 'Z']
    
    for d in range(dimensions):
        ax = axes[d]
        
        # Plot Imputed (Continuous Line)
        ax.plot(t_steps, data_imp_matrix[:time_limit, kp_index, d], 
                label='Imputed', color='red', alpha=0.8, linewidth=2)
        
        # Plot Original (Dots) if available
        if data_orig_matrix is not None:
            ax.plot(t_steps, data_orig_matrix[:time_limit, kp_index, d], 
                    label='Original (Raw)', color='black', marker='o', 
                    linestyle='None', markersize=3, alpha=0.7)
            
        ax.set_ylabel(f"{dim_labels[d] if d < 3 else f'Dim {d}'} Coordinate")
        ax.grid(True, linestyle='--', alpha=0.6)
        if d == 0:
            ax.legend(loc="upper right")
            ax.set_title(f"Trajectory for {kp_name} (First {time_limit} frames)")

    axes[-1].set_xlabel("Time (Frames)")
    plt.tight_layout()
    
    plot_name = f"check_{os.path.basename(imputed_path).replace('.npy', '.png')}"
    plt.savefig(plot_name)
    print(f"\nPlot saved as {plot_name} in current directory.")
    print("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check imputed .npy files")
    parser.add_argument("--imputed", type=str, required=True, help="Path to the imputed .npy file")
    parser.add_argument("--original", type=str, default=None, help="Path to the original raw .npy file (optional)")
    parser.add_argument("--kp", type=int, default=0, help="Keypoint index to plot (default: 0)")
    parser.add_argument("--frames", type=int, default=500, help="Number of frames to plot (default: 500)")
    
    args = parser.parse_args()
    analyze_and_plot(args.imputed, args.original, args.kp, args.frames)