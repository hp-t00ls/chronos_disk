#!/usr/bin/env python3
"""
H5 Dataset Sanity Check - No hardcoded expectations
Validates structural integrity for heterogeneous datasets
"""
import h5py
import numpy as np
import sys
import os

def sanity_check_h5(h5_path):
    """
    Validate h5 dataset structural integrity:
    - Chopped data rank consistency (must be 4D: N, K, T, C)
    - Fulllength data rank consistency (must be 3D: K, T, C)
    - Lengths array matches sample count
    - No NaN in sample counts or shapes
    - Data types are sensible (float32/64)
    """
    
    if not os.path.exists(h5_path):
        print(f"❌ File not found: {h5_path}")
        return False
    
    print(f"\n{'='*80}")
    print(f"H5 SANITY CHECK: {os.path.basename(h5_path)}")
    print(f"{'='*80}\n")
    
    errors = []
    warnings = []
    unique_configs = set()
    stats = {
        'total_samples': 0,
        'total_files': 0,
        'splits': {},
    }
    
    with h5py.File(h5_path, 'r') as f:
        expected_divider = f.attrs.get('DIVIDER', 3)

        # Check top-level structure
        splits = list(f.keys())
        print(f"Splits found: {sorted(splits)}\n")
        
        for split_name in sorted(splits):
            print(f"{split_name}:")
            print("-" * 80)
            
            split_group = f[split_name]
            split_stats = {'configs': 0, 'samples': 0, 'files': 0}
            
            for config_name in sorted(split_group.keys()):
                config_group = split_group[config_name]
                unique_configs.add(config_name)
                
                # ========== CHOPPED DATA ==========
                if 'X' in config_group:
                    X = config_group['X']
                    shape = X.shape
                    dtype = X.dtype
                    
                    # Validate rank
                    if len(shape) != 4:
                        errors.append(f"  [{split_name}/{config_name}] Chopped X has rank {len(shape)} (expected 4)")
                        continue
                    
                    n_samples, n_kps, seq_len, n_channels = shape
                    
                    # Validate dimensions are reasonable
                    if n_samples <= 0:
                        errors.append(f"  [{split_name}/{config_name}] Invalid sample count: {n_samples}")
                    if n_kps <= 0:
                        errors.append(f"  [{split_name}/{config_name}] Invalid keypoint count: {n_kps}")
                    if seq_len <= 0:
                        errors.append(f"  [{split_name}/{config_name}] Invalid sequence length: {seq_len}")
                    if n_channels != expected_divider:
                        warnings.append(f"  [{split_name}/{config_name}] Channels: {n_channels} (dataset DIVIDER attr is {expected_divider})")
                    
                    # Validate dtype
                    if dtype not in [np.float32, np.float64]:
                        warnings.append(f"  [{split_name}/{config_name}] Dtype: {dtype} (expected float32/64)")
                    
                    # Check lengths array
                    if 'lengths' in config_group:
                        lengths = config_group['lengths']
                        if len(lengths) != n_samples:
                            errors.append(f"  [{split_name}/{config_name}] Lengths length ({len(lengths)}) != samples ({n_samples})")
                        
                        # Lengths should be positive
                        if np.any(lengths[:] <= 0):
                            errors.append(f"  [{split_name}/{config_name}] Lengths array contains non-positive values")
                    
                    print(f"  ✓ {config_name} (chopped)")
                    print(f"    Shape: {shape} (samples={n_samples}, keypoints={n_kps}, length={seq_len}, channels={n_channels})")
                    print(f"    Dtype: {dtype}, Compression: {X.compression or 'None'}")
                    
                    split_stats['configs'] += 1
                    split_stats['samples'] += n_samples
                
                # ========== FULLLENGTH DATA ==========
                x_indices = sorted([k for k in config_group.keys() if k.startswith('X_')])
                if x_indices:
                    print(f"  ✓ {config_name} (fulllength: {len(x_indices)} files)")
                    
                    for x_key in x_indices:
                        X_fl = config_group[x_key]
                        shape_fl = X_fl.shape
                        dtype_fl = X_fl.dtype
                        
                        # Validate rank
                        if len(shape_fl) != 3:
                            errors.append(f"  [{split_name}/{config_name}/{x_key}] Rank {len(shape_fl)} (expected 3)")
                            continue
                        
                        n_kps_fl, seq_len_fl, n_channels_fl = shape_fl

                        if n_kps_fl <= 0 or seq_len_fl <= 0:
                            errors.append(f"  [{split_name}/{config_name}/{x_key}] Invalid shape: {shape_fl}")
                        if n_channels_fl != expected_divider:
                            warnings.append(f"  [{split_name}/{config_name}/{x_key}] Channels: {n_channels_fl} (dataset DIVIDER attr is {expected_divider})")
                        
                        # Check for time metadata
                        time_key = x_key.replace('X_', 'time_')
                        if time_key in config_group:
                            time_data = config_group[time_key]
                            if len(time_data) != seq_len_fl:
                                errors.append(f"  [{split_name}/{config_name}] {time_key} length ({len(time_data)}) != X_{x_key} length ({seq_len_fl})")
                        
                        print(f"    {x_key}: shape={shape_fl}, dtype={dtype_fl}")
                        split_stats['files'] += 1
                
                # Check metadata
                if 'keypoints' in config_group.attrs:
                    try:
                        import json
                        kps = json.loads(config_group.attrs['keypoints'])
                        print(f"    Keypoints: {kps}")
                    except:
                        pass
                
                if 'max_dataset' in config_group.attrs and 'min_dataset' in config_group.attrs:
                    max_v = config_group.attrs['max_dataset']
                    min_v = config_group.attrs['min_dataset']
                    print(f"    Normalization bounds: min={min_v}, max={max_v}")

                if 'max_dist_bw_keypoints' in config_group.attrs:
                    max_dist = config_group.attrs['max_dist_bw_keypoints']
                    print(f"    Max Dist BW Keypoints: {max_dist:.4f}")
                else:
                    print("    Max Dist BW Keypoints: MISSING ⚠️")
            
            print(f"\n  {split_name} stats: {split_stats['configs']} configs, {split_stats['samples']} samples, {split_stats['files']} fulllength files\n")
            
            stats['splits'][split_name] = split_stats
            stats['total_samples'] += split_stats['samples']
            stats['total_files'] += split_stats['files']
    
    # Summary
    print(f"{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")
    print(f"Total samples (chopped): {stats['total_samples']}")
    print(f"Total unique configs: {len(unique_configs)}")
    print(f"Total fulllength files: {stats['total_files']}")
    print(f"Splits: {', '.join(stats['splits'].keys())}")
    print()
    
    if errors:
        print(f"❌ ERRORS FOUND ({len(errors)}):")
        for err in errors:
            print(err)
        return False
    
    if warnings:
        print(f"⚠️  WARNINGS ({len(warnings)}):")
        for warn in warnings:
            print(warn)
        print()
    
    print(f"✅ PASSED: H5 dataset is structurally healthy!")
    print(f"{'='*80}\n")
    return True


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python sanity_check_h5.py <path_to_h5>")
        print("Example: python sanity_check_h5.py datasets/salad/dataset_w-0-nans.h5")
        sys.exit(1)
    
    h5_path = sys.argv[1]
    success = sanity_check_h5(h5_path)
    sys.exit(0 if success else 1)