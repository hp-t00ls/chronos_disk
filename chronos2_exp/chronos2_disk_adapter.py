"""
DISK → Chronos-2 Adapter (Advanced Numpy/Torch API)
Directly converts DISK 3D mocap arrays into the dictionary list format 
required by Chronos2Pipeline.predict_quantiles().

Modes:
- Multivariate (All): 1 dict containing a 2D array of (K*3, Context).
- Multivariate (Per-Keypoint): K dicts containing 2D arrays of (3, Context).
- Univariate: K*3 dicts containing 1D arrays of (Context,).
"""

import numpy as np
import torch
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_covariate_dicts(covariate_array, context_length, covariate_names):
    """
    Flattens a 3D covariate array into a dictionary of 1D arrays 
    as required by the Chronos-2 predict_quantiles API.
    """
    if covariate_array is None:
        return {}, {}
        
    T, K_cov, D = covariate_array.shape
    past_covs = covariate_array[:context_length]
    future_covs = covariate_array[context_length:]
    
    past_dict = {}
    future_dict = {}
    
    dim_names = ['x', 'y', 'z']
    for k in range(K_cov):
        name = covariate_names[k] if covariate_names else f"cov_{k}"
        for d in range(D):
            feature_name = f"{name}_{dim_names[d]}"
            # Extract 1D array over time for this specific coordinate
            past_dict[feature_name] = past_covs[:, k, d]
            future_dict[feature_name] = future_covs[:, k, d]
            
    return past_dict, future_dict


def disk_array_to_chronos_inputs(target_array: np.ndarray, 
                                 context_length: int, 
                                 multivariate: bool = True, 
                                 per_keypoint: bool = False,
                                 per_axis: bool = False,
                                 covariate_array: np.ndarray = None, 
                                 covariate_names: list = None,
                                 sequence_id: str = "seq_0") -> tuple:
    
    T, K_tgt, D = target_array.shape
    past_target = target_array[:context_length]
    ground_truth = target_array[context_length:]
    
    past_cov_dict, future_cov_dict = build_covariate_dicts(covariate_array, context_length, covariate_names)
    
    inputs = []
    group_ids = []
    
    # 1. Per-Axis Mode (Multivariate per axis)
    if multivariate and per_axis:
        dim_names = ['x', 'y', 'z']
        for d in range(D):
            # Extract all keypoints for this axis: (K_tgt, context_length)
            # Transposed for Chronos: (K_tgt, context_length)
            target_group = past_target[:, :, d].T 
            inputs.append({
                "target": target_group,
                "past_covariates": past_cov_dict,
                "future_covariates": future_cov_dict
            })
            group_ids.append(f"{sequence_id}__{dim_names[d]}")
            
    # 2. Per-Keypoint Mode
    elif multivariate and per_keypoint:
        for k in range(K_tgt):
            target_reshaped = past_target[:, k, :].T
            inputs.append({"target": target_reshaped, "past_covariates": past_cov_dict, "future_covariates": future_cov_dict})
            group_ids.append(f"{sequence_id}__kp{k}")
            
    # 3. Multivariate All
    elif multivariate:
        target_reshaped = past_target.reshape(context_length, K_tgt * 3).T
        inputs.append({"target": target_reshaped, "past_covariates": past_cov_dict, "future_covariates": future_cov_dict})
        group_ids.append(sequence_id)
            
    # 4. Univariate
    else:
        for k in range(K_tgt):
            for d in range(D):
                target_1d = past_target[:, k, d]
                inputs.append({"target": target_1d})
                group_ids.append(None)
    
    # Clean up empty covariate dicts
    for item in inputs:
        if "past_covariates" in item and not item["past_covariates"]:
            del item["past_covariates"]
            del item["future_covariates"]
            
    return inputs, ground_truth, group_ids

def reshape_chronos_output_to_disk(quantiles_list, K_tgt, per_axis=False):
    """
    Reconstructs the (Prediction_Time, Keypoints, 3) arrays from the 
    raw tensor outputs of predict_quantiles.
    
    Args:
        quantiles_list: List of quantile tensors (one per input dict)
        K_tgt: Number of keypoints
        per_axis: If True, expect 3 tensors (X, Y, Z); if False, expect K_tgt*3 flattened
    """
    if per_axis and len(quantiles_list) == 3:
        # Per-axis mode: 3 tensors, each (K_tgt, pred_len, num_quantiles)
        predictions_per_axis = []
        uncertainties_per_axis = []
        
        for axis_idx, q_tensor in enumerate(quantiles_list):
            if isinstance(q_tensor, torch.Tensor):
                q_tensor = q_tensor.cpu().numpy()
            
            if q_tensor.ndim == 2:
                q_tensor = q_tensor[np.newaxis, ...]
                
            num_vars, pred_len, num_q = q_tensor.shape
            assert num_vars == K_tgt, f"Per-axis tensor {axis_idx}: expected {K_tgt} keypoints, got {num_vars}"
            
            # Extract median and uncertainty for all keypoints in this axis
            median = q_tensor[:, :, 1] if num_q == 3 else q_tensor[:, :, 0]  # (K_tgt, pred_len)
            unc = (q_tensor[:, :, -1] - q_tensor[:, :, 0]) / 2.0 if num_q >= 3 else np.zeros((K_tgt, pred_len))
            
            predictions_per_axis.append(median)
            uncertainties_per_axis.append(unc)
        
        # Stack axes: (3, K_tgt, pred_len) -> transpose to (pred_len, K_tgt, 3)
        pred_mocap = np.stack(predictions_per_axis, axis=2)  # (K_tgt, pred_len, 3)
        pred_mocap = np.transpose(pred_mocap, (1, 0, 2))      # (pred_len, K_tgt, 3)
        
        unc_mocap = np.stack(uncertainties_per_axis, axis=2)  # (K_tgt, pred_len, 3)
        unc_mocap = np.transpose(unc_mocap, (1, 0, 2))        # (pred_len, K_tgt, 3)
        
    else:
        # Standard mode: outputs are flattened (x1, y1, z1, x2, y2, z2, ...)
        predictions_flat = []
        uncertainties_flat = []
        
        for q_tensor in quantiles_list:
            if isinstance(q_tensor, torch.Tensor):
                q_tensor = q_tensor.cpu().numpy()
                
            if q_tensor.ndim == 2:
                q_tensor = q_tensor[np.newaxis, ...]
                
            num_vars, pred_len, num_q = q_tensor.shape
            
            for v in range(num_vars):
                median = q_tensor[v, :, 1] if num_q == 3 else q_tensor[v, :, 0]
                unc = (q_tensor[v, :, -1] - q_tensor[v, :, 0]) / 2.0 if num_q >= 3 else np.zeros(pred_len)
                
                predictions_flat.append(median)
                uncertainties_flat.append(unc)
        
        # Stack the 1D trajectories: (K_tgt * 3, pred_len)
        predictions_stacked = np.stack(predictions_flat, axis=0)
        uncertainties_stacked = np.stack(uncertainties_flat, axis=0)
        
        # Transpose and reshape back to 3D Mocap space: (pred_len, K_tgt, 3)
        pred_mocap = predictions_stacked.T.reshape(-1, K_tgt, 3)
        unc_mocap = uncertainties_stacked.T.reshape(-1, K_tgt, 3)
    
    return pred_mocap, unc_mocap