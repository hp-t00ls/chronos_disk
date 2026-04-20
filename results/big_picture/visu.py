import marimo

__generated_with = "0.21.1"
app = marimo.App(width="full")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import cv2
    import pandas as pd
    import os
    import numpy as np
    import csv
    import scipy.io as sio
    import scipy
    import yaml
    import inspect
    from pathlib import Path
    from tqdm import tqdm
    import re
    from typing import List, Dict, Optional 
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import matplotlib.gridspec as gridspec
    from datetime import datetime
    import h5py
    import ast
    import sys
    import json
    import pickle
    from scipy.stats import chi2_contingency, entropy
    from scipy.spatial.distance import jensenshannon
    import hydra
    from omegaconf import DictConfig, OmegaConf
    import logging


    return OmegaConf, Path, hydra, logging, np, os, pd, plt, re


@app.cell
def _():
    # Shared constants - Training metrics column mapping
    METRICS_COL_MAPPING = {
        'train_loss': 0,
        'train_rmse': 1,
        'eval_loss': 2,
        'eval_rmse': 3,
        'lr': 4
    }
    return (METRICS_COL_MAPPING,)


@app.cell
def _():
    def _calc_transformer_layer_params(d_model, dim_ff):
        """Calculate parameters for a single transformer layer."""
        return (4 * d_model +                          # 2x LayerNorm
                4 * (d_model**2 + d_model) +           # Q,K,V,O attention
                2 * (d_model * dim_ff + dim_ff))       # FFN

    def count_transformer_parameters(config, seq_len=60, n_keypoints=10):
        """
        Count parameters for non-hierarchical (transformer) models from config dict.

        Parameters:
        -----------
        config : dict
            Configuration dictionary (from .hydra/config.yaml)
        seq_len : int
            Sequence length for embeddings
        n_keypoints : int
            Number of keypoints for embeddings

        Returns:
        --------
        int : Total parameter count
        """
        net = config.get('network', config)
        d_model = net.get('d_model', 128)
        dim_ff = net.get('dim_ff', 128)
        num_layers = net.get('num_layers', 4)
        input_size = 3
        output_size = 3

        # Input encoding
        input_enc = (input_size * d_model + d_model +  # in_proj
                     seq_len * d_model +                # time_emb
                     n_keypoints * d_model +            # keypoints_emb
                     2 * d_model)                       # given_emb

        # Encoder layers
        encoder_layers = num_layers * _calc_transformer_layer_params(d_model, dim_ff)

        # Final: norm + output projection
        final = 2 * d_model + d_model * output_size + output_size

        return input_enc + encoder_layers + final

    def count_hierarchical_disk_parameters_from_config(config, seq_len=60, n_keypoints=10):
        """
        Count W0/W1 parameters from config dict (not yaml path).

        Parameters:
        -----------
        config : dict
            Configuration dictionary (from .hydra/config.yaml)
        seq_len : int
            Sequence length for embeddings
        n_keypoints : int
            Number of keypoints for embeddings

        Returns:
        --------
        dict : {'W0': w0_total, 'W1': w1_total, 'total': total}
        """
        net = config.get('network', config)

        # W1 config
        w1_d_model = net.get('d_model', 128)
        w1_dim_ff = net.get('dim_ff', 128)
        w1_num_layers = net.get('num_layers', 4)

        # W0 config
        pk = net.get('pk_encoder', {})
        w0_d_model = pk.get('d_model', 64)
        w0_dim_ff = pk.get('dim_ff', 64)
        w0_num_layers = pk.get('num_layers', 2)
        w0_d_latent = pk.get('d_latent', 32)

        # W0 parameters
        w0_total = (3 * w0_d_model + w0_d_model +              # in_proj
                    seq_len * w0_d_model +                      # time_emb
                    2 * w0_d_model +                            # given_emb
                    w0_num_layers * _calc_transformer_layer_params(w0_d_model, w0_dim_ff) +
                    2 * w0_d_model +                            # final_norm
                    w0_d_model * w0_d_latent + w0_d_latent)     # out_proj

        # W1 parameters
        w1_total = (w0_d_latent * w1_d_model + w1_d_model +    # in_proj (from latent)
                    seq_len * w1_d_model +                      # time_emb
                    n_keypoints * w1_d_model +                  # keypoints_emb
                    2 * w1_d_model +                            # given_emb
                    w1_num_layers * _calc_transformer_layer_params(w1_d_model, w1_dim_ff) +
                    2 * w1_d_model +                            # final_norm
                    2 * (w1_d_model * 3 + 3))                   # parameter_projection

        return {'W0': w0_total, 'W1': w1_total, 'total': w0_total + w1_total}

    return


@app.cell
def _(np, os):
    # TSV files for missingness probabilities (for downstream use in missingness-aware training and testing)
    K = 10
    n_missing_probs_dir = '/home/hippolyte/projects/my_DISK/datasets/bogna_n_missing_probs'
    for i in range(1, K + 1):
        # Create an array of zeros of length K
        probs = np.zeros(K)

        # Set the exact index to 1.0 (e.g., if i=1, index 0 becomes 1.0)
        probs[i - 1] = 1.0

        # Define the filename and path
        if i == K:
            tsv_path = os.path.join(n_missing_probs_dir, f'all_missing.tsv')
        else:
            tsv_path = os.path.join(n_missing_probs_dir, f'{i}_missing.tsv')

        # Save as Tab-Separated Values
        np.savetxt(tsv_path, probs, delimiter='\t', fmt='%.4f')
    return


@app.cell
def _(
    CP1A_clb,
    CP1A_fl2,
    CP1B_clb,
    CP1B_fl2,
    CalMS21_task1,
    INH1A_clb,
    INH1A_fl2,
    INH2B_clb,
    INH2B_fl2,
    MoS1aD_clb,
    MoS1aD_fl2,
    PAIRS,
    rat7M,
    rodent3D,
):
    # 1. Combine all the lists
    all_paths = INH1A_clb + INH2B_clb + MoS1aD_clb + CP1B_clb + CP1A_clb + rodent3D + rat7M + CP1A_fl2 + CP1B_fl2 + INH1A_fl2 + INH2B_fl2 + MoS1aD_fl2 + PAIRS + CalMS21_task1

    # 2. Print them in YAML format for copy-pasting
    for p in all_paths:
        print(f"- {p}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Datasets paths
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Bogna - TASK = Climbing
    """)
    return


@app.cell
def _():
    # CP1A Climbing - 16 files
    CP1A_clb = [
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S1_M14_MC2_CLB_12_09_2018_1300_proc_bij_8.11.2018_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S2_M15_MC2_CLB_12_09_2018_1350_proc_bij_9.11.2018_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S3_M1_MC3_CLB_12_09_2018_1450_proc_bij_12.11.2018_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S4_M19_MC2_CLB_12_09_2018_1540_proc_bij_13.11.2018_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S5_M14_MC2_CLB_14_09_2018_1000_proc_bij_26.11.2018_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S6_M15_MC2_CLB_14_09_2018_1100_proc_bij_13.11.2018_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S7_M1_MC3_CLB_14_09_2018_1430__proc_bij_15.11.2018_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S8_M19_MC2_CLB_14_09_2018_1530_proc_bij_15.11.2018_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S9_M14_MC2_CLB_18_09_2018_1330_proc_bij_16.11.2018_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S10_M15_MC2_CLB_18_09_2018_1430_proc_bij_16.11.2018_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S11_M1_MC3_CLB_18_09_2018_1530_proc_bij_19.11.2018_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S12_M19_MC3_CLB_18_09_2018_1600_proc_bij_19.11.2018_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S13_M14_MC2_CLB_21_09_2018_1300_proc_bij_19.11.2018_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S14_M15_MC2_CLB_21_09_2018_1400_proc_bij_19.11.2018_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S15_M1_MC3_CLB_21_09_2018_1500_proc_bij_20.11.2018_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S16_M19_MC3_CLB_21_09_2018_1530_bij_proc_23.11.2018_D.mat",
    ]

    # CP1B Climbing - 26 files
    CP1B_clb = [
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S1_M1_MC4_CLB_31_01_2019_12_00_proc_bij_2_04_2019_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S2_M2_MC4_CLB_31_01_2019_14_00_proc_bij_3_4_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S3_M3_MC4_CLB_31_01_2019_16_00_proc_bij_3_4_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S4_M4_MC5_CLB_1_02_2019_15_00_proc_bij_3_4_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S5_M5_MC5_CLB_1_02_2019_16_00_proc_bij_4_4_2019_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S6_M6_MC5_CLB_1_02_2019_17_00_proc_bij_4_4_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S7_M1_MC4_CLB_4_02_2019_10_00_proc_bij_4_4_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S8_M2_MC4_CLB_4_02_2019_11_00_proc_bij_5_4_2019_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S9_M3_MC4_CLB_4_02_2019_11_30_proc_bij_5_4_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S10_M4_MC5_CLB_4_02_2019_13_15_proc_BIJ_5.04_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S11_M5_MC5_CLB_4_02_2019_14_15_proc_bij_5_4_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S12_M6_MC5_CLB_4_02_2019_15_00_proc_bij_5_4_2019_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S13_M1_MC4_CLB_7_02_2019_10_00_proc_bij_5_5_2019_B_UNFINISHED.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S14_M2_MC4_CLB_7_02_2019_11_30_proc_bij_9_4_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S15_M3_MC4_CLB_7_02_2019_12_30_proc_bij_11_4_2019_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S16_M4_MC5_CLB_7_02_2019_1400_proc_bij_12_4_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S17_M5_MC5_CLB_7_02_2019_1440_proc_bij_14_04_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S18_M6_MC5_CLB_7_02_2019_1540_proc_bij_30_05_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S19_M1_MC4_CLB_12_02_2019_10_00_proc_bij_30_05_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S21_M3_MC4_CLB_12_02_2019_14_00_proc_bij_31_05_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S22_M4_MC5_CLB_12_02_2019_15_00_proc_bij_31_05_2019_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S23_M5_MC5_CLB_12_02_2019_16_00_proc_bij_31_05_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S24_M6_MC5_CLB_13_02_2019_10_00_proc_bij_31_05_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S25_M1_MC4_CLB_13_02_2019_13_00_proc_bij_31_05_2019_D_replication_noCOORD.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S26_M2_MC4_CLB_13_02_2019_15_00_proc_bij_31_05_2019_B_NOBACK.mat",
    ]

    # MoS1aD Climbing - 26 files
    MoS1aD_clb = [
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S1_M4_MC2_T1_CLB_2023_04_07_processed_THT_2024_01_23_bij_A2.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S2_M5_MC2_T2_CLB_2023_04_07_processed_THT_2024_04_09_bad_bij_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S5_M8_MC3_T2_CLB_2023_04_07_processed_THT_2024_01_31_bij_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S6_M9_MC3_T3_CLB_2023_04_07_processed_THT_2024_01_25_bij_A1.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S7_M10_MC3_T4_CLB_2023_04_07_processed_THT_2024_01_27_bij_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S8_M4_MC2_T1_CLB_2023_04_11_processed_THT_2024_01_27_bij_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S9_M5_MC2_T2_CLB_2023_04_11_processed_THT_2024_01_27_bij_A1.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S10_M6_MC2_T3_CLB_2023_04_11_processed_THT_2024_01_29_bij_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S12_M9_MC3_T3_CLB_2023_04_11_processed_THT_2024_01_29_bij_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S13_M10_MC3_T4_CLB_2023_04_11_processed_THT_2024_02_01_bij_A2.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S15_M5_MC2_T2_CLB_2023_04_14_processed_THT_2024_02_01_bij_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S16_M6_MC2_T3_CLB_2023_04_14_processed_THT_2024_02_01_bij_A1.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S19_M10_MC3_T4_CLB_2023_04_14_processed_THT_2024_02_02_bij_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S22_M6_MC2_T3_CLB_2023_04_18_processed_THT_2024_02_02_bij_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S23_M8_MC3_T2_CLB_2023_04_18_processed_THT_2024_02_03_bij_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S26_M4_MC2_T1_CLB_2023_04_21_processed_THT_2024_02_03_bij_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S29_M8_MC3_T2_CLB_2023_04_21_processed_THT_2024_02_03_bij_A2.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S30_M9_MC3_T3_CLB_2023_04_21_processed_THT_2024_02_03_bij_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S32_M4_MC2_T1_CLB_2023_04_25_processed_THT_2024_02_04_bij_A1.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S33_M5_MC2_T2_CLB_2023_04_25_processed_THT_2024_02_26_bij_A2.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S34_M5_MC2_T3_CLB_2023_04_25_processed_THT_2024_02_28_bij_A2.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S35_M8_MC3_T2_CLB_2023_04_25_processed_THT_2024_03_29_bij_A1.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S39_M10_MC3_T4_CLB_2023_04_28_25S_processed_THT_2024_04_01_bij_A1.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S40_M9_MC2_T3_CLB_2023_05_02_processed_THT_2024_04_01_bij_A2.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S41_M10_MC3_T4_CLB_2023_05_02_processed_THT_2024_04_01_bij_A1.mat",
    ]

    # INH1A Climbing - 30 files
    INH1A_clb = [
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S1_M1_MC6_CLB_17_04_2019_proc_bij_7_11_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S2_M2_MC6_CLB_17_04_2019_proc_bij_7_11_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S3_M3_MC6_CLB_17_04_2019_proc_bij_7_11_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S4_M4_MC7_CLB_17_04_2019_proc_bij_7_11_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S5_M5_MC7_CLB_18_04_2019_proc_bij_12_11_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S6_M6_MC7_CLB_18_04_2019_proc_bij_12_11_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S7_M7_MC8_CLB_18_04_2019_proc_bij_13_11_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S8_M8_MC8_CLB_18_04_2019_proc_bij_13_11-2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S9_M9_MC8_CLB_18_04_2019_proc_bij_14_1_2019_B_BAD.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S10_M10_MC8_CLB_18_04_2019_proc_bij_14_11_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S11_M1_MC6_CLB_22_04_2019_proc_bij_14_11_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S12_M2_MC6_CLB_22_04_2019_proc_bij_14_11_2019_A_NO_BACK.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S13_M3_MC6_CLB_22_04_2019_proc_bij_15_11_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S14_M4_MC7_CLB_22_04_2019_proc_bij_15_11_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S15_M5_MC7_CLB_22_04_2019_proc_bij_15_11_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S16_M6_MC7_CLB_22_04_2019_proc_bij_15_11_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S17_M7_MC8_CLB_22_04_2019_proc_bij_18_11_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S18_M8_MC8_CLB_22_04_2019_proc_bij_19_11_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S19_M9_MC8_CLB_22_04_2019_proc_bij_19_11_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S20_M10_MC8_CLB_2_04_2019_proc_bij_19_11_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S21_M1_MC6_CLB_25_04_2019_proc_bij_19_11_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S22_M2_MC6_CLB_25_04_2019_proc_bij_19_11_2019_B_No_BACK.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S23_M3_MC6_CLB_25_04_2019_proc_bij_20_11_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S24_M4_MC7_CLB_25_04_2019_proc_bij_20_11_2019_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S25_M5_MC7_CLB_25_04_2019_proc_bij_20_11_2019_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S26_M6_MC7_CLB_25_04_2019_proc_bij_20_11_2019_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S27_M7_MC8_CLB_25_04_2019_proc_bij_20_11_2019_C_NOT GOOD.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S28_M8_MC8_CLB_25_04_2019_PROC_BIJ_22_11_2019_B_NO_COORDINATES.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S29_M9_MC8_CLB_25_04_2019_proc_bij_28_11_2019_A_Very_BAD.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S30_M10_MC8_CLB_25_04_2019_proc_bij_6_01_2020_B.mat",
    ]

    # INH2B Climbing - 72 files
    INH2B_clb = [
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S1_M1_MC9_CLB_09_03_2020_bij_proc_13_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S2_M2_MC9_CLB_09_03_2020_proc_bij_13_04_2020__E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S3_M3_MC9_CLB_09_03_2020_proc_bij_13_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S4_M4_MC9_CLB_09_03_2020_proc_bij_13_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S5_M5_MC10_CLB_10_03_2020_proc_bij_13_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S6_M6_MC10_CLB_10_03_2020_proc_bij_13_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S7_M7_MC10_CLB_10_03_2020_proc_bij_13_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S8_M8_MC10_CLB_10_03_2020_proc_bij_13_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S9_M9_MC11_CLB_10_03_2020_proc_bij_14_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S10_M10_MC11_CLB_10_03_2020_proc_bij_14_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S11_M11_MC11_CLB_10_03_2020_proc_bij_14_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S12_M12_MC11_CLB_10_03_2020_proc_bij_14_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S13_M1_MC9_CLB_13_03_2020_proc_bij_14_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S14_M2_MC9_CLB_13_03_2020_proc_bij_14_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S15_M3_MC9_CLB_13_03_2020_proc_bij_14_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S16_M4_MC9_CLB_13_03_2020_proc_bij_14_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S17_M5_MC10_CLB_13_03_2020_proc_bij_14_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S18_M6_MC10_CLB_13_03_2020_bij_proc_14_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S19_M7_MC10_CLB_13_03_2020_proc_bij_14_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S20_M8_MC10_CLB_13_03_2020_proc_bij14_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S21_M9_MC11_CLB_13_03_2020_proc_bij_15_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S22_M10_MC11_CLB_13_03_2020_proc_bij_15_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S23_M11_MC11_CLB_13_03_2020_proc_bij_15_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S24_M12_MC11_CLB_13_03_2020_proc_bij_15_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S25_M1_MC9_CLB_16_03_2020_proc_bij_15_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S26_M2_MC9_CLB_16_03_2020_proc_bij_15_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S27_M3_MC9_CLB_16_03_2020_proc_bij_15_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S28_M4_MC9_CLB_16_03_2020_proc_bij_15_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S29_M5_MC10_CLB_16_03_2020_proc_bij_16_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S30_M6_MC10_CLB_16_03_2020_proc_bij_16_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S31_M7_MC10_CLB_16_03_2020_proc_bij_16_03_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S32_M8_MC10_CLB_16_03_2020_proc_bij_16_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S33_M9_MC11_CLB_16_03_2020_proc_bij_16_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S34_M10_MC11_CLB_16_03_2020_proc_bij_16_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S35_M11_MC11_CLB_16_03_2020_proc_bij_16_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S36_M12_MC11_CLB_16_03_2020_proc_bij_16_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S37_M1_MC9_CLB_19_03_2020_proc_bij_16_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S38_M2_MC9_CLB_19_03_2020_proc_bij_16_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S39_M3_MC9_CLB_19_03_2020_proc_bij_21_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S40_M4_MC9_CLB_19_03_2020_proc_bij_21_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S41_M5_MC10_CLB_19_03_2020_proc_bij_21_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S42_M6_MC10_CLB_19_03_2020_proc_bij_21_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S43_M7_MC10_CLB_19_03_2020_proc_bij_21_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S44_M8_MC10_CLB_19_03_2020_proc_bij_21_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S45_M9_MC11_CLB_19_03_2020_proc_bij_21_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S46_M10_MC11_CLB_19_03_2020_proc_bij_22_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S47_M11_MC11_CLB_19_03_2020_proc_bij_22_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S48_M12_MC11_CLB_19_03_2020_proc_bij_22_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S49_M1_MC9_CLB_23_03_2020_proc_bij_22_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S50_M2_MC9_CLB_23_03_2020_proc_bij_22_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S51_M3_MC9_CLB_23_03_2020_proc_bij_22_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S52_M4_MC9_CLB_23_03_2020_proc_bij_22_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S53_M5_MC10_CLB_23_03_2020_proc_bij_22_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S54_M6_MC10_CLB_23_03_2020_proc_bij_22_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S55_M7_MC10_CLB_23_03_2020_proc_bij_23_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S56_M8_MC10_CLB_23_03_2020_proc_bij_23_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S57_M9_MC11_CLB_23_03_2020_proc_bij_23_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S58_M10_MC11_CLB_23_03_2020_proc_bij_23_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S59_M11_MC11_CLB_23_03_2020_proc_bij_24_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S60_M12_MC11_CLB_23_03_2020_proc_bij_24_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S61_M1_MC9_CLB_26_03_2020_proc_bij_24_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S62_M2_MC9_CLB_26_03_2020_proc_bij_24_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S63_M3_MC9_CLB_26_03_2020_proc_bij_24_04_2020_E.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S64_M4_MC9_CLB_26_03_2020_proc_bij_24_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S65_M5_MC10_CLB_26_03_2020_proc_bij_24_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S66_M6_MC10_CLB_26_03_2020_proc_bij_24_04_2020_B.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S67_M7_MC10_CLB_26_03_2020_proc_bij_24_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S68_M8_MC10_CLB_26_03_2020_proc_bij_24_04_2020_F.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S69_M9_MC11_CLB_26_03_2020_proc_bij_24_04_2020_A.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S70_M10_MC11_CLB_26_03_2020_proc_bij_24_04_2020_D.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S71_M11_MC11_CLB_26_03_2020_proc_bij_24_04_2020_C.mat",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S72_M12_MC11_CLB_26_03_2020_proc_bij_24_04_2020_B.mat",
    ]
    return CP1A_clb, CP1B_clb, INH1A_clb, INH2B_clb, MoS1aD_clb


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Bogna - TASK = Open field
    """)
    return


@app.cell
def _():
    # ===== rat7M Open Field (FL2) - 7 files =====
    rat7M = [
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/rat7M_raw_data/mocap-s1-d1.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/rat7M_raw_data/mocap-s2-d1.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/rat7M_raw_data/mocap-s2-d2.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/rat7M_raw_data/mocap-s3-d1.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/rat7M_raw_data/mocap-s4-d1.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/rat7M_raw_data/mocap-s5-d1.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/rat7M_raw_data/mocap-s5-d2.mat",
    ]

    # ===== CP1A Open Field (FL2) - 16 files =====
    CP1A_fl2 = [
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S1_M14_MC2_FL2_12_09_2018_1300_proc_BIJ_5_11_2018_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S2_M15_MC2_FL2_12_09_2018_1350_proc_bij_5_11_2018_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S3_M1_MC3_FL2_12_09_2018_1450_proc_BIJ_5_11_2018_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S4_M19_MC2_FL2_12_09_2018_1540_proc_bij_5_11_2018_v2_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S5_M14_MC2_FL2_14_09_2018_1000_proc_bij_15_11_2018_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S6_M15_MC2_FL2_14_09_2018_1100_proc_bij_5_11_2018_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S7_M1_MC3_FL2_14_09_2018_1430_proc_bij_5_11_2018_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S8_M19_MC3_FL2_14_09_2018_1530_proc_bij_5_11_2018_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S9_M14_MC2_FL2_18_09_2018_1330_proc_bij_5_11_2018_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S10_M15_MC2_FL2_18_09_2018_1430_proc_bij_7_11_2018_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S11_M1_MC3_FL2_18_09_2018_1530_proc_bij_7_11_2018_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S12_M19_MC3_FL2_18_09_2018_1600_proc_bij_7_11_2018_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S13_M14_MC2_FL2_21_09_2018_1300_proc_bij_8_02_2019_A_new.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S14_M15_MC2_FL2_21_09_2018_1400_proc_bij_7_11_2018_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S15_M1_MC3_FL2_21_09_2018_1500_proc_bij_7_11_2018_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S16_M19_MC3_FL2_21_09_2018_1530_proc_bij_7_11_2018_D.mat",
    ]

    # ===== CP1B Open Field (FL2) - 24 files =====
    CP1B_fl2 = [
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S2_M2_MC4_FL2_31_01_2019_14_00_proc_bij_4_3_2019_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S3_M3_MC4_FL2_31_01_2019_16_00_proc_bij_4_3_2019_B_UNFINISHED.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S4_M4_MC5_FL2_1_02_2019_15_00_proc_bij_5_3_2019_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S5_M5_MC5_FL2_1_02_2019_16_00_proc_bij_5_3_2019_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S6_M6_MC5_FL2_1_02_2019_17_00_proc_bij_5_3_2019_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S7_M1_MC4_FL2_4_02_2019_10_00_proc_bij_6_3_2019_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S8_M2_MC4_FL2_4_02_2019_11_00_proc_bij_6_3_2019_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S9_M3_MC4_FL2_4_02_2019_11_30_proc_bij_6_3_2019_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S10_M4_MC5_FL2_4_02_2019_13_15_proc_bij_7_3_2019_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S11_M5_MC5_FL2_4_02_2019_14_15_proc_bij_7_3_2019_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S12_M6_MC5_FL2_4_02_2019_15_00_proc_bij_8_3_2019_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S13_M1_MC4_FL2_7_02_2019_10_00_proc_bij_8_3_2019_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S14_M2_MC4_FL2_7_02_2019_11_30_proc_bij_8_3_2019_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S15_M3_MC4_FL2_7_02_2019_12_30_proc_bij_8_3_2019_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S16_M4_MC5_FL2_7_02_2019_1400_proc_bij_8_3_2019_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S17_M5_MC5_FL2_7_02_2019_1440_proc_bij_8_3_2019_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S18_M6_MC5_FL2_7_02_2019_1530_proc_bij_11_3_2019_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S19_M1_MC4_FL2_12_02_2019_1000_proc_bij_11_3_2019_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S21_M3_MC4_FL2_12_02_2019_1200_proc_bij_12_3_2019_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S22_M4_MC5_FL2_12_02_2019_1500_proc_bij_12_3_2019_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S23_M5_MC5_FL2_12_02_2019_1600_proc_bij_12_3_2019_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S24_M6_MC5_FL2_13_02_2019_1000_proc_bij_12_3_2019_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S25_M1_MC4_FL2_13_02_2019_1200_proc_bij_12_3_2019_S1B_repl_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S26_M2_MC4_FL2_13_02_2019_1300_proc_bij_12_3_2019_S20B_repl_B.mat",
    ]

    # ===== INH1A Open Field (FL2) - 30 files =====
    INH1A_fl2 = [
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S1_M1_MC6_FL2_17_04_2019_proc_bij_6_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S2_M2_MC6_FL2_17_04_2019_proc-bij_6_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S3_M3_MC6_FL2_17_04_2019_proc_bij_7_08_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S4_M4_MC7_FL2_17_04_2019_proc_bij_7_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S5_M5_MC7_FL2_18_04_2019_proc_bij_6_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S6_M6_MC7_FL2_18_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S7_M7_MC8_FL2_18_04_2019_proc_bij_8_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S8_M8_MC8_FL2_18_04_2019_proc_bij_8_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S9_M9_MC8_FL2_18_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S10_M10_MC8_FL2_18_04_2019_proc_nij_8_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S11_M1_MC6_FL2_22_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S12_M2_MC6_FL2_22_04_2019_proc_bij_8_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S13_M3_MC6_FL2_22_04_2019_proc_bij_8_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S14_M4_MC7_FL2_22_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S15_M5_MC7_FL2_22_04_2019_proc_bij_8_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S16_M6_MC7_FL2_22_04_2019_proc_bij_8_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S17_M7_MC8_FL2_22_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S18_M8_MC8_FL2_22_04_2019_proc_bij_9_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S19_M9_MC8_FL2_22_04_2019_proc_bij_9_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S20_M10_MC8_FL2_22_04_2019_proc_bij_9_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S21_M1_MC6_FL2_25_04_2019_proc_bij_09_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S22_M2_MC6_FL2_25_04_2019_proc_bij_9_08_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S23_M3_MC6_FL2_25_04_2019_proc_bij_9_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S24_M4_MC7_FL2_25_04_2019_proc_bij_9_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S25_M5_MC7_FL2_25_04_2019_proc_13_08_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S26_M6_MC7_FL2_25_04_2019_proc-bij_9_09_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S27_M7_MC8_FL2_25_04_2019_proc_bij_9_08_19_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S28_M8_MC8_FL2_25_04_2019_proc_bij_9_09_19_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S29_M9_MC8_FL2_25_04_2019_proc_bij_9_08_19_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S30_M10_MC8_FL2_25_04_2019_proc_bij_9_08_19_B.mat",
    ]

    # ===== INH2B Open Field (FL2) - 72 files =====
    INH2B_fl2 = [
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S1_M1_MC9_FL2_09_03_2020_proc_31_03_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S2_M2_MC9_FL2_09_03_2020_prc_bij_31_03_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S3_M3_MC9_FL2_09_03_2020_proc_bij_31_03_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S4_M4_MC9_FL2_09_03_2020_proc_bij_31_03_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S5_M5_MC10_FL2_10_03_2020_proc_bij_31_03_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S6_M6_MC10_FL2_10_03_2020_proc_bij_31_03_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S7_M7_MC10_FL2_10_03_2020_proc_bij_31_03_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S8_M8_MC10_FL2_10_03_2020_proc_bij_31_03_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S9_M9_MC11_FL2_10_03_2020_proc_bij_31_03_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S10_M10_MC11_FL2_10_03_2020_proc_bij_31_03_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S11_M11_MC11_FL2_10_03_2020_proc_bij_31_03_2020__B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S12_M12_MC11_FL2_10_03_2020_proc_bij_31_03_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S13_M1_MC9_FL2_13_03_2020_proc_bij_1_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S14_M2_MC9_FL2_13_03_2020_proc_bij_1_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S15_M3_MC9_FL2_13_03_2020_proc_bij_1_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S16_M4_MC9_FL2_13_03_2020_proc_bij_1_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S17_M5_MC10_FL2_13_03_2020_proc_bij_6_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S18_M6_MC10_FL2_13_03_2020_proc_bij_6_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S19_M7_MC10_FL2_13_03_2020_proc_bij_6_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S20_M8_MC10_FL2_13_03_2020_proc_bij_6_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S21_M9_MC11_FL2_13_03_2020_proc_bij_6_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S22_M10_MC11_FL2_13_03_2020_proc_bij_6_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S23_M11_MC11_FL2_13_03_2020_proc_bij_6_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S24_M12_MC11_FL2_13_03_2020_proc_bij_6_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S25_M1_MC9_FL2_16_03_2020_proc_bij_6_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S26_M2_MC9_FL2_16_03_2020_proc_bij_6_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S27_M3_MC9_FL2_16_03_2020_proc_bij_11_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S28_M4_MC9_FL2_16_03_2020_proc_bij_6_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S29_M5_MC10_FL2_16_03_2020_proc_bij-6_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S30_M6_MC10_FL2_16_03_2020_proc_bij_6_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S31_M7_MC10_FL2_16_03_2020_proc_bij_7_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S32_M8_MC10_FL2_16_03_2020_proc_bij_7_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S33_M9_MC11_FL2_16_03_2020_proc_bij_7_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S34_M10_MC11_FL2_16_03_2020_proc_bij_7_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S35_M11_MC11_FL2_16_03_2020_proc_bij_7_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S36_M12_MC11_FL2_16_03_2020_proc_bij_7_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S37_M1_MC9_FL2_19_03_2020_proc_bij_7_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S38_M2_MC9_FL2_19_03_2020_proc_bij_7_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S39_M3_MC9_FL2_19_03_2020_proc_bij_7_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S40_M4_MC9_FL2_19_03_2020_proc_bij_7_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S41_M5_MC10_FL2_19_03_2020_proc_bij_7_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S42_M6_MC10_FL2_19_03_2020_proc_bij_7_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S43_M7_MC10_FL2_19_03_2020_proc_bij_7_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S44_M8_MC10_FL2_19_03_2020_proc_bij_7_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S46_M10_MC11_FL2_19_03_2020_proc_bij_7_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S47_M11_MC11_FL2_19_03_2020_proc_bij_8_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S48_M12_MC11_FL2_19_03_2020_pproc_bij_8_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S49_M1_MC9_FL2_23_03_2020_proc_bij_8_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S50_M2_MC9_FL2_23_03_2020_proc_bij_8_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S51_M3_MC9_FL2_23_03_2020_proc_bij_9_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S52_M4_MC9_FL2_23_03_2020_proc_bij_9_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S53_M5_MC10_FL2_23_03_2020_proc_bij_9_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S54_M6_MC10_FL2_23_03_2020_proc_bij_9_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S55_M7_MC10_FL2_23_03_2020_proc_bij_9_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S56_M8_MC10_FL2_23_03_2020_proc_bij_9_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S57_M9_MC11_FL2_23_03_2020_proc_bij_9_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S58_M10_MC11_FL2_23_03_2020_proc_bij_9_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S59_M11_MC11_FL2_23_03_2020_proc_bij_9_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S60_M12_MC11_FL2_23_03_2020_proc_bij_9_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S61_M1_MC9_FL2_26_03_2020_proc_bij_9_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S62_M2_MC9_FL2_26_03_2020_proc_bij_9_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S63_M3_MC9_FL2_26_03_2020_proc_bij_11_04_2020_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S64_M4_MC9_FL2_26_03_2020_proc_bij_11_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S65_M5_MC10_FL2_26_03_2020_proc_bij_11_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S66_M6_MC10_FL2_26_03_2020_proc_bij_11_04_2020_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S67_M7_MC10_FL2_26_03_2020_proc_bij_11_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S68_M8_MC10_FL2_26_03_2020_proc_bij_11_04_2020_F.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S69_M9_MC11_FL2_26_03_2020_proc_bij_11_04_2020_A.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S70_M10_MC11_FL2_26_03_2020_proc_bij_11_04_2020_D.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S71_M11_MC11_FL2_26_03_2020_proc_bij_11_04_2020_C.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S72_M12_MC11_FL2_26_03_2020_proc_bij_11_04_2020_B.mat",
    ]

    # ===== MoS1aD FL2 Cohort (n=16 elements) =====
    MoS1aD_fl2 = [
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S1_M4_MC2_T1_FL2_2023_04_07_proc_bij_2024_04_25_A2.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S2_M5_MC2_T2_FL2_2023_04_07_proc_bij_2024_04_25_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S5_M8_MC3_T2_FL2_2023_04_07_proc_bij_2024_04_25_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S7_M10_MC3_T4_FL2_2023_04_07_proc_bij_2024_04_25_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S8_M4_MC2_T1_FL2_2023_04_11_proc_bij_2024_04_25_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S10_M6_MC2_T3_FL2_2023_04_11_proc_bij_2024_04_25_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S12_M9_MC3_T3_FL2_2023_04_11_proc_bij_2024_04_25_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S13_M10_MC3_T4_FL2_2023_04_11_proc_bij_2024_04-25_A2.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S15_M5_MC2_T2_FL2_2023_04_14_proc_bij_2024_04_25_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S19_M10_MC3_T4_FL2_2023_04_14_proc_bij_2024_04_26_B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S22_M6_MC2_T3_FL2_2023_04_18_proc_bij_2024_04_26-B.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S23_M8_MC3_T2_FL2_2023_04_18_proc_bij_2024_04_26_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S26_M4_MC2_T1_FL2_2023_04_21_proc_bij_2024_04_26_E.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S29_M8_MC3_T2_FL2_2023_04_21_proc_bij_2024_05_07_A2.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S30_M9_MC3_T3_FL2_2023_04_21_proc_bij_2024_05_07_E_BAD.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S33_M5_MCL2_T2_FL2_2023_04_25_proc_bij_2024_05_08_A2.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S34_M5_MCL2_T3_FL2_2023_04_25_proc_bij_2024_05_08_A2.mat",
      "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S40_M9_MC2_T3_FL2_2023_05_02_proc_bij_2024_05_08_A2.mat"
    ]
    return CP1A_fl2, CP1B_fl2, INH1A_fl2, INH2B_fl2, MoS1aD_fl2, rat7M


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## MAB
    """)
    return


@app.cell
def _():
    CalMS21_task1 = [
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/CalMS21/task1_classic_classification/calms21_task1_train.json",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/CalMS21/task1_classic_classification/calms21_task1_test.json"
    ]
    return (CalMS21_task1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## DANNCE
    """)
    return


@app.cell
def _():
    rodent3D = [
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_12600-14400.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_14400-16200.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_16200-18000.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_18000-19800.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_19800-21600.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_21600-23400.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_23400-25200.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_25200-27000.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_27000-28800.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_28800-30600.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10/OptiPose3D_30600-32343.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_0-1800.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_1800-3600.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_3600-5400.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_5400-7200.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_7200-9000.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_9000-10800.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_10800-12600.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_12600-14372.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_0-1800.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_1800-3600.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_3600-5400.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_5400-7200.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_7200-9000.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_9000-10800.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_10800-12600.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_12600-14372.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10_1/OptiPose3D_0-1800.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/Rodent3D/2022_05_10_1/OptiPose3D_9000-10765.csv"
    ]
    return (rodent3D,)


@app.cell
def _():
    PAIRS = [
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210223_Recording_SR9_SR11m_social_wvid/markerDataset.csv"
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210223_Recording_SR9_SR10red_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210222_Recording_SR10_SR11m_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210219_Recording_SR9red_SR10_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210218_Recording_SR10_SR11m_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210218_Recording_SR9_SR11m_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210205_Recording_SR5_SR6m_wvid_social/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210205_Recording_SR4_SR6m_wvid_social_new/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210205_Recording_SR2_SR6m_wvid_social_new/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210205_Recording_SR1_SR6m_wvid_social_new/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210204_Recording_SR3_SR6m_wvid_social/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210204_Recording_SR2red_SR4_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR4_SR5red_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR3_SR5red_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR3_SR4red_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR2red_SR5_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR2red_SR3_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR1_SR5_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR1_SR4_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR1_SR3_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR1_SR2_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR5_SR6m_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR4_SR6m_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR3_SR5red_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR3_SR4red_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR2_SR5red_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210201_Recording_SR4red_SR5_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210201_Recording_SR2_SR4red_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210201_Recording_SR1_SR5_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210129_Recording_SR1_SR4_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210128_Recording_SR2+SR3redH/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210128_Recording_SR1+SR2_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210128_Recording_SR1_SR3_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210126_Recording_SR3_SR4m_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210125_Recording_SR1_SR3_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210122_Recording_SR1_SR4m_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210122_Recording_SR1_SR2_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210121_Recording_SR2_SR4m_social_wvid/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210121_Recording_SR1_SR2_social/markerDataset.csv",
        "/home/hippolyte/conda/cloned-DISK-repo/cloned-DISK-repo/behavior_data/PAIRS/PAIR-R24M-Dataset/20210119_Recording_SR1_SR2_social_vidtwo/markerDataset.csv"
    ]
    return (PAIRS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # DATASET_SUMMARY
    """)
    return


@app.cell
def _(Path, np, pd, re):
    base_path = Path('/home/hippolyte/projects/my_DISK/datasets/')

    # get all dataset directories
    dataset_names = [d.name for d in base_path.iterdir() if d.is_dir()]
    dataset_names = sorted(dataset_names)

    # Regex to parse filename
    filename_pattern = re.compile(r"^(.*)_dataset_(.*)\.npz$")

    master_summary_list = []

    for dataset_name in dataset_names:
        data_list = []
        dataset_path = base_path / dataset_name

        if not dataset_path.exists():
            continue

        # 1. Dynamically find and load all NPZ files
        for file_path in dataset_path.glob("*.npz"):
            match = filename_pattern.match(file_path.name)
            if not match: continue

            split_name = match.group(1) 
            variant = match.group(2)    

            try:
                data = np.load(file_path)
                X = data['X']

                # Extract Lengths
                if 'lengths' in data: 
                    lengths = data['lengths']
                    mean_length = f"{lengths.mean():.2f}"
                    min_length = lengths.min()
                    max_length = lengths.max()
                else:
                    mean_length = f"{X.shape[1]:.2f}" if X.ndim > 1 else "0.00"
                    min_length = X.shape[1] if X.ndim > 1 else 0
                    max_length = X.shape[1] if X.ndim > 1 else 0

                data_list.append({
                    'Split': split_name,
                    'Variant': variant,
                    'Num_Samples': X.shape[0],
                    'Seq_Length': X.shape[1] if X.ndim > 1 else 0,
                    'Num_Features': X.shape[2] if X.ndim > 2 else 0,
                    'Mean_Length': mean_length,
                })
            except Exception as e:
                print(f"Error reading {file_path.name}: {e}")

        # 2. Process Dataframe
        df = pd.DataFrame(data_list)

        if not df.empty:
            # Calculate Corruption Ratio
            clean_counts = df[df['Variant'] == 'w-0-nans'].set_index('Split')['Num_Samples']
            total_counts = df[df['Variant'] == 'w-all-nans'].set_index('Split')['Num_Samples']

            def get_ratio(row):
                split = row['Split']
                if split in clean_counts and split in total_counts:
                    n_clean = clean_counts[split]
                    n_total = total_counts[split]
                    if n_total > 0:
                        return 1.0 - (n_clean / n_total)
                return None

            df['Corruption_Ratio'] = df.apply(get_ratio, axis=1)
            df.sort_values(by=['Split', 'Variant'], inplace=True)

            # Columns to display/save
            cols_to_use = ['Split', 'Variant', 'Num_Samples', 'Mean_Length', 'Corruption_Ratio']

            # 3. PRINTING
            print(f"Dataset: {dataset_name}")
            print("=" * len(f"Dataset: {dataset_name}"))
            print(df[cols_to_use].to_string(index=False))
            print("\n")

            # 4. SAVE INDIVIDUAL TSV (With Header Row)
            output_path = dataset_path / f'{dataset_name}_SUMMARY.tsv'
            with open(output_path, 'w') as f:
                f.write(f"Dataset: {dataset_name}\n")  # <--- Header Row
                df[cols_to_use].to_csv(f, sep='\t', index=False)

            print(f"Created: {dataset_name}_SUMMARY.tsv")

            # 5. Collect stats for MASTER SUMMARY
            train_row = df[(df['Split'] == 'train') & (df['Variant'] == 'w-all-nans')]
            if not train_row.empty:
                r = train_row.iloc[0]
                master_summary_list.append({
                    'Dataset': dataset_name,
                    'Total_Train_Samples': r['Num_Samples'],
                    'Features': r['Num_Features'],
                    'Seq_Len': r['Seq_Length'],
                    'Corruption_Ratio': r['Corruption_Ratio']
                })

    # 6. Print Master Comparison Table
    if master_summary_list:
        print("ALL DATASETS SUMMARY (Dataset as a Row)")
        print("=" * 60)
        master_df = pd.DataFrame(master_summary_list)
        master_df['Corruption_Ratio'] = master_df['Corruption_Ratio'].apply(lambda x: f"{x:.1%}" if pd.notnull(x) else "N/A")
        print(master_df.to_string(index=False))
    return


@app.cell
def _(METRICS_COL_MAPPING, np, os, plt, re):
    def plot_disk_metrics(folders, metric='eval_rmse', print_every=5, save_path=None):
        """
        Plots training/evaluation curves from DISK training_losses.txt files.

        Parameters:
        -----------
        folders : list of str
            List of directory paths containing the training_losses.txt files.
        metric : str
            The metric to plot. Options: 'train_loss', 'train_rmse', 'eval_loss', 'eval_rmse', 'lr'.
        print_every : int
            The interval at which metrics were logged (usually 5 in DISK configs).
        save_path : str, optional
            If provided, saves the figure to this path.
        """

        if metric not in METRICS_COL_MAPPING:
            raise ValueError(f"[ERROR] Metric must be one of {list(METRICS_COL_MAPPING.keys())}")

        col_idx = METRICS_COL_MAPPING[metric]

        # Initialize the plot
        plt.figure(figsize=(12, 7))

        # Color map for nice distinct colors (optional, matplotlib defaults are usually fine)
        colors = plt.cm.tab10(np.linspace(0, 1, len(folders)))

        for i, folder_path in enumerate(folders):
            file_path = os.path.join(folder_path, 'training_losses.txt')

            if not os.path.exists(file_path):
                print(f"[WARNING] File not found: {file_path}")
                continue

            # Extract a clean label from the folder name (e.g., '1 missing', 'all missing')
            folder_name = os.path.basename(folder_path.rstrip('/'))
            match = re.search(r'60Hz_(.*?)_1500_epochs', folder_name)
            label = match.group(1).replace('_', ' ').title() if match else folder_name

            try:
                # Load the data
                data = np.loadtxt(file_path)

                # Extract the specific column
                y_values = data[:, col_idx]

                # Reconstruct the true epochs for the X-axis (e.g., row 10 is epoch 50)
                x_values = np.arange(len(y_values)) * print_every

                # Plot the line
                plt.plot(x_values, y_values, label=label, color=colors[i], linewidth=2)

            except Exception as e:
                print(f"[ERROR] Failed to process {file_path}: {e}")

        # Formatting the plot
        metric_title = metric.replace('_', ' ').upper()
        plt.title(f"Comparison of {metric_title} Across Missing Keypoint Conditions", fontsize=16, pad=15)
        plt.xlabel("Epochs", fontsize=14)
        plt.ylabel(metric_title, fontsize=14)

        # Add a grid for easier reading
        plt.grid(True, linestyle='--', alpha=0.7)

        # Add legend
        plt.legend(title="Condition", fontsize=12, title_fontsize=13)
        plt.tight_layout()

        # Save or Show
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"[INFO] Plot saved successfully to {save_path}")
        else:
            plt.show()

    # ==========================================
    # HOW TO USE IT:
    # ==========================================
    if __name__ == "__main__":

        # Your list of folders
        base_dir = "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/"
        # base_dir = "/home/hippolyte/projects/my_DISK/results/models/transformer/train/"
        # model_folders = [
        #     os.path.join(base_dir, "hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1_missing_1500_epochs"),
        #     os.path.join(base_dir, "hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_2_missing_1500_epochs"),
        #     os.path.join(base_dir, "hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_3_missing_1500_epochs"),
        #     os.path.join(base_dir, "hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_6_missing_1500_epochs"),
        #     os.path.join(base_dir, "hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_8_missing_1500_epochs"),
        #     os.path.join(base_dir, "hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_all_missing_1500_epochs")
        # ]

        # model_folders = [
        #     os.path.join(base_dir, "transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1_missing_1500_epochs"),
        #     os.path.join(base_dir, "transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_2_missing_1500_epochs"),
        #     os.path.join(base_dir, "transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_3_missing_1500_epochs"),
        #     os.path.join(base_dir, "transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_6_missing_1500_epochs"),
        #     os.path.join(base_dir, "transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_8_missing_1500_epochs"),
        #     os.path.join(base_dir, "transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_all_missing_1500_epochs")
        # ]

        # model_folders = [
        # "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_2_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_3_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_6_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_8_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_all_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1500_epochs",
        # ]

        # model_folders = [
        # "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_2_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_3_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_6_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_8_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_all_missing_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1500_epochs"
        # ]

        # model_folders = [
        # "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1500_epochs",
        # "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1500_epochs"
        # ]

        model_folders = [
        "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_W0>W1_stage_0_1500_epochs",
        "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_W0>W1_stage_1_1500_epochs",
        "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_W0>W1_stage_2_1500_epochs",
        "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_W0>W1_stage_3_1500_epochs",
        "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_W0>W1_stage_4_1500_epochs",
        "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_W0>W1_stage_6_1500_epochs",
        "/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_W0>W1_stage_5_1500_epochs",
        "/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_inter_INH_FL2_60_stride30_300Hz_to_60Hz_1500_epochs"
        ]

        # 1. Plot Eval RMSE (default) and save it to a PNG
        plot_disk_metrics(
            folders=model_folders, 
            metric='eval_rmse', 
            print_every=5, 
            save_path="eval_rmse_comparison.png"
        )

        # 2. Plot Train RMSE
        plot_disk_metrics(
            folders=model_folders,
            metric='train_rmse',
            print_every=5,
            save_path="train_rmse_comparison.png"
        )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Hierarchical DISK Parameter Analysis
    """)
    return


@app.cell
def _(
    Path,
    compare_hierarchical_disk_configs,
    count_hierarchical_disk_parameters,
):
    # Example usage of hierarchical_disk parameter counting

    # Path to config files
    config_dir = Path('/home/hippolyte/projects/my_DISK/DISK/conf/network/hierarchical_disk')

    # Analyze a single config
    if __name__ == "__main__":
        print("\n" + "="*80)
        print("SINGLE CONFIG ANALYSIS")
        print("="*80)

        # Example: Analyze hierarchical_disk_1.yaml
        single_config = config_dir / 'hierarchical_disk_1.yaml'
        if single_config.exists():
            result = count_hierarchical_disk_parameters(single_config)

        print("\n" + "="*80)
        print("COMPARING ALL CONFIGS")
        print("="*80)

        # Compare all configs (_1 through _6)
        config_files = [config_dir / f'hierarchical_disk_{i}.yaml' for i in range(1, 7)]
        existing_configs = [f for f in config_files if f.exists()]

        if existing_configs:
            comparison_df = compare_hierarchical_disk_configs(existing_configs)

            # You can save the comparison to a TSV file
            if comparison_df is not None:
                output_path = Path('/home/hippolyte/projects/my_DISK/results/big_picture/hierarchical_disk_param_comparison.tsv')
                comparison_df.to_csv(output_path, sep='\t', index=False)
                print(f"\n✓ Saved comparison to: {output_path}")
    return


@app.cell
def _(OmegaConf, hydra, logging, os):
    import importlib
    import DISK.utils.transforms
    import DISK.utils.missing_diag

    importlib.reload(DISK.utils.transforms)   # Reload the dependency first
    importlib.reload(DISK.utils.missing_diag) # Then reload the main tool
    from DISK.utils.missing_diag import create_missingness_diagnostics

    # 1. Define exact paths matching your hard drive structure
    project_root = '/home/hippolyte/projects/my_DISK'
    code_root = os.path.join(project_root, 'DISK')
    conf_dir = os.path.join(code_root, 'conf')

    try:
        # Clear GlobalHydra in case you re-run this notebook cell multiple times
        from hydra.core.global_hydra import GlobalHydra
        GlobalHydra.instance().clear()

        # 2. Use Hydra's Compose API
        with hydra.initialize_config_dir(version_base="1.1", config_dir=conf_dir):
            cfg = hydra.compose(config_name="conf_missing")

        dataset_name = cfg.dataset.name
        dataset_path = os.path.join(project_root, 'datasets', dataset_name)

        # 3. Construct the exact train directory defined in your yaml
        network_type = cfg.network.type
        epochs = cfg.training.epochs
        train_dir_name = f"{network_type}_{dataset_name}_{epochs}_epochs"

        # CRITICAL FIX: Use project_root instead of code_root here!
        output_dir = os.path.join(project_root, 'results', 'models', network_type, 'train', train_dir_name)

        # Make sure the directory exists
        os.makedirs(output_dir, exist_ok=True)

        logging.info("=====================================================")
        logging.info(f"  Running Marimo Missingness Diagnostics")
        logging.info(f"  Dataset Path: {dataset_path}")
        logging.info(f"  Target Train Dir: {output_dir}")
        logging.info("=====================================================")

        # 4. Convert config and run
        config_dict = OmegaConf.to_container(cfg, resolve=True)

        create_missingness_diagnostics(
            output_dir=output_dir,
            config=config_dict,
            dataset_path=dataset_path
        )
        logging.info("✅ Diagnostics completed successfully.")

    except Exception as e:
        logging.error(f"❌ Diagnostics failed: {e}")
        import traceback
        traceback.print_exc()
    return


@app.cell
def _(generate_ranked_comparison):
    # List your 1500 epoch runs and baseline runs here
    test_folders = [
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/test/test_hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_6_missing_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/test/test_hierarchical_disk_inter_INH_FL2_60_stride30_300Hz_to_60Hz_8_missing_1500_epochs',
    ]

    ranked_df = generate_ranked_comparison(test_folders, project_root='/home/hippolyte/projects/my_DISK')
    ranked_df
    return


if __name__ == "__main__":
    app.run()
