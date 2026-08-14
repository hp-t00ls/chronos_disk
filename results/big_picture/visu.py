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
    import glob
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

    # Added json to the returned modules
    return glob, h5py, json, logging, np, os, pd, pickle, scipy, tqdm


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
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S1_M14_MC2_CLB_12_09_2018_1300_proc_bij_8.11.2018_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S2_M15_MC2_CLB_12_09_2018_1350_proc_bij_9.11.2018_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S3_M1_MC3_CLB_12_09_2018_1450_proc_bij_12.11.2018_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S4_M19_MC2_CLB_12_09_2018_1540_proc_bij_13.11.2018_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S5_M14_MC2_CLB_14_09_2018_1000_proc_bij_26.11.2018_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S6_M15_MC2_CLB_14_09_2018_1100_proc_bij_13.11.2018_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S7_M1_MC3_CLB_14_09_2018_1430__proc_bij_15.11.2018_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S8_M19_MC2_CLB_14_09_2018_1530_proc_bij_15.11.2018_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S9_M14_MC2_CLB_18_09_2018_1330_proc_bij_16.11.2018_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S10_M15_MC2_CLB_18_09_2018_1430_proc_bij_16.11.2018_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S11_M1_MC3_CLB_18_09_2018_1530_proc_bij_19.11.2018_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S12_M19_MC3_CLB_18_09_2018_1600_proc_bij_19.11.2018_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S13_M14_MC2_CLB_21_09_2018_1300_proc_bij_19.11.2018_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S14_M15_MC2_CLB_21_09_2018_1400_proc_bij_19.11.2018_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S15_M1_MC3_CLB_21_09_2018_1500_proc_bij_20.11.2018_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_climbing_proc/CP1_S16_M19_MC3_CLB_21_09_2018_1530_bij_proc_23.11.2018_D.mat",
    ]

    # CP1B Climbing - 26 files
    CP1B_clb = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S1_M1_MC4_CLB_31_01_2019_12_00_proc_bij_2_04_2019_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S2_M2_MC4_CLB_31_01_2019_14_00_proc_bij_3_4_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S3_M3_MC4_CLB_31_01_2019_16_00_proc_bij_3_4_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S4_M4_MC5_CLB_1_02_2019_15_00_proc_bij_3_4_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S5_M5_MC5_CLB_1_02_2019_16_00_proc_bij_4_4_2019_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S6_M6_MC5_CLB_1_02_2019_17_00_proc_bij_4_4_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S7_M1_MC4_CLB_4_02_2019_10_00_proc_bij_4_4_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S8_M2_MC4_CLB_4_02_2019_11_00_proc_bij_5_4_2019_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S9_M3_MC4_CLB_4_02_2019_11_30_proc_bij_5_4_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S10_M4_MC5_CLB_4_02_2019_13_15_proc_BIJ_5.04_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S11_M5_MC5_CLB_4_02_2019_14_15_proc_bij_5_4_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S12_M6_MC5_CLB_4_02_2019_15_00_proc_bij_5_4_2019_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S13_M1_MC4_CLB_7_02_2019_10_00_proc_bij_5_5_2019_B_UNFINISHED.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S14_M2_MC4_CLB_7_02_2019_11_30_proc_bij_9_4_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S15_M3_MC4_CLB_7_02_2019_12_30_proc_bij_11_4_2019_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S16_M4_MC5_CLB_7_02_2019_1400_proc_bij_12_4_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S17_M5_MC5_CLB_7_02_2019_1440_proc_bij_14_04_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S18_M6_MC5_CLB_7_02_2019_1540_proc_bij_30_05_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S19_M1_MC4_CLB_12_02_2019_10_00_proc_bij_30_05_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S21_M3_MC4_CLB_12_02_2019_14_00_proc_bij_31_05_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S22_M4_MC5_CLB_12_02_2019_15_00_proc_bij_31_05_2019_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S23_M5_MC5_CLB_12_02_2019_16_00_proc_bij_31_05_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S24_M6_MC5_CLB_13_02_2019_10_00_proc_bij_31_05_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S25_M1_MC4_CLB_13_02_2019_13_00_proc_bij_31_05_2019_D_replication_noCOORD.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_climbing_proc/CP1B_S26_M2_MC4_CLB_13_02_2019_15_00_proc_bij_31_05_2019_B_NOBACK.mat",
    ]

    # INH1A Climbing - 30 files
    INH1A_clb = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S1_M1_MC6_CLB_17_04_2019_proc_bij_7_11_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S2_M2_MC6_CLB_17_04_2019_proc_bij_7_11_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S3_M3_MC6_CLB_17_04_2019_proc_bij_7_11_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S4_M4_MC7_CLB_17_04_2019_proc_bij_7_11_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S5_M5_MC7_CLB_18_04_2019_proc_bij_12_11_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S6_M6_MC7_CLB_18_04_2019_proc_bij_12_11_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S7_M7_MC8_CLB_18_04_2019_proc_bij_13_11_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S8_M8_MC8_CLB_18_04_2019_proc_bij_13_11-2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S9_M9_MC8_CLB_18_04_2019_proc_bij_14_1_2019_B_BAD.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S10_M10_MC8_CLB_18_04_2019_proc_bij_14_11_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S11_M1_MC6_CLB_22_04_2019_proc_bij_14_11_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S12_M2_MC6_CLB_22_04_2019_proc_bij_14_11_2019_A_NO_BACK.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S13_M3_MC6_CLB_22_04_2019_proc_bij_15_11_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S14_M4_MC7_CLB_22_04_2019_proc_bij_15_11_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S15_M5_MC7_CLB_22_04_2019_proc_bij_15_11_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S16_M6_MC7_CLB_22_04_2019_proc_bij_15_11_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S17_M7_MC8_CLB_22_04_2019_proc_bij_18_11_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S18_M8_MC8_CLB_22_04_2019_proc_bij_19_11_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S19_M9_MC8_CLB_22_04_2019_proc_bij_19_11_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S20_M10_MC8_CLB_2_04_2019_proc_bij_19_11_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S21_M1_MC6_CLB_25_04_2019_proc_bij_19_11_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S22_M2_MC6_CLB_25_04_2019_proc_bij_19_11_2019_B_No_BACK.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S23_M3_MC6_CLB_25_04_2019_proc_bij_20_11_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S24_M4_MC7_CLB_25_04_2019_proc_bij_20_11_2019_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S25_M5_MC7_CLB_25_04_2019_proc_bij_20_11_2019_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S26_M6_MC7_CLB_25_04_2019_proc_bij_20_11_2019_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S27_M7_MC8_CLB_25_04_2019_proc_bij_20_11_2019_C_NOT GOOD.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S28_M8_MC8_CLB_25_04_2019_PROC_BIJ_22_11_2019_B_NO_COORDINATES.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S29_M9_MC8_CLB_25_04_2019_proc_bij_28_11_2019_A_Very_BAD.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_climbing_proc/INH1A_S30_M10_MC8_CLB_25_04_2019_proc_bij_6_01_2020_B.mat",
    ]

    # INH2B Climbing - 72 files
    INH2B_clb = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S1_M1_MC9_CLB_09_03_2020_bij_proc_13_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S2_M2_MC9_CLB_09_03_2020_proc_bij_13_04_2020__E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S3_M3_MC9_CLB_09_03_2020_proc_bij_13_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S4_M4_MC9_CLB_09_03_2020_proc_bij_13_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S5_M5_MC10_CLB_10_03_2020_proc_bij_13_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S6_M6_MC10_CLB_10_03_2020_proc_bij_13_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S7_M7_MC10_CLB_10_03_2020_proc_bij_13_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S8_M8_MC10_CLB_10_03_2020_proc_bij_13_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S9_M9_MC11_CLB_10_03_2020_proc_bij_14_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S10_M10_MC11_CLB_10_03_2020_proc_bij_14_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S11_M11_MC11_CLB_10_03_2020_proc_bij_14_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S12_M12_MC11_CLB_10_03_2020_proc_bij_14_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S13_M1_MC9_CLB_13_03_2020_proc_bij_14_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S14_M2_MC9_CLB_13_03_2020_proc_bij_14_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S15_M3_MC9_CLB_13_03_2020_proc_bij_14_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S16_M4_MC9_CLB_13_03_2020_proc_bij_14_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S17_M5_MC10_CLB_13_03_2020_proc_bij_14_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S18_M6_MC10_CLB_13_03_2020_bij_proc_14_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S19_M7_MC10_CLB_13_03_2020_proc_bij_14_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S20_M8_MC10_CLB_13_03_2020_proc_bij14_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S21_M9_MC11_CLB_13_03_2020_proc_bij_15_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S22_M10_MC11_CLB_13_03_2020_proc_bij_15_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S23_M11_MC11_CLB_13_03_2020_proc_bij_15_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S24_M12_MC11_CLB_13_03_2020_proc_bij_15_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S25_M1_MC9_CLB_16_03_2020_proc_bij_15_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S26_M2_MC9_CLB_16_03_2020_proc_bij_15_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S27_M3_MC9_CLB_16_03_2020_proc_bij_15_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S28_M4_MC9_CLB_16_03_2020_proc_bij_15_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S29_M5_MC10_CLB_16_03_2020_proc_bij_16_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S30_M6_MC10_CLB_16_03_2020_proc_bij_16_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S31_M7_MC10_CLB_16_03_2020_proc_bij_16_03_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S32_M8_MC10_CLB_16_03_2020_proc_bij_16_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S33_M9_MC11_CLB_16_03_2020_proc_bij_16_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S34_M10_MC11_CLB_16_03_2020_proc_bij_16_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S35_M11_MC11_CLB_16_03_2020_proc_bij_16_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S36_M12_MC11_CLB_16_03_2020_proc_bij_16_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S37_M1_MC9_CLB_19_03_2020_proc_bij_16_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S38_M2_MC9_CLB_19_03_2020_proc_bij_16_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S39_M3_MC9_CLB_19_03_2020_proc_bij_21_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S40_M4_MC9_CLB_19_03_2020_proc_bij_21_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S41_M5_MC10_CLB_19_03_2020_proc_bij_21_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S42_M6_MC10_CLB_19_03_2020_proc_bij_21_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S43_M7_MC10_CLB_19_03_2020_proc_bij_21_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S44_M8_MC10_CLB_19_03_2020_proc_bij_21_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S45_M9_MC11_CLB_19_03_2020_proc_bij_21_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S46_M10_MC11_CLB_19_03_2020_proc_bij_22_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S47_M11_MC11_CLB_19_03_2020_proc_bij_22_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S48_M12_MC11_CLB_19_03_2020_proc_bij_22_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S49_M1_MC9_CLB_23_03_2020_proc_bij_22_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S50_M2_MC9_CLB_23_03_2020_proc_bij_22_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S51_M3_MC9_CLB_23_03_2020_proc_bij_22_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S52_M4_MC9_CLB_23_03_2020_proc_bij_22_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S53_M5_MC10_CLB_23_03_2020_proc_bij_22_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S54_M6_MC10_CLB_23_03_2020_proc_bij_22_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S55_M7_MC10_CLB_23_03_2020_proc_bij_23_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S56_M8_MC10_CLB_23_03_2020_proc_bij_23_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S57_M9_MC11_CLB_23_03_2020_proc_bij_23_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S58_M10_MC11_CLB_23_03_2020_proc_bij_23_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S59_M11_MC11_CLB_23_03_2020_proc_bij_24_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S60_M12_MC11_CLB_23_03_2020_proc_bij_24_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S61_M1_MC9_CLB_26_03_2020_proc_bij_24_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S62_M2_MC9_CLB_26_03_2020_proc_bij_24_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S63_M3_MC9_CLB_26_03_2020_proc_bij_24_04_2020_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S64_M4_MC9_CLB_26_03_2020_proc_bij_24_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S65_M5_MC10_CLB_26_03_2020_proc_bij_24_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S66_M6_MC10_CLB_26_03_2020_proc_bij_24_04_2020_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S67_M7_MC10_CLB_26_03_2020_proc_bij_24_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S68_M8_MC10_CLB_26_03_2020_proc_bij_24_04_2020_F.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S69_M9_MC11_CLB_26_03_2020_proc_bij_24_04_2020_A.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S70_M10_MC11_CLB_26_03_2020_proc_bij_24_04_2020_D.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S71_M11_MC11_CLB_26_03_2020_proc_bij_24_04_2020_C.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_climbing_proc/INH2B_S72_M12_MC11_CLB_26_03_2020_proc_bij_24_04_2020_B.mat",
    ]

    # MoS1aD Climbing - 26 files
    MoS1aD_clb = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S1_M4_MC2_T1_CLB_2023_04_07_processed_THT_2024_01_23_bij_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S2_M5_MC2_T2_CLB_2023_04_07_processed_THT_2024_04_09_bad_bij_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S5_M8_MC3_T2_CLB_2023_04_07_processed_THT_2024_01_31_bij_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S6_M9_MC3_T3_CLB_2023_04_07_processed_THT_2024_01_25_bij_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S7_M10_MC3_T4_CLB_2023_04_07_processed_THT_2024_01_27_bij_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S8_M4_MC2_T1_CLB_2023_04_11_processed_THT_2024_01_27_bij_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S9_M5_MC2_T2_CLB_2023_04_11_processed_THT_2024_01_27_bij_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S10_M6_MC2_T3_CLB_2023_04_11_processed_THT_2024_01_29_bij_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S12_M9_MC3_T3_CLB_2023_04_11_processed_THT_2024_01_29_bij_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S13_M10_MC3_T4_CLB_2023_04_11_processed_THT_2024_02_01_bij_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S15_M5_MC2_T2_CLB_2023_04_14_processed_THT_2024_02_01_bij_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S16_M6_MC2_T3_CLB_2023_04_14_processed_THT_2024_02_01_bij_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S19_M10_MC3_T4_CLB_2023_04_14_processed_THT_2024_02_02_bij_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S22_M6_MC2_T3_CLB_2023_04_18_processed_THT_2024_02_02_bij_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S23_M8_MC3_T2_CLB_2023_04_18_processed_THT_2024_02_03_bij_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S26_M4_MC2_T1_CLB_2023_04_21_processed_THT_2024_02_03_bij_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S29_M8_MC3_T2_CLB_2023_04_21_processed_THT_2024_02_03_bij_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S30_M9_MC3_T3_CLB_2023_04_21_processed_THT_2024_02_03_bij_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S32_M4_MC2_T1_CLB_2023_04_25_processed_THT_2024_02_04_bij_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S33_M5_MC2_T2_CLB_2023_04_25_processed_THT_2024_02_26_bij_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S34_M5_MC2_T3_CLB_2023_04_25_processed_THT_2024_02_28_bij_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S35_M8_MC3_T2_CLB_2023_04_25_processed_THT_2024_03_29_bij_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S39_M10_MC3_T4_CLB_2023_04_28_25S_processed_THT_2024_04_01_bij_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S40_M9_MC2_T3_CLB_2023_05_02_processed_THT_2024_04_01_bij_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_CLB/MOS1aD_S41_M10_MC3_T4_CLB_2023_05_02_processed_THT_2024_04_01_bij_A1.mat",
    ]
    return CP1A_clb, CP1B_clb, INH1A_clb, INH2B_clb, MoS1aD_clb


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Bogna - TASK = TRM
    """)
    return


@app.cell
def _():
    MoS1aD_TRM1 = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM1/MOS1aD_S2_M5_MC2_T2_TRM_2023_04_07_1MMIN_proc_bij_2024_02_20_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM1/MOS1aD_S26_M4_MC2_T1_TRM_2023_04_21_1MMIN_proc_bij_2024_02_20_E.mat",
    ]

    MoS1aD_TRM2_5 = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM2_5/MOS1aD_S2_M5_MC2_T2_TRM_2023_04_07_2_5MMIN_proc_bij_2024_02_20_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM2_5/MOS1aD_S26_M4_MC2_T1_TRM_2023_04_21_2_5MMIN_proc_bij_2024_02_20_E.mat",
    ]

    MoS1aD_TRM5 = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM5/MOS1aD_S2_M5_MC2_T2_TRM_2023_04_07_5MMIN_proc_bij_2024_02_20_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM5/MOS1aD_S10_M6_MC2_T3_TRM_2023_04_11_5MMIN_proc_bij_2024_02_20_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM5/MOS1aD_S26_M4_MC2_T1_TRM_2023_04_21_5MMIN_proc_bij_2024_02_20_E.mat",
    ]

    MoS1aD_TRM10 = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM10/MOS1aD_S2_M5_MC2_T2_TRM_2023_04_07_10MMIN_proc_bij_2024_02_20_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM10/MOS1aD_S10_M6_MC2_T3_TRM_2023_04_11_10MMIN_proc_bij_2024_02_22_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM10/MOS1aD_S26_M4_MC2_T1_TRM_2023_04_21_10MMIN_proc_bij_2024_02_20_E.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM10/MOS1aD_S30_M9_MC3_T3_TRM_2023_04_21_10MMIN_proc_bij_2024_02_22_E.mat",
    ]

    MoS1aD_TRM15 = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1a_S3_M4_MC2_T1_TRM_2023_03_27_15MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1a_S4_M5_MC2_T2_TRM_2023_03_27_15MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1a_S5_M6_MC2_T3_TRM_2023_03_27_15MMIN_proc_bij_2023_03_27.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1a_S6_M7_MC3_T1_TRM_2023_03_27_15MMIN_proc_bij_2023_03_27.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1a_S8_M9_MC3_T3_TRM_2023_03_27_15MMIN_proc_bij_2023_03_29.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1a_S10_M1_MC1_T1_TRM_2023_03_27_15MMIN_proc_bij_2024_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1a_S11_M2_MC1_T2_TRM_2023_03_27_15MMIN_proc_bij_2023_03_25.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1a_S12_M3_MC1_T3_TRM_2023_03_27_15MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S1_M4_MC2_T1_TRM_2023_04_07_15MMIN_proc_bij_2024_01_26_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S6_M9_MC3_T3_TRM_2023_04_07_15MMIN_proc_bij_2024_01_31_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S8_M4_MC2_T1_TRM_2023_04_11_15MMIN_proc_bij_2024_01_29_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S9_M5_MC2_T2_TRM_2023_04_11_15MMIN_proc_bij_2024_01_31_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S12_M9_MC3_T3_TRM_2023_04_11_15MMIN_proc_bij_2024_01_30_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S15_M5_MC2_T2_TRM_2023_04_14_15MMIN_proc_bij_2024_01_30_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S16_M6_MC2_T3_TRM_2023_04_14_15MMIN_proc_bij_2024_01_31_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S22_M6_MC2_T3_TRM_2023_04_18_15MMIN_proc_bij_2024_02_1_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S32_M4_MC2_T1_TRM_2023_04_25_15MMIN_proc_bij_2024_02_07_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S33_M5_MC2_T1_TRM_2023_04_25_15MMIN_proc_bij_2024_02_07_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S34_M6_MC2_T3_TRM_2023_04_25_15MMIN_proc_bij_2024_02_08_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S40_M9_MC2_T3_TRM_2023_05_02_15MMIN_proc_bij_2024_02_08_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM15/MOS1aD_S41_M10_MC3_T4_TRM_2023_05_02_15MMIN_proc_bij_2024_02_13_A1.mat",
    ]

    MoS1aD_TRM20 = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S3_M4_MC2_T1_TRM_2023_03_27_20MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S4_M5_MC2_T2_TRM_2023_03_27_20MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S5_M6_MC2_T3_TRM_2023_03_27_20MMIN_proc_bij_2023_03_27.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S6_M7_MC3_T1_TRM_2023_03_27_20MMIN_proc_bij_2023_03_29.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S8_M9_MC3_T3_TRM_2023_03_27_20MMIN_proc_bij_2023_03_29.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S9_M10_MC3_T4_TRM_2023_03_27_20MMIN_proc_bij_2023_03_29.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S10_M1_MC1_T1_TRM_2023_03_27_20MMIN_proc_bij_2023_03_25_BAD.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S11_M2_MC1_T2_TRM_2023_03_27_20MMIN_proc_bij_2023_03_25.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1a_S12_M3_MC1_T3_TRM_2023_03_27_20MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1aD_S1_M4_MC2_T1_TRM_2023_04_07_20MMIN_proc_bij_2024_01_18_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1aD_S6_M9_MC3_T3_TRM_2023_04_07_20MMIN_proc_bij_2024_02_13_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1aD_S8_M4_MC2_T1_TRM_2023_04_11_20MMIN_proc_bij_2024_02_16_B.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1aD_S9_M5_MC2_T2_TRM_2023_04_11_20MMIN_proc_bij_2024_02_13_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1aD_S16_M6_MC2_T3_TRM_2023_04_14_20MMIN_proc_bij_2024_02_13_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1aD_S32_M4_MCL2_T1_TRM_2023_04_25_20MMIN_proc_bij_2024_02_13_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1aD_S33_M5_MC2_T1_TRM_2023_04_25_20MMIN_proc_bij_2024_02_13_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM20/MOS1aD_S41_M10_MC3_T4_TRM_2023_05_02_20MMIN_proc_bij_2024_02_16_A1.mat",
    ]

    MoS1aD_TRM30 = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1a_S3_M4_MC2_T1_TRM_2023_03_27_30MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1a_S4_M5_MC2_T2_TRM_2023_03_27_30MMIN_proc_bij_2023_03_27.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1a_S8_M9_MC3_T3_TRM_2023_03_27_30MMIN_proc_bij_2023_03_29.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1a_S9_M10_MC3_T4_TRM_2023_03_27_30MMIN_proc_bij_2023_03_29_BAD.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1a_S10_M1_MC1_T1_TRM_2023_03_27_30MMIN_proc_bij_2023_03_25.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1a_S11_M2_MC1_T2_TRM_2023_03_27_30MMIN_proc_bij_2023_03_25.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1a_S12_M3_MC1_T3_TRM_2023_03_27_30MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1aD_S1_M4_MC2_T1_TRM_2023_04_07_30MMIN_proc_bij_2024_02_19_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1aD_S6_M9_MC3_T3_TRM_2023_04_07_30MMIN_proc_bij_2024_02_19_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1aD_S16_M6_MC2_T3_TRM_2023_04_14_30MMIN_proc_bij_2024_02_19_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1aD_S32_M4_MC2_T1_TRM_2023_04_25_30MMIN_proc_bij_2024_02_19_A1.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM30/MOS1aD_S40_M9_MC2_T3_TRM_2023_05_02_30MMIN_proc_bij_2024_02_19_A2.mat",
    ]

    MoS1aD_TRM40 = [
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM40/MOS1a_S3_M4_MC2_T1_TRM_2023_03_27_40MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM40/MOS1a_S8_M9_MC3_T3_TRM_2023_03_27_40MMIN_proc_bij_2023_03_29.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM40/MOS1a_S10_M1_MC1_T1_TRM_2023_03_27_40MMIN_proc_bij_2023_03_25.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM40/MOS1a_S11_M2_MC1_T2_TRM_2023_03_27_40MMIN_proc_bij_2023_03_25.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM40/MOS1a_S12_M3_MC1_T3_TRM_2023_03_27_40MMIN_proc_bij_2023_03_26.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM40/MOS1aD_S1_M4_MC2_T1_TRM_2023_04_07_40MMIN_proc_bij_2024_02_19_A2.mat",
        "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_TRM40/MOS1aD_S32_M4_MC2_T1_TRM_2023_04_25_40MMIN_proc_bij_2024_02_19_A1.mat",
    ]
    return (
        MoS1aD_TRM1,
        MoS1aD_TRM10,
        MoS1aD_TRM15,
        MoS1aD_TRM20,
        MoS1aD_TRM2_5,
        MoS1aD_TRM30,
        MoS1aD_TRM40,
        MoS1aD_TRM5,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Bogna - TASK = Open field
    """)
    return


@app.cell
def _():
    # ===== CP1A Open Field (FL2) - 16 files =====
    CP1A_fl2 = [
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S1_M14_MC2_FL2_12_09_2018_1300_proc_BIJ_5_11_2018_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S2_M15_MC2_FL2_12_09_2018_1350_proc_bij_5_11_2018_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S3_M1_MC3_FL2_12_09_2018_1450_proc_BIJ_5_11_2018_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S4_M19_MC2_FL2_12_09_2018_1540_proc_bij_5_11_2018_v2_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S5_M14_MC2_FL2_14_09_2018_1000_proc_bij_15_11_2018_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S6_M15_MC2_FL2_14_09_2018_1100_proc_bij_5_11_2018_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S7_M1_MC3_FL2_14_09_2018_1430_proc_bij_5_11_2018_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S8_M19_MC3_FL2_14_09_2018_1530_proc_bij_5_11_2018_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S9_M14_MC2_FL2_18_09_2018_1330_proc_bij_5_11_2018_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S10_M15_MC2_FL2_18_09_2018_1430_proc_bij_7_11_2018_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S11_M1_MC3_FL2_18_09_2018_1530_proc_bij_7_11_2018_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S12_M19_MC3_FL2_18_09_2018_1600_proc_bij_7_11_2018_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S13_M14_MC2_FL2_21_09_2018_1300_proc_bij_8_02_2019_A_new.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S14_M15_MC2_FL2_21_09_2018_1400_proc_bij_7_11_2018_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S15_M1_MC3_FL2_21_09_2018_1500_proc_bij_7_11_2018_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1A_open_field_proc/CP1_S16_M19_MC3_FL2_21_09_2018_1530_proc_bij_7_11_2018_D.mat",
    ]

    # ===== CP1B Open Field (FL2) - 24 files =====
    CP1B_fl2 = [
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S2_M2_MC4_FL2_31_01_2019_14_00_proc_bij_4_3_2019_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S3_M3_MC4_FL2_31_01_2019_16_00_proc_bij_4_3_2019_B_UNFINISHED.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S4_M4_MC5_FL2_1_02_2019_15_00_proc_bij_5_3_2019_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S5_M5_MC5_FL2_1_02_2019_16_00_proc_bij_5_3_2019_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S6_M6_MC5_FL2_1_02_2019_17_00_proc_bij_5_3_2019_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S7_M1_MC4_FL2_4_02_2019_10_00_proc_bij_6_3_2019_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S8_M2_MC4_FL2_4_02_2019_11_00_proc_bij_6_3_2019_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S9_M3_MC4_FL2_4_02_2019_11_30_proc_bij_6_3_2019_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S10_M4_MC5_FL2_4_02_2019_13_15_proc_bij_7_3_2019_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S11_M5_MC5_FL2_4_02_2019_14_15_proc_bij_7_3_2019_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S12_M6_MC5_FL2_4_02_2019_15_00_proc_bij_8_3_2019_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S13_M1_MC4_FL2_7_02_2019_10_00_proc_bij_8_3_2019_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S14_M2_MC4_FL2_7_02_2019_11_30_proc_bij_8_3_2019_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S15_M3_MC4_FL2_7_02_2019_12_30_proc_bij_8_3_2019_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S16_M4_MC5_FL2_7_02_2019_1400_proc_bij_8_3_2019_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S17_M5_MC5_FL2_7_02_2019_1440_proc_bij_8_3_2019_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S18_M6_MC5_FL2_7_02_2019_1530_proc_bij_11_3_2019_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S19_M1_MC4_FL2_12_02_2019_1000_proc_bij_11_3_2019_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S21_M3_MC4_FL2_12_02_2019_1200_proc_bij_12_3_2019_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S22_M4_MC5_FL2_12_02_2019_1500_proc_bij_12_3_2019_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S23_M5_MC5_FL2_12_02_2019_1600_proc_bij_12_3_2019_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S24_M6_MC5_FL2_13_02_2019_1000_proc_bij_12_3_2019_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S25_M1_MC4_FL2_13_02_2019_1200_proc_bij_12_3_2019_S1B_repl_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/CP1B_open_field_proc/CP1B_S26_M2_MC4_FL2_13_02_2019_1300_proc_bij_12_3_2019_S20B_repl_B.mat",
    ]

    # ===== INH1A Open Field (FL2) - 30 files =====
    INH1A_fl2 = [
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S1_M1_MC6_FL2_17_04_2019_proc_bij_6_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S2_M2_MC6_FL2_17_04_2019_proc-bij_6_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S3_M3_MC6_FL2_17_04_2019_proc_bij_7_08_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S4_M4_MC7_FL2_17_04_2019_proc_bij_7_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S5_M5_MC7_FL2_18_04_2019_proc_bij_6_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S6_M6_MC7_FL2_18_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S7_M7_MC8_FL2_18_04_2019_proc_bij_8_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S8_M8_MC8_FL2_18_04_2019_proc_bij_8_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S9_M9_MC8_FL2_18_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S10_M10_MC8_FL2_18_04_2019_proc_nij_8_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S11_M1_MC6_FL2_22_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S12_M2_MC6_FL2_22_04_2019_proc_bij_8_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S13_M3_MC6_FL2_22_04_2019_proc_bij_8_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S14_M4_MC7_FL2_22_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S15_M5_MC7_FL2_22_04_2019_proc_bij_8_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S16_M6_MC7_FL2_22_04_2019_proc_bij_8_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S17_M7_MC8_FL2_22_04_2019_proc_bij_8_08_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S18_M8_MC8_FL2_22_04_2019_proc_bij_9_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S19_M9_MC8_FL2_22_04_2019_proc_bij_9_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S20_M10_MC8_FL2_22_04_2019_proc_bij_9_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S21_M1_MC6_FL2_25_04_2019_proc_bij_09_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S22_M2_MC6_FL2_25_04_2019_proc_bij_9_08_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S23_M3_MC6_FL2_25_04_2019_proc_bij_9_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S24_M4_MC7_FL2_25_04_2019_proc_bij_9_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S25_M5_MC7_FL2_25_04_2019_proc_13_08_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S26_M6_MC7_FL2_25_04_2019_proc-bij_9_09_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S27_M7_MC8_FL2_25_04_2019_proc_bij_9_08_19_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S28_M8_MC8_FL2_25_04_2019_proc_bij_9_09_19_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S29_M9_MC8_FL2_25_04_2019_proc_bij_9_08_19_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH1A_open_field_proc/INH1A_S30_M10_MC8_FL2_25_04_2019_proc_bij_9_08_19_B.mat",
    ]

    # ===== INH2B Open Field (FL2) - 72 files =====
    INH2B_fl2 = [
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S1_M1_MC9_FL2_09_03_2020_proc_31_03_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S2_M2_MC9_FL2_09_03_2020_prc_bij_31_03_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S3_M3_MC9_FL2_09_03_2020_proc_bij_31_03_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S4_M4_MC9_FL2_09_03_2020_proc_bij_31_03_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S5_M5_MC10_FL2_10_03_2020_proc_bij_31_03_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S6_M6_MC10_FL2_10_03_2020_proc_bij_31_03_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S7_M7_MC10_FL2_10_03_2020_proc_bij_31_03_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S8_M8_MC10_FL2_10_03_2020_proc_bij_31_03_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S9_M9_MC11_FL2_10_03_2020_proc_bij_31_03_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S10_M10_MC11_FL2_10_03_2020_proc_bij_31_03_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S11_M11_MC11_FL2_10_03_2020_proc_bij_31_03_2020__B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S12_M12_MC11_FL2_10_03_2020_proc_bij_31_03_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S13_M1_MC9_FL2_13_03_2020_proc_bij_1_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S14_M2_MC9_FL2_13_03_2020_proc_bij_1_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S15_M3_MC9_FL2_13_03_2020_proc_bij_1_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S16_M4_MC9_FL2_13_03_2020_proc_bij_1_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S17_M5_MC10_FL2_13_03_2020_proc_bij_6_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S18_M6_MC10_FL2_13_03_2020_proc_bij_6_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S19_M7_MC10_FL2_13_03_2020_proc_bij_6_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S20_M8_MC10_FL2_13_03_2020_proc_bij_6_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S21_M9_MC11_FL2_13_03_2020_proc_bij_6_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S22_M10_MC11_FL2_13_03_2020_proc_bij_6_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S23_M11_MC11_FL2_13_03_2020_proc_bij_6_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S24_M12_MC11_FL2_13_03_2020_proc_bij_6_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S25_M1_MC9_FL2_16_03_2020_proc_bij_6_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S26_M2_MC9_FL2_16_03_2020_proc_bij_6_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S27_M3_MC9_FL2_16_03_2020_proc_bij_11_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S28_M4_MC9_FL2_16_03_2020_proc_bij_6_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S29_M5_MC10_FL2_16_03_2020_proc_bij-6_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S30_M6_MC10_FL2_16_03_2020_proc_bij_6_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S31_M7_MC10_FL2_16_03_2020_proc_bij_7_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S32_M8_MC10_FL2_16_03_2020_proc_bij_7_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S33_M9_MC11_FL2_16_03_2020_proc_bij_7_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S34_M10_MC11_FL2_16_03_2020_proc_bij_7_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S35_M11_MC11_FL2_16_03_2020_proc_bij_7_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S36_M12_MC11_FL2_16_03_2020_proc_bij_7_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S37_M1_MC9_FL2_19_03_2020_proc_bij_7_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S38_M2_MC9_FL2_19_03_2020_proc_bij_7_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S39_M3_MC9_FL2_19_03_2020_proc_bij_7_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S40_M4_MC9_FL2_19_03_2020_proc_bij_7_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S41_M5_MC10_FL2_19_03_2020_proc_bij_7_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S42_M6_MC10_FL2_19_03_2020_proc_bij_7_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S43_M7_MC10_FL2_19_03_2020_proc_bij_7_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S44_M8_MC10_FL2_19_03_2020_proc_bij_7_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S45_M9_MC11_FL2_19_03_2020_proc_bij_7_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S46_M10_MC11_FL2_19_03_2020_proc_bij_7_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S47_M11_MC11_FL2_19_03_2020_proc_bij_8_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S48_M12_MC11_FL2_19_03_2020_pproc_bij_8_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S49_M1_MC9_FL2_23_03_2020_proc_bij_8_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S50_M2_MC9_FL2_23_03_2020_proc_bij_8_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S51_M3_MC9_FL2_23_03_2020_proc_bij_9_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S52_M4_MC9_FL2_23_03_2020_proc_bij_9_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S53_M5_MC10_FL2_23_03_2020_proc_bij_9_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S54_M6_MC10_FL2_23_03_2020_proc_bij_9_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S55_M7_MC10_FL2_23_03_2020_proc_bij_9_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S56_M8_MC10_FL2_23_03_2020_proc_bij_9_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S57_M9_MC11_FL2_23_03_2020_proc_bij_9_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S58_M10_MC11_FL2_23_03_2020_proc_bij_9_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S59_M11_MC11_FL2_23_03_2020_proc_bij_9_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S60_M12_MC11_FL2_23_03_2020_proc_bij_9_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S61_M1_MC9_FL2_26_03_2020_proc_bij_9_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S62_M2_MC9_FL2_26_03_2020_proc_bij_9_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S63_M3_MC9_FL2_26_03_2020_proc_bij_11_04_2020_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S64_M4_MC9_FL2_26_03_2020_proc_bij_11_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S65_M5_MC10_FL2_26_03_2020_proc_bij_11_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S66_M6_MC10_FL2_26_03_2020_proc_bij_11_04_2020_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S67_M7_MC10_FL2_26_03_2020_proc_bij_11_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S68_M8_MC10_FL2_26_03_2020_proc_bij_11_04_2020_F.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S69_M9_MC11_FL2_26_03_2020_proc_bij_11_04_2020_A.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S70_M10_MC11_FL2_26_03_2020_proc_bij_11_04_2020_D.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S71_M11_MC11_FL2_26_03_2020_proc_bij_11_04_2020_C.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/INH2B_open_field_proc/INH2B_S72_M12_MC11_FL2_26_03_2020_proc_bij_11_04_2020_B.mat",
    ]

    # ===== MoS1aD FL2 Cohort (n=16 elements) =====
    MoS1aD_fl2 = [
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S1_M4_MC2_T1_FL2_2023_04_07_proc_bij_2024_04_25_A2.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S2_M5_MC2_T2_FL2_2023_04_07_proc_bij_2024_04_25_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S5_M8_MC3_T2_FL2_2023_04_07_proc_bij_2024_04_25_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S7_M10_MC3_T4_FL2_2023_04_07_proc_bij_2024_04_25_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S8_M4_MC2_T1_FL2_2023_04_11_proc_bij_2024_04_25_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S10_M6_MC2_T3_FL2_2023_04_11_proc_bij_2024_04_25_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S12_M9_MC3_T3_FL2_2023_04_11_proc_bij_2024_04_25_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S13_M10_MC3_T4_FL2_2023_04_11_proc_bij_2024_04-25_A2.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S15_M5_MC2_T2_FL2_2023_04_14_proc_bij_2024_04_25_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S19_M10_MC3_T4_FL2_2023_04_14_proc_bij_2024_04_26_B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S22_M6_MC2_T3_FL2_2023_04_18_proc_bij_2024_04_26-B.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S23_M8_MC3_T2_FL2_2023_04_18_proc_bij_2024_04_26_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S26_M4_MC2_T1_FL2_2023_04_21_proc_bij_2024_04_26_E.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S29_M8_MC3_T2_FL2_2023_04_21_proc_bij_2024_05_07_A2.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S30_M9_MC3_T3_FL2_2023_04_21_proc_bij_2024_05_07_E_BAD.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S33_M5_MCL2_T2_FL2_2023_04_25_proc_bij_2024_05_08_A2.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S34_M5_MCL2_T3_FL2_2023_04_25_proc_bij_2024_05_08_A2.mat",
      "/home/hippolyte/projects/behavior_data/bogna_mocap/dataFolder_MoS1aD_FL2/MOS1aD_S40_M9_MC2_T3_FL2_2023_05_02_proc_bij_2024_05_08_A2.mat"
    ]
    return CP1A_fl2, CP1B_fl2, INH1A_fl2, INH2B_fl2, MoS1aD_fl2


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## MAB
    """)
    return


@app.cell
def _():
    CalMS21_task1 = [
        "/home/hippolyte/projects/behavior_data/CalMS21/task1_classic_classification/calms21_task1_train.json",
        "/home/hippolyte/projects/behavior_data/CalMS21/task1_classic_classification/calms21_task1_test.json"
    ]
    CalMS21_task2 = [
        "/home/hippolyte/projects/behavior_data/CalMS21/task2_annotation_styles/calms21_task2_train.json",
        "/home/hippolyte/projects/behavior_data/CalMS21/task2_annotation_styles/calms21_task2_test.json"
    ]
    CalMS21_task3 = [
        "/home/hippolyte/projects/behavior_data/CalMS21/task3_new_behaviors/calms21_task3_train.json",
        "/home/hippolyte/projects/behavior_data/CalMS21/task3_new_behaviors/calms21_task3_test.json"
    ]
    return CalMS21_task1, CalMS21_task2, CalMS21_task3


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## DANNCE
    """)
    return


@app.cell
def _():

    # ===== rat7M - 7 files =====
    rat7M = [
        "/home/hippolyte/projects/behavior_data/rat7M_raw_data/mocap-s1-d1.mat",
        "/home/hippolyte/projects/behavior_data/rat7M_raw_data/mocap-s2-d1.mat",
        "/home/hippolyte/projects/behavior_data/rat7M_raw_data/mocap-s2-d2.mat",
        "/home/hippolyte/projects/behavior_data/rat7M_raw_data/mocap-s3-d1.mat",
        "/home/hippolyte/projects/behavior_data/rat7M_raw_data/mocap-s4-d1.mat",
        "/home/hippolyte/projects/behavior_data/rat7M_raw_data/mocap-s5-d1.mat",
        "/home/hippolyte/projects/behavior_data/rat7M_raw_data/mocap-s5-d2.mat",
    ]
    rodent3D = [
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_12600-14400.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_14400-16200.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_16200-18000.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_18000-19800.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_19800-21600.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_21600-23400.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_23400-25200.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_25200-27000.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_27000-28800.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_28800-30600.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10/OptiPose3D_30600-32343.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_0-1800.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_1800-3600.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_3600-5400.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_5400-7200.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_7200-9000.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_9000-10800.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_10800-12600.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_1/OptiPose3D_12600-14372.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_0-1800.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_1800-3600.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_3600-5400.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_5400-7200.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_7200-9000.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_9000-10800.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_10800-12600.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_11_2/OptiPose3D_12600-14372.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10_1/OptiPose3D_0-1800.csv",
        "/home/hippolyte/projects/behavior_data/Rodent3D/2022_05_10_1/OptiPose3D_9000-10765.csv"
    ]
    return rat7M, rodent3D


@app.cell
def _():
    PAIRS = [
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210223_Recording_SR9_SR11m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210223_Recording_SR9_SR10red_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210222_Recording_SR10_SR11m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210219_Recording_SR9red_SR10_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210218_Recording_SR10_SR11m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210218_Recording_SR9_SR11m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210205_Recording_SR5_SR6m_wvid_social/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210205_Recording_SR4_SR6m_wvid_social_new/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210205_Recording_SR2_SR6m_wvid_social_new/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210205_Recording_SR1_SR6m_wvid_social_new/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210204_Recording_SR3_SR6m_wvid_social/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210204_Recording_SR2red_SR4_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR4_SR5red_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR3_SR5red_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR3_SR4red_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR2red_SR5_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR2red_SR3_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR1_SR5_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR1_SR4_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR1_SR3_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210203_Recording_SR1_SR2_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR5_SR6m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR4_SR6m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR3_SR5red_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR3_SR4red_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210202_Recording_SR2_SR5red_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210201_Recording_SR4red_SR5_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210201_Recording_SR2_SR4red_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210201_Recording_SR1_SR5_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210129_Recording_SR1_SR4_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210128_Recording_SR2+SR3redH/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210128_Recording_SR1+SR2_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210128_Recording_SR1_SR3_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210126_Recording_SR3_SR4m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210125_Recording_SR1_SR3_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210122_Recording_SR1_SR4m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210122_Recording_SR1_SR2_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210121_Recording_SR2_SR4m_social_wvid/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210121_Recording_SR1_SR2_social/markerDataset.csv",
        "/home/hippolyte/projects/behavior_data/PAIRS/PAIR-R24M-Dataset/20210119_Recording_SR1_SR2_social_vidtwo/markerDataset.csv"
    ]
    return (PAIRS,)


@app.cell
def _(glob, os):
    # MARS stores one sequence per DIRECTORY across four official splits (train, validation,
    # test_1, test_2), each directory holding a pose json next to a multi-GB .seq video. Globbed
    # rather than listed one by one: there are 132 of them. Two pose file versions coexist --
    # v1_7 and v1_8, mixed across splits -- so match on '_pose_*' rather than a fixed suffix.
    MARS = sorted(glob.glob(
        "/home/hippolyte/projects/behavior_data/MARS/*/*/*_pose_*.json"))
    # guard against anything other than the four data splits appearing alongside them later
    MARS = [f for f in MARS
            if os.path.basename(os.path.dirname(os.path.dirname(f)))
            in ("train", "validation", "test_1", "test_2")]
    return (MARS,)


@app.cell
def _(glob, os, scipy):
    # SDANNCE: one recording session per .mat, holding an 'sdannce' struct whose m1/m2 fields
    # are the two rats' 3D trajectories. The DVN_* folders mix these with DANNCE *project*
    # files that look similar but are not trajectories (sparse Label3D hand-annotations, COM
    # files, camera parameters, network predictions), so select on the .mat variable directory
    # via whosmat -- it reads the header only, never the arrays.
    def _is_sdannce_session(path):
        try:
            return any(name == 'sdannce' for name, _, _ in scipy.io.whosmat(path))
        except Exception:
            return False

    s_DANNCE = [f for f in sorted(glob.glob(
        "/home/hippolyte/projects/behavior_data/s_DANNCE/DVN_*/*.mat"))
        if _is_sdannce_session(f)]
    return (s_DANNCE,)


@app.cell
def _(glob):
    # MABe22 mouse triplets: a handful of large npy files, each packing thousands of
    # independent 1-minute clips x 3 mice. The four keypoint-bearing files hold DISJOINT
    # sequence ids (verified: zero overlap between any pair), so listing them all is safe.
    MABE22_mouse = sorted(glob.glob(
        "/home/hippolyte/projects/behavior_data/MABe22_mouse/mouse_triplet_train.npy")
        + glob.glob("/home/hippolyte/projects/behavior_data/MABe22_mouse/mouse_user_train.npy")
        + glob.glob("/home/hippolyte/projects/behavior_data/MABe22_mouse/mouse_triplet_test.npy")
        + glob.glob(
            "/home/hippolyte/projects/behavior_data/MABe22_mouse/mouse_submission_keypoints.npy"))
    return (MABE22_mouse,)

@app.cell()
def _():
    crim13 = [
        "/home/hippolyte/projects/behavior_data/CRIM13_lightning_pose/crim13/labels_InD.csv",
        "/home/hippolyte/projects/behavior_data/CRIM13_lightning_pose/crim13/labels_OutD.csv"
    ]
    return crim13

@app.cell
def _(h5py, json, logging, np, pd, pickle, scipy):
    def open_and_extract_data(f, file_type, dlc_likelihood_threshold):
        """
        :args f: (str) path to data file

        Supported formats:
           - .mat from QUALISYS software
           - .csv format with 3 columns per keypoints with names {kp}_x, {kp}_y, {kp}_z

        If keypoints not found in file, then they will be named '0', '1', '2', ...

        :return data_dict: dictionary mapping animal ids (or '' for single animal) to data arrays
        :return kp_dict: dictionary mapping animal ids to keypoint string lists
        """
        data_dict = {}
        kp_dict = {}

        if file_type == 'mat_dannce':
            mat = scipy.io.loadmat(f)
            data = np.moveaxis(np.array(list(mat['mocap'][0][0])), 1, 0)
            keypoints = list(mat['mocap'][0][0].dtype.fields.keys())
            data_dict[''] = data
            kp_dict[''] = keypoints

        elif file_type == 'mat_qualisys':
            mat = scipy.io.loadmat(f)
            exp_name = [m for m in mat.keys() if m[:2] != '__'][0]
            data = np.moveaxis(mat[exp_name][0, 0]['Trajectories'][0, 0]['Labeled']['Data'][0, 0], 2, 0)
            keypoints = [label[0].replace('coordinate', 'coord') for label in mat[exp_name][0, 0]['Trajectories'][0, 0]['Labeled']['Labels'][0, 0][0]]
            new_order = np.argsort(keypoints)
            keypoints = [keypoints[n] for n in new_order]
            data = data[:, new_order, :]
            data_dict[''] = data
            kp_dict[''] = keypoints

        elif file_type == 'simple_csv':
            df = pd.read_csv(f)
            coordinate_suffixes = ('_x', '_y', '_z')
            keypoints = sorted({
                column.rsplit('_', 1)[0]
                for column in df.columns
                if column.endswith(coordinate_suffixes)
            })

            available_coordinates = [
                coordinate for coordinate in ('x', 'y', 'z')
                if all(f'{kp}_{coordinate}' in df.columns for kp in keypoints)
            ]

            columns = [
                f'{kp}_{coordinate}'
                for kp in keypoints
                for coordinate in available_coordinates
            ]

            data = df.loc[:, columns].to_numpy().reshape(df.shape[0], len(keypoints), len(available_coordinates))
            data_dict[''] = data
            kp_dict[''] = keypoints

        elif file_type == 'npy':
            data = np.array(np.load(f))
            logging.info(f'[WARNING] NPY INPUT FILES keypoints cannot be loaded from input files. Expected fixed order.')
            keypoints = [f'{i:02d}' for i in range(data.shape[1])]
            data_dict[''] = data
            kp_dict[''] = keypoints

        elif file_type == 'df3d_pkl':
            with open(f, 'rb') as openedf:
                pkl_content = pickle.load(openedf)
            data = pkl_content['points3d']
            logging.info(f'[WARNING] PKL INPUT FILES keypoints cannot be loaded from input files. Expected fixed order.')
            keypoints = [f'{i:02d}' for i in range(data.shape[1])]
            data_dict[''] = data
            kp_dict[''] = keypoints

        elif file_type == 'dlc_csv':
            df = pd.read_csv(f, header=[1, 2])
            keypoints = [bp for bp in df.columns.levels[0] if bp != 'bodyparts']
            keypoints.sort()
            
            coordinates = [
                coordinate for coordinate in ('x', 'y', 'z')
                if all((kp, coordinate) in df.columns for kp in keypoints)
            ]

            columns = []
            for k in keypoints:
                for c in coordinates:
                    if (k, 'likelihood') in df.columns:
                        df.loc[df.loc[:, (k, 'likelihood')] <= dlc_likelihood_threshold, (k, c)] = np.nan
                    columns.append((k, c))
            data = df.loc[:, columns].values.reshape((df.shape[0], len(keypoints), -1))
            data_dict[''] = data
            kp_dict[''] = keypoints

        elif file_type == 'dlc_h5':
            with h5py.File(f, 'r') as content:
                extracted_content = np.vstack([c[1] for c in content['df_with_missing']['table'][:]])
                mask_columns_likelihood = np.all((extracted_content <= 1) * (extracted_content >= 0), axis=0)
                likelihood_columns = extracted_content[:, mask_columns_likelihood] <= dlc_likelihood_threshold
                coordinates_columns = extracted_content[:, ~mask_columns_likelihood]
                n_dim = coordinates_columns.shape[1] / likelihood_columns.shape[1]
                assert int(n_dim) == n_dim
                n_dim = int(n_dim)
                for i_dim in range(n_dim):
                    coordinates_columns[:, i_dim::n_dim][likelihood_columns] = np.nan
                data = coordinates_columns.reshape((coordinates_columns.shape[0], -1, n_dim))
                keypoints = [f'{i:02d}' for i in range(data.shape[1])]
                data_dict[''] = data
                kp_dict[''] = keypoints

        elif file_type == 'sleap_h5':
            with h5py.File(f, 'r') as openedf:
                if 'tracks_3D_smooth' in openedf.keys():
                    data = openedf['tracks_3D_smooth'][:]
                    data = np.moveaxis(data, 1, 3)
                    keypoints = [str(i) for i in range(data.shape[1])]
                else:
                    data = openedf['tracks'][:].T
                    keypoints = [n.decode() for n in openedf["node_names"][:]]

            if data.shape[3] > 1:
                # multi-animal scenario
                for animal_id in range(data.shape[3]):
                    animal_keypoints = [f'animal{animal_id}_{k}' for k in keypoints]
                    new_order = np.argsort(animal_keypoints)
                    ordered_kps = [animal_keypoints[n] for n in new_order]
                    # extract specific animal and order
                    animal_data = data[:, :, :, animal_id][:, new_order]
                    data_dict[str(animal_id)] = animal_data
                    kp_dict[str(animal_id)] = ordered_kps
            else:
                data = data[..., 0]
                new_order = np.argsort(keypoints)
                keypoints = [keypoints[n] for n in new_order]
                data = data[:, new_order]
                data_dict[''] = data
                kp_dict[''] = keypoints

        elif file_type == 'rodent3d_csv':
            df = pd.read_csv(f, sep=';')
            keypoints = [c for c in df.columns if c and 'Unnamed' not in c and c.lower() != 'behaviour']
            
            n_frames = len(df)
            n_keypoints = len(keypoints)
            data = np.full((n_frames, n_keypoints, 3), np.nan)
            
            for i, kp in enumerate(keypoints):
                raw_col = df[kp].astype(str)
                valid_mask = raw_col.str.startswith('[')
                
                if valid_mask.any():
                    parsed_coords = raw_col[valid_mask].str.strip('[]').str.split(',', expand=True).astype(float).values
                    data[valid_mask, i, :parsed_coords.shape[1]] = parsed_coords
            data_dict[''] = data
            kp_dict[''] = keypoints

        elif file_type == 'pairs_csv':
            df = pd.read_csv(f)
            raw_columns = [c for c in df.columns if c.startswith('absolutePosition') and c.endswith(('_x', '_y', '_z'))]
            animals = list(np.unique([c.split('_')[1] for c in raw_columns]))
            has_z = any(c.endswith('_z') for c in raw_columns)
            n_dims = 3 if has_z else 2
            
            for animal in animals:
                animal_cols = [c for c in raw_columns if f'_{animal}_' in c]
                keypoints = list(np.unique([c.rsplit('_', 1)[0] for c in animal_cols]))
                
                columns = []
                for k in keypoints:
                    columns.extend([k + '_x', k + '_y'])
                    if has_z:
                        columns.append(k + '_z')
                
                data_dict[animal] = df.loc[:, columns].values.reshape((df.shape[0], len(keypoints), n_dims))
                kp_dict[animal] = [k.replace(f'absolutePosition_{animal}_', '') for k in keypoints]

        elif file_type == 'crim13_csv':
            ## The Caltech Resident-Intruder Mouse dataset (CRIM13)
            ## Top-view only, 2 mice, 7 keypoints per mouse
            df = pd.read_csv(f, header=[0, 1, 2], index_col=0)
            
            ## The left-most column contains paths like "labeled-data_InD/012609_A29_Block12_BCma1_t/img00010035.png"
            ## Extract the session name to partition the data
            df['seq_name'] = [str(idx).split('/')[-2] for idx in df.index]
            
            ## CRIM13 keeps its OWN keypoint names. This used to rewrite them onto CalMS21
            ## equivalents (top_of_neck->neck, left_rear_knee->left_hip, base_of_tail->
            ## tail_base, ...) "for uniform aggregation", which made a distinct skeleton report
            ## itself as CalMS21's and hid real heterogeneity in the metadata TSVs. Keypoint
            ## sets are never mapped onto one another: each dataset keeps what it ships, and
            ## differing sets are meant to stay differing.

            ## Level 0 contains the annotator label (e.g., 'mt' for the median)
            annotator = df.columns.levels[0][0]

            keypoints_black = [bp for bp in df.columns.levels[1] if bp.startswith('black_mouse')]
            keypoints_white = [bp for bp in df.columns.levels[1] if bp.startswith('white_mouse')]

            base_kps_black = [k.replace('black_mouse_', '') for k in keypoints_black]
            base_kps_white = [k.replace('white_mouse_', '') for k in keypoints_white]
            
            for seq_name, seq_df in df.groupby('seq_name'):
                ## Extract Resident/Intruder (Mouse 0 / Mouse 1)
                black_cols = [(annotator, k, c) for k in keypoints_black for c in ['x', 'y']]
                black_data = seq_df[black_cols].values.reshape((len(seq_df), len(keypoints_black), 2))
                data_dict[f"{seq_name}_black_mouse"] = black_data
                kp_dict[f"{seq_name}_black_mouse"] = base_kps_black
                
                white_cols = [(annotator, k, c) for k in keypoints_white for c in ['x', 'y']]
                white_data = seq_df[white_cols].values.reshape((len(seq_df), len(keypoints_white), 2))
                data_dict[f"{seq_name}_white_mouse"] = white_data
                kp_dict[f"{seq_name}_white_mouse"] = base_kps_white

        elif file_type == 'sdannce_mat':
            ## SDANNCE 3D rat social behaviour, 23 joints, 2 rats per session ('m1' / 'm2').
            ## ~230 of the sessions are solo recordings (issoc=0) where m2 is an empty array;
            ## those are skipped rather than reported as a zero-length animal.
            sdannce_keypoints = ['Snout', 'EarL', 'EarR', 'SpineF', 'SpineM', 'SpineL',
                                 'TailBase', 'ShoulderL', 'ElbowL', 'WristL', 'HandL',
                                 'ShoulderR', 'ElbowR', 'WristR', 'HandR', 'HipL', 'KneeL',
                                 'AnkleL', 'FootL', 'HipR', 'KneeR', 'AnkleR', 'FootR']
            session = scipy.io.loadmat(f)['sdannce'][0, 0]
            for animal_field in ('m1', 'm2'):
                raw_animal = np.array(session[animal_field], dtype=float)
                if raw_animal.size == 0:
                    continue
                # stored (T, 3, 23): coordinates before joints, so transpose the last two axes
                data_dict[animal_field] = raw_animal.transpose(0, 2, 1)
                kp_dict[animal_field] = sdannce_keypoints.copy()

        elif file_type == 'mabe_npy':
            ## MABe22 mouse triplets: one npy = thousands of 1-minute clips x 3 mice.
            ## Every clip is structurally identical (1800 frames, 12 keypoints, 2D, no NaN), so
            ## this samples the first MABE_MAX_CLIPS of each file rather than materialising all
            ## of them -- the full test file alone would be ~4 GB of arrays held at once, for
            ## thousands of rows that would all say exactly the same thing. Raise the cap if you
            ## want a per-clip census rather than a survey.
            MABE_MAX_CLIPS = 200
            mabe_keypoints = ['nose', 'left_ear', 'right_ear', 'neck', 'left_forepaw',
                              'right_forepaw', 'center_back', 'left_hindpaw', 'right_hindpaw',
                              'tail_base', 'tail_middle', 'tail_tip']
            sequences = np.load(f, allow_pickle=True).item()['sequences']
            for seq_name in list(sequences.keys())[:MABE_MAX_CLIPS]:
                raw_clip = np.asarray(sequences[seq_name]['keypoints'])
                # NOTE (T, mouse, keypoint, xy) -- the last two axes are ALREADY in the order
                # asserted below, unlike CalMS21/MARS/SDANNCE. Do not transpose.
                for mouse_idx in range(raw_clip.shape[1]):
                    mouse_clip = raw_clip[:, mouse_idx, :, :].astype(float)
                    if not np.all(np.isnan(mouse_clip)):
                        data_dict[f"{seq_name}_mouse{mouse_idx}"] = mouse_clip
                        kp_dict[f"{seq_name}_mouse{mouse_idx}"] = mabe_keypoints.copy()

        elif file_type == 'mars_json':
            ## MARS top view, 2 mice (resident + intruder), 7 keypoints each.
            ## One pose json per sequence; 'keypoints' is (T, mouse, xy, keypoint) -- the same
            ## layout as CalMS21, and verified to use the same keypoint ORDER as well (the
            ## heading/cross-product test puts index 1 on the animal's right in ~100% of frames
            ## for both cohorts), so the two are directly comparable.
            with open(f, 'r') as file:
                pose_data = json.load(file)

            ## MARS's own keypoint names -- not borrowed from CalMS21. The two coincide because
            ## they come from the same top-view rig, but they are kept independent: keypoint
            ## sets are never mapped onto one another, and differing skeletons stay differing.
            mars_keypoints = ['nose', 'left_ear', 'right_ear', 'neck', 'left_hip', 'right_hip',
                              'tail_base']
            raw_kpts = np.array(pose_data['keypoints'])
            for mouse_idx in range(raw_kpts.shape[1]):
                mouse_data = raw_kpts[:, mouse_idx, :, :].transpose(0, 2, 1)
                if not np.all(np.isnan(mouse_data)):
                    data_dict[f"mouse{mouse_idx}"] = mouse_data
                    kp_dict[f"mouse{mouse_idx}"] = mars_keypoints.copy()

        elif file_type == 'calms21_json':
            with open(f, 'r') as file:
                raw_data = json.load(file)

            annotator_id = list(raw_data.keys())[0]
            sequences = raw_data[annotator_id]
            keypoints = ['nose', 'left_ear', 'right_ear', 'neck', 'left_hip', 'right_hip', 'tail_base']
            
            for seq_name, seq_data in sequences.items():
                raw_kpts = np.array(seq_data['keypoints'])
                # raw_kpts is (T, mouse, xy, keypoint) -- transpose the last two axes after
                # slicing a mouse so it becomes (T, keypoint, xy), matching the (frames,
                # keypoints, dimensions) convention asserted below (was previously left as
                # (T, xy, keypoint), silently swapping the keypoints and dimensions axes).
                mouse0_data = raw_kpts[:, 0, :, :].transpose(0, 2, 1)
                if not np.all(np.isnan(mouse0_data)):
                    data_dict[f"{seq_name}_mouse0"] = mouse0_data
                    kp_dict[f"{seq_name}_mouse0"] = keypoints.copy()

                mouse1_data = raw_kpts[:, 1, :, :].transpose(0, 2, 1)
                if not np.all(np.isnan(mouse1_data)):
                    data_dict[f"{seq_name}_mouse1"] = mouse1_data
                    kp_dict[f"{seq_name}_mouse1"] = keypoints.copy()

        else:
            raise ValueError(f'File format not understood {f}')

        # Standardize return dictionary values
        for animal, data in data_dict.items():
            if data.ndim != 3:
                raise ValueError(f"Extracted shape error. Expected (frames, keypoints, dimensions), got {data.shape}")
        
        # Replace spaces in keypoints for all branches
        for animal in kp_dict:
            kp_dict[animal] = [k.replace(' ', '_') for k in kp_dict[animal]]

        return data_dict, kp_dict

    return (open_and_extract_data,)


@app.cell
def _(logging, np, open_and_extract_data, os, pd, tqdm):
    # Per-file_type uncertainty signal, if any, that the loader actually reads and acts on --
    # not just what the source format could in principle carry (e.g. sleap_h5 CAN ship
    # per-point confidence, but this loader's sleap_h5 branch doesn't extract it, so it's
    # correctly '' here). Keep in sync with open_and_extract_data's branches above.
    UNCERTAINTY_BY_FILE_TYPE = {
        'dlc_csv': 'DLC likelihood',
        'dlc_h5': 'DLC likelihood',
        'pairs_csv': 'goodFrame quality flag',
        'mars_json': 'confidence score',
    }

    def summarize_extracted_data(filepath, cohort_name, file_type, animal_id, data, keypoints, sampling_rate,
                                  animal=None):
        data = np.asarray(data)
        n_frames, n_keypoints, n_dimensions = data.shape
        missing_values = np.isnan(data).sum()
        total_values = data.size
        missing_pct = (100 * missing_values / total_values) if total_values else 0.0

        base_filename = os.path.basename(filepath)
        if base_filename == "markerDataset.csv":
            parent_folder = os.path.basename(os.path.dirname(filepath))
            base_filename = f"{parent_folder}_{base_filename}"
            
        display_file = f"{base_filename}_{animal_id}" if animal_id else base_filename
        uncertainty_type = UNCERTAINTY_BY_FILE_TYPE.get(file_type, '')

        return {
            "File": display_file,
            "Source_Path": os.path.abspath(filepath),
            "Cohort": cohort_name,
            "File_Type": file_type,
            "Animal": animal,
            "Animal_ID": animal_id if animal_id else None,
            "N_Keypoints": n_keypoints,
            "N_Dimensions": n_dimensions,
            "Keypoint_Config": ", ".join(keypoints),
            "File_Length": n_frames,
            "Sampling_Rate_Hz": sampling_rate,
            "Missing_Data_Pct": round(missing_pct, 2),
            "Has_NaN": bool(missing_values),
            "Has_Uncertainty": bool(uncertainty_type),
            "Uncertainty_Type": uncertainty_type,
        }

    def export_cohort_metadata_to_tsv(cohorts_dict, output_dir, dlc_likelihood_threshold=0.9):
        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        print(f"Writing TSVs to: {output_dir}")

        all_cohorts_summary = []

        for cohort_name, config in cohorts_dict.items():
            file_list = config[0]
            file_type = config[1]
            sampling_rate = config[2] if len(config) > 2 else None
            animal = config[3] if len(config) > 3 else None

            cohort_rows = []
            n_missing, n_errors = 0, 0

            for filepath in tqdm(file_list, desc=f"Processing {cohort_name}"):
                if not os.path.exists(filepath):
                    n_missing += 1
                    continue

                try:
                    data_dict, kp_dict = open_and_extract_data(filepath, file_type, dlc_likelihood_threshold)

                    for animal_id, data in data_dict.items():
                        keypoints = kp_dict[animal_id]
                        row = summarize_extracted_data(filepath, cohort_name, file_type, animal_id, data, keypoints,
                                                        sampling_rate, animal=animal)
                        cohort_rows.append(row)

                except Exception as e:
                    n_errors += 1
                    logging.error(f"Failed to process {filepath} in {cohort_name}: {str(e)}")

            print(f"[{cohort_name}] found={len(cohort_rows)} missing={n_missing} errors={n_errors} (of {len(file_list)})")

            if cohort_rows:
                df = pd.DataFrame(cohort_rows)
                out_path = os.path.join(output_dir, f"{cohort_name}_metadata.tsv")
                df.to_csv(out_path, sep='\t', index=False)
                print(f"  -> saved {out_path}")
                all_cohorts_summary.append(df)
            else:
                print(f"  -> SKIPPED, no valid files for {cohort_name}")

        if all_cohorts_summary:
            return pd.concat(all_cohorts_summary, ignore_index=True)
        return pd.DataFrame()

    return summarize_extracted_data, export_cohort_metadata_to_tsv

@app.cell
def _(np, os, pd):
    def aggregate_cohort_configs(combined_metadata_df, output_path=None):
        """
        Aggregates cohort metadata into two tables:
        1. An aggregation table showing the % distribution of configs across cohorts.
        2. A mapping table detailing the exact keypoints for each Config ID.
        """
        if combined_metadata_df.empty:
            print("DataFrame is empty, cannot aggregate.")
            return pd.DataFrame(), pd.DataFrame()
            
        total_all_files = len(combined_metadata_df)
        
        # 1. Identify unique configs and create the mapping table
        unique_configs = sorted(combined_metadata_df['Keypoint_Config'].unique())
        config_col_map = {}
        mapping_rows = []
        
        for i, config in enumerate(unique_configs):
            n_kps = len([k for k in config.split(',') if k.strip()])
            col_name = f"Config {i:02d} ({n_kps} KPs)"
            config_col_map[config] = col_name
            
            mapping_rows.append({
                'Config Name': col_name,
                'N_Keypoints': n_kps,
                'Keypoints Partition': config
            })
            
        mapping_df = pd.DataFrame(mapping_rows)
        
        # 2. Count files per configuration per cohort
        config_counts = combined_metadata_df.groupby(['Cohort', 'Keypoint_Config']).size().unstack(fill_value=0)
        
        # 3. Calculate total files per cohort
        cohort_totals = combined_metadata_df.groupby('Cohort').size()
        
        # Calculate average file length per cohort
        cohort_avg_length = combined_metadata_df.groupby('Cohort')['File_Length'].mean()
        
        # 4. Convert raw counts to percentages
        config_pcts = config_counts.div(cohort_totals, axis=0) * 100
        
        # 5. Rename columns with clean headers
        config_pcts = config_pcts.rename(columns=config_col_map)
        
        # 6. Add summary columns
        config_pcts['# of files'] = cohort_totals
        config_pcts['% of files'] = (cohort_totals / total_all_files) * 100
        config_pcts['Avg File Length'] = cohort_avg_length
        
        # 7. Reset index
        agg_df = config_pcts.reset_index()
        
        # 8. Reorder and round numerical columns
        config_cols = [c for c in agg_df.columns if c.startswith('Config')]
        final_cols = ['Cohort'] + config_cols + ['# of files', '% of files', 'Avg File Length']
        agg_df = agg_df[final_cols]
        
        cols_to_round = config_cols + ['% of files', 'Avg File Length']
        agg_df[cols_to_round] = agg_df[cols_to_round].round(2)
        
        # 9. Save to files
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            
            # Save main aggregated table
            agg_df.to_csv(output_path, sep='\t', index=False)
            print(f"Aggregated cohort table saved to: {output_path}")
            
            # Deduce mapping path and save mapping table
            base, ext = os.path.splitext(output_path)
            mapping_path = f"{base}_mapping{ext}"
            mapping_df.to_csv(mapping_path, sep='\t', index=False)
            print(f"Configuration mapping table saved to: {mapping_path}")
            
        return agg_df, mapping_df

    return (aggregate_cohort_configs,)

@app.cell
def _(np, os, pd):
    def build_cohort_overview_table(combined_metadata_df, output_path=None):
        """
        One row per cohort, summarizing across every file/animal row belonging to it:
          - Animal: the manually-supplied species/animal label (cohorts_configuration's 4th
            tuple element, same mechanism as Sampling_Rate_Hz's 3rd element) -- None until
            filled in there.
          - Total_Frames: sum of File_Length across the whole cohort.
          - Sampling_Rate_Hz / N_Dimensions: taken from the cohort's own metadata (constant
            within a cohort in practice; the first non-null value is used defensively in case
            a row is missing it).
          - Max_Animals_Per_Sample: the largest number of distinct animal rows that share one
            Source_Path -- i.e. how many animals the busiest single source file in this cohort
            actually contains (2 for PAIRS/SDANNCE/MARS/CalMS21, up to 3 for MABe22, 1 for
            single-animal formats like Bogna/rat7M/Rodent3D).
          - N_Distinct_Keypoint_Configs / Keypoint_Configs: how many distinct keypoint sets
            appear in the cohort, and what they are -- more than one means the cohort itself is
            heterogeneous (e.g. Bogna's per-recording marker dropout produces several configs).
          - Avg_Missing_Data_Pct: mean Missing_Data_Pct across the cohort's files.
          - N_Files: number of file/animal rows contributing to this cohort.
        """
        if combined_metadata_df.empty:
            print("DataFrame is empty, cannot build cohort overview.")
            return pd.DataFrame()

        def _first_non_null(s):
            s = s.dropna()
            return s.iloc[0] if len(s) else None

        rows = []
        for cohort_name, group in combined_metadata_df.groupby('Cohort'):
            distinct_configs = sorted(group['Keypoint_Config'].unique())
            rows.append({
                'Cohort': cohort_name,
                'Animal': _first_non_null(group['Animal']) if 'Animal' in group else None,
                'Total_Frames': int(group['File_Length'].sum()),
                'Sampling_Rate_Hz': _first_non_null(group['Sampling_Rate_Hz']),
                'N_Dimensions': _first_non_null(group['N_Dimensions']),
                # Rows sharing one Source_Path are the animals extracted from that one source
                # file (see expand_*_input_files in create_dataset.py) -- the busiest file's
                # animal count is this cohort's max.
                'Max_Animals_Per_Sample': int(group.groupby('Source_Path').size().max()),
                'N_Distinct_Keypoint_Configs': len(distinct_configs),
                'Keypoint_Configs': '; '.join(distinct_configs),
                'Avg_Missing_Data_Pct': round(group['Missing_Data_Pct'].mean(), 2),
                'N_Files': len(group),
            })

        overview_df = pd.DataFrame(rows).sort_values('Cohort').reset_index(drop=True)

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            overview_df.to_csv(output_path, sep='\t', index=False)
            print(f"Cohort overview table saved to: {output_path}")

        return overview_df

    return (build_cohort_overview_table,)

@app.cell
def _(
    CP1A_clb, CP1B_clb, INH1A_clb, INH2B_clb, MoS1aD_clb,
    CP1A_fl2, CP1B_fl2, INH1A_fl2, INH2B_fl2, MoS1aD_fl2,
    MoS1aD_TRM1, MoS1aD_TRM10, MoS1aD_TRM15, MoS1aD_TRM20,
    MoS1aD_TRM2_5, MoS1aD_TRM30, MoS1aD_TRM40, MoS1aD_TRM5,
    PAIRS, MARS, s_DANNCE, MABE22_mouse,
    rat7M, rodent3D, crim13, CalMS21_task1, CalMS21_task2, CalMS21_task3,
    export_cohort_metadata_to_tsv, aggregate_cohort_configs, build_cohort_overview_table,
    ):
    # Map all the cohorts to the correct 'file_type' string parameter. Tuple is
    # (file_list, file_type, sampling_rate, animal) -- sampling_rate and animal are both
    # manually-sourced (see the per-cohort comments for sampling_rate's evidence); fill in
    # animal the same way, e.g. 'mouse' / 'rat'. None until filled in.
    cohorts_configuration = {
        ############# BOGNA DATASETS #############
        # Climbing
        'CP1A_clb': (CP1A_clb, 'mat_qualisys', None, None),
        'CP1B_clb': (CP1B_clb, 'mat_qualisys', None, None),
        'INH1A_clb': (INH1A_clb, 'mat_qualisys', None, None),
        'INH2B_clb': (INH2B_clb, 'mat_qualisys', None, None),
        'MoS1aD_clb': (MoS1aD_clb, 'mat_qualisys', None, None),
        # Open Field
        'CP1A_fl2': (CP1A_fl2, 'mat_qualisys', None, None),
        'CP1B_fl2': (CP1B_fl2, 'mat_qualisys', None, None),
        'INH1A_fl2': (INH1A_fl2, 'mat_qualisys', None, None),
        'INH2B_fl2': (INH2B_fl2, 'mat_qualisys', None, None),
        'MoS1aD_fl2': (MoS1aD_fl2, 'mat_qualisys', None, None),
        # TRM
        'MoS1aD_TRM1': (MoS1aD_TRM1, 'mat_qualisys', None, None),
        'MoS1aD_TRM2_5': (MoS1aD_TRM2_5, 'mat_qualisys', None, None),
        'MoS1aD_TRM5': (MoS1aD_TRM5, 'mat_qualisys', None, None),
        'MoS1aD_TRM10': (MoS1aD_TRM10, 'mat_qualisys', None, None),
        'MoS1aD_TRM15': (MoS1aD_TRM15, 'mat_qualisys', None, None),
        'MoS1aD_TRM20': (MoS1aD_TRM20, 'mat_qualisys', None, None),
        'MoS1aD_TRM30': (MoS1aD_TRM30, 'mat_qualisys', None, None),
        'MoS1aD_TRM40': (MoS1aD_TRM40, 'mat_qualisys', None, None),
        ##############
        # Rat7M
        'rat7M': (rat7M, 'mat_dannce', None, None),
        # Rodent3D
        'rodent3D': (rodent3D, 'rodent3d_csv', None, None),
        # PAIRS -- 30 Hz per the PAIR-R24M README ("stored per timepoint at 30 Hz"), and
        # 108000 frames == exactly 1 h per recording. The third tuple element is the sampling
        # rate; without it the Sampling_Rate_Hz column comes out empty.
        'PAIRS': (PAIRS, 'pairs_csv', 30, None),
        # MARS -- 30 Hz read straight from the .seq video header (frame_rate = 30.0), whose
        # allocated_frames also matches the pose json length exactly.
        'MARS': (MARS, 'mars_json', 30, None),
        # SDANNCE -- 50 Hz, verified from frametimes.npy, whose second row holds real
        # timestamps: median dt = 0.020015 s (49.96 Hz), giving 90000 frames = 1801 s = 30 min.
        # This is the one cohort here that is NOT 30 Hz; do not copy a neighbour's value.
        's_DANNCE': (s_DANNCE, 'sdannce_mat', 50, None),
        # MABe22 mouse triplets -- 30 Hz, per the dataset documentation ("1 minute each at
        # 30 Hz") and consistent with every clip being exactly 1800 frames.
        'MABE22_mouse': (MABE22_mouse, 'mabe_npy', 30, None),
        # CRIM13 -- verified: the distributed mp4s report 30.000 fps, and 9000 frames is exactly
        # 300 s, matching the dataset's 5 min clips.
        'CRIM13': (crim13, 'crim13_csv', 30, None),
        # CalMS21 -- 30 Hz, the documented rate for the CalMS21 release; the tracking comes from
        # the same top-view MARS recordings verified above. Matches original_freq: 30 in the
        # existing CalMS21 dataset configs.
        'CalMS21_task1': (CalMS21_task1, 'calms21_json', 30, None),
        'CalMS21_task2': (CalMS21_task2, 'calms21_json', 30, None),
        'CalMS21_task3': (CalMS21_task3, 'calms21_json', 30, None),
    }

    # 1. Generate the raw TSV files
    combined_metadata_df = export_cohort_metadata_to_tsv(
        cohorts_dict=cohorts_configuration,
        output_dir='./results/big_picture/cohort_metadata_tsvs'
    )

    # 2. Generate the aggregated Big Picture TSV AND the Mapping TSV
    aggregated_df, mapping_df = aggregate_cohort_configs(
        combined_metadata_df=combined_metadata_df,
        output_path='./results/big_picture/bogna_aggregated_cohorts_summary.tsv'
    )

    # 3. Generate the per-cohort overview table (one row per cohort: total frames, sampling
    # rate, animal, max animals per sample, keypoint configs, missing data, dimensionality)
    overview_df = build_cohort_overview_table(
        combined_metadata_df=combined_metadata_df,
        output_path='./results/big_picture/cohort_overview.tsv'
    )

    # Return all four to Marimo so they can be viewed in the app
    return combined_metadata_df, aggregated_df, mapping_df, overview_df


@app.cell
def _(combined_metadata_df, np):
    import matplotlib.pyplot as plt
    import seaborn as sns

    # Matches the sns.set_theme(style="whitegrid") convention already used in
    # DISK/test_fillmissing.py's plotting section, for a consistent look across the project's
    # matplotlib/seaborn figures. Seaborn has no native stacked-bar primitive, so the bars below
    # are still plain ax.barh calls -- only the theme (grid, spines, background) is seaborn's.
    sns.set_theme(style="whitegrid")

    def _format_count(n):
        if n >= 1e6:
            return f'{n / 1e6:.1f}M'
        if n >= 1e3:
            return f'{n / 1e3:.0f}K'
        return f'{int(n)}'

    def _config_label(kp_string, max_kps=4):
        # Same grouping key create_dataset.py's config_registry uses -- Keypoint_Config is
        # already the exact ordered keypoint list (comma-joined) for that file/animal, produced
        # by the same open_and_extract_data() this notebook shares with create_dataset.py's
        # loaders. Shown as the actual keypoint list rather than an arbitrary "config_00" id,
        # since that id is meaningless outside this one dataframe.
        kps = [k.strip() for k in kp_string.split(',') if k.strip()]
        shown = ', '.join(kps[:max_kps])
        if len(kps) > max_kps:
            shown += f', … (+{len(kps) - max_kps} more)'
        return f'{len(kps)} kp: {shown}'

    # Total frames per (cohort, config) -- one stacked segment per distinct keypoint set
    # actually present in that cohort.
    frames_by_group = (
        combined_metadata_df.groupby(['Cohort', 'Keypoint_Config'])['File_Length']
        .sum()
        .reset_index()
    )
    cohort_totals = frames_by_group.groupby('Cohort')['File_Length'].sum().sort_values(ascending=False)
    cohorts_sorted = list(cohort_totals.index)

    # Color only the globally largest configs by total frame contribution across the whole
    # chart; fold the long tail into one neutral "Other configs" segment -- a 9th+ distinct hue
    # is never generated, per the categorical-palette rule.
    N_COLORED = 8
    config_totals = frames_by_group.groupby('Keypoint_Config')['File_Length'].sum().sort_values(ascending=False)
    top_configs = list(config_totals.index[:N_COLORED])

    # Validated categorical order (dataviz skill reference palette) -- passes the adjacent-pair
    # CVD/contrast gates for stacked bars specifically at all 8 slots.
    PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
    OTHER_COLOR = '#b5b3ac'

    config_color = {cfg: PALETTE[i] for i, cfg in enumerate(top_configs)}
    config_label = {cfg: _config_label(cfg) for cfg in top_configs}

    # Frame totals here span ~4 orders of magnitude (s_DANNCE's 23-kp cohort alone dwarfs every
    # other cohort combined). A log x-axis would fix that, but stacking is only geometrically
    # honest on a linear scale (a segment's rendered width has to equal its own value, which log
    # breaks -- and a first segment literally can't start at left=0 on a log axis). So: linear
    # scale, capped near the second-largest cohort, with the one outlier clipped and marked --
    # keeps every real stacked comparison correct and the other 27 cohorts legible against each
    # other, at the cost of s_DANNCE's bar not being to scale (its real total is still labelled).
    xlim = cohort_totals.iloc[1] * 1.35

    fig, ax = plt.subplots(figsize=(11, max(6, 0.32 * len(cohorts_sorted))))

    y_pos = np.arange(len(cohorts_sorted))
    label_offset = xlim * 0.012
    seen_labels = set()
    for y, cohort in zip(y_pos, cohorts_sorted):
        rows = frames_by_group[frames_by_group['Cohort'] == cohort].sort_values('File_Length', ascending=False)
        left = 0
        other_total = 0
        for _, row in rows.iterrows():
            cfg, n_frames = row['Keypoint_Config'], row['File_Length']
            if cfg in config_color:
                label = config_label[cfg] if cfg not in seen_labels else None
                draw_len = min(n_frames, max(0, xlim - left))
                ax.barh(y, draw_len, left=left, color=config_color[cfg], edgecolor='white',
                        linewidth=0.5, label=label)
                seen_labels.add(cfg)
                left += n_frames
            else:
                other_total += n_frames
        if other_total > 0:
            label = 'Other configs' if 'Other configs' not in seen_labels else None
            draw_len = min(other_total, max(0, xlim - left))
            ax.barh(y, draw_len, left=left, color=OTHER_COLOR, edgecolor='white',
                    linewidth=0.5, label=label)
            seen_labels.add('Other configs')
            left += other_total

        total = left
        if total > xlim:
            # break marker (two short diagonal ticks) at the clip edge, real total past it
            ax.plot([xlim - xlim * 0.006, xlim - xlim * 0.002], [y - 0.32, y + 0.32],
                    color='white', lw=1.6, solid_capstyle='round', zorder=5)
            ax.plot([xlim - xlim * 0.014, xlim - xlim * 0.01], [y - 0.32, y + 0.32],
                    color='white', lw=1.6, solid_capstyle='round', zorder=5)
            ax.text(xlim + label_offset, y, f'{_format_count(total)} (off scale)', va='center',
                    ha='left', fontsize=7, color='#52514e', fontweight='bold')
        else:
            ax.text(total + label_offset, y, _format_count(total), va='center', ha='left',
                    fontsize=7, color='#52514e')

    ax.set_xlim(0, xlim * 1.16)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cohorts_sorted, fontsize=8)
    ax.invert_yaxis()  # largest cohort at top
    ax.set_xlabel('Total frames', fontsize=11)
    ax.set_title('Total frames per dataset, stacked by keypoint-set config', fontsize=13,
                 fontweight='bold')
    ax.grid(axis='y', visible=False)  # whitegrid's default is both axes; bars don't need y-grid
    sns.despine(ax=ax)
    ax.legend(loc='lower right', fontsize=7, framealpha=0.9, title='Config (top 8 by total frames)')

    fig.tight_layout()
    _out_path = './results/big_picture/frames_per_dataset_by_config.png'
    fig.savefig(_out_path, dpi=150)
    print(f'Saved: {_out_path}')
    return fig, frames_by_group


if __name__ == "__main__":
    app.run()