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
def _(glob, scipy):
    # SDANNCE: one recording session per .mat, holding an 'sdannce' struct whose m1/m2 fields
    # are the two rats' 3D trajectories. The DVN_* folders mix these with DANNCE *project*
    # files that look similar but are not trajectories (sparse Label3D hand-annotations, COM
    # files, camera parameters, network predictions), so select on the .mat variable directory
    # via whosmat -- it reads the header only, never the arrays.
    #
    # '-1.mat' files are re-exports of the same session as their non-suffixed counterpart --
    # identical m1/m2 kinematics, only the downstream sz_joint tSNE annotation differs (verified
    # by content diff) -- so keeping both would silently double-count that session's frames.
    #
    # Each DVN_* folder is one genotype/condition cohort (verified against
    # sDANNCE_file_info.csv's allDIR column and each folder's own filename prefixes), split out
    # the same way bogna is split by CP1A/CP1B/INH1A/INH2B/MoS1aD above. DVN_696AK6 (BEDDING),
    # DVN_CYDZ2F (TRIADS), and the three SCN2A "social round"/"WK1" folders (DVN_Q7CA6F,
    # DVN_TPRHHX, DVN_BHQBB7) hold no top-level 'sdannce' .mat files at all -- their pose data
    # (per dyadic rat pair, per session) sits nested under SDANNCE/<session>/save_data_AVG.mat
    # instead, alongside calibration/video/COM pipeline artifacts, a different export layout
    # this glob was never written to read -- so they never produce a cohort here (excluded by
    # construction, not by an extra filter; would need session-subfolder + rat-pairing logic
    # analogous to _sdannce_session_key's, not yet built).
    def _is_sdannce_session(path):
        try:
            return any(name == 'sdannce' for name, _, _ in scipy.io.whosmat(path))
        except Exception:
            return False

    def _sdannce_cohort(dvn_dir):
        return [f for f in sorted(glob.glob(
            f"/home/hippolyte/projects/behavior_data/s_DANNCE/{dvn_dir}/*.mat"))
            if _is_sdannce_session(f) and not f.endswith('-1.mat')]

    s_DANNCE_ASD_NRXN1 = _sdannce_cohort("DVN_1DOCOQ")
    s_DANNCE_LE_CONTROL_AMPH = _sdannce_cohort("DVN_4X8GTB")
    s_DANNCE_ASD_SCN2A = _sdannce_cohort("DVN_7RNDJY")
    s_DANNCE_ASD_FMR1 = _sdannce_cohort("DVN_DCII4E")
    s_DANNCE_ASD_CNTNAP2 = _sdannce_cohort("DVN_EMI8Z3")
    s_DANNCE_MOUSE = _sdannce_cohort("DVN_VKJHTD")
    s_DANNCE_ASD_GRIN2B = _sdannce_cohort("DVN_XNSYTC")
    s_DANNCE_ASD_ARID1B = _sdannce_cohort("DVN_0LZZMU")
    s_DANNCE_ASD_CHD8 = _sdannce_cohort("DVN_WWNZOX")
    return (
        s_DANNCE_ASD_ARID1B,
        s_DANNCE_ASD_CHD8,
        s_DANNCE_ASD_CNTNAP2,
        s_DANNCE_ASD_FMR1,
        s_DANNCE_ASD_GRIN2B,
        s_DANNCE_ASD_NRXN1,
        s_DANNCE_ASD_SCN2A,
        s_DANNCE_LE_CONTROL_AMPH,
        s_DANNCE_MOUSE,
    )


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
    # Sampling rate, animal species, dims, and confidence_score are all properties of the FILE
    # FORMAT, not of the cohort reading it -- every cohort sharing a file_type was
    # recorded/exported by the same pipeline for the same species, so each only needs stating
    # once here rather than repeated (and risking drift) across every cohort's config tuple.
    # Missing key / None field means genuinely not sourced yet, not "assumed" -- do not guess
    # a value in.
    #
    # 'dims' (2 or 3) and 'confidence_score' (True/False) are hand-entered here, same as every
    # other field in this dict -- NOT derived from the extracted N_Dimensions column (that one
    # counts raw array channels, e.g. mat_qualisys's x/y/z/residual reads as 4, which isn't the
    # same question as "is this 2D or 3D pose data"). 'dims' was filled in once, on request,
    # from evidence already established earlier in this project's own analysis (raw N_Dimensions
    # scans, array shapes, dataset names/docs). 'confidence_score' is left None -- yours to fill
    # in.
    #
    # 'lab' / 'year' / 'software' / 'doi' are citation-level metadata for the released dataset
    # each file_type reads -- keyed here, alongside the format-level fields, because every
    # file_type in this project happens to correspond to exactly one released dataset (one
    # format was written to read one specific release: mat_qualisys <-> bogna, sdannce_mat <->
    # s_DANNCE, calms21_json <-> CalMS21, etc. -- several COHORTS can share one file_type/dataset,
    # e.g. bogna's 19 cohorts or s_DANNCE's 7 genotypes, but no file_type spans more than one
    # released dataset). Same "None means not sourced yet" rule -- fill these in as you go.
    DEFAULT_METADATA_BY_FILE_TYPE = {
        # PAIRS -- 30 Hz per the PAIR-R24M README ("stored per timepoint at 30 Hz"), and
        # 108000 frames == exactly 1 h per recording. Animal: README's metadata.csv field
        # description says "Rat1, Rat2: the identities of animal1 and animal2".
        'pairs_csv': {'sampling_rate': 30, 'animal': 'rat', 'dims': 3, 'confidence_score': None,
                      'lab': 'Ölveczky (Harvard) & Dunn (Duke)', 'year': '2021',
                      'software': 'Cortex (Motion Analysis) physical tracking; baseline dataset for DANNCE',
                      'doi': '10.1101/2021.11.23.469743'},
        # MARS -- 30 Hz read straight from the .seq video header (frame_rate = 30.0), whose
        # allocated_frames also matches the pose json length exactly. Animal: MARS = Mouse
        # Action Recognition System; every session folder is literally named "MouseNNN_...".
        'mars_json': {'sampling_rate': 30, 'animal': 'mouse', 'dims': 2, 'confidence_score': True,
                      'lab': 'Anderson & Perona Labs (Caltech)', 'year': '2021',
                      'software': 'Mouse Action Recognition System (MARS)',
                      'doi': '10.7554/eLife.63720'},
        # SDANNCE -- 50 Hz, verified from frametimes.npy, whose second row holds real
        # timestamps: median dt = 0.020015 s (49.96 Hz), giving 90000 frames = 1801 s = 30 min.
        # This is the one file type here that is NOT 30 Hz; do not copy a neighbour's value.
        # Animal: 'rat' for 8 of the 9 raw cohorts (ratid/ratgen fields in the .mat) -- the
        # MOUSE cohort is the one exception (mouseid/mousestrain fields instead) and overrides
        # this at the cohort level below.
        'sdannce_mat': {'sampling_rate': 50, 'animal': 'rat', 'dims': 3, 'confidence_score': False,
                        'lab': 'Ölveczky (Harvard) & Dunn (Duke)', 'year': '2025',
                        'software': 'social-DANNCE', 'doi': '10.1016/j.cell.2025.01.044'},
        # MABe22 mouse triplets -- 30 Hz, per the dataset documentation ("1 minute each at
        # 30 Hz") and consistent with every clip being exactly 1800 frames. Animal: name.
        'mabe_npy': {'sampling_rate': 30, 'animal': 'mouse', 'dims': 2, 'confidence_score': False,
                     'lab': 'Kennedy, Anderson, Perona, & Yue Labs (Caltech)', 'year': '2021/2022',
                     'software': 'Poses generated via DeepLabCut and SLEAP; compatible with LLM tools like AmadeusGPT',
                     'doi': '10.48550/arXiv.2104.02710'},
        # CRIM13 -- verified: the distributed mp4s report 30.000 fps, and 9000 frames is exactly
        # 300 s, matching the dataset's 5 min clips. Animal: README -- "Caltech Resident-
        # Intruder Mouse dataset (CRIM13) ... two mice interacting in an enclosed arena".
        'crim13_csv': {'sampling_rate': 30, 'animal': 'mouse', 'dims': 2, 'confidence_score': False,
                       'lab': 'Anderson & Perona Labs (Caltech)', 'year': '2021 (Original collection ~2012)',
                       'software': 'Custom machine learning classifiers; benchmarked against SimBA and DeepPoseKit',
                       'doi': '10.22002/D1.1892'},
        # CalMS21 -- 30 Hz, the documented rate for the CalMS21 release; the tracking comes from
        # the same top-view MARS recordings verified above. Matches original_freq: 30 in the
        # existing CalMS21 dataset configs. Animal: CalMS21 = Caltech Mouse Social
        # Interactions 2021 (Sun et al.).
        'calms21_json': {'sampling_rate': 30, 'animal': 'mouse', 'dims': 2, 'confidence_score': True,
                         'lab': 'Kennedy, Anderson, Yue, & Perona Labs (Caltech)', 'year': '2021',
                         'software': 'MARS, SLEAP, A-SOiD, and SimBA',
                         'doi': '10.22002/D1.1991'},
        # bogna mocap family (mat_qualisys) -- 300 Hz, the Qualisys capture rate for the whole
        # family: every processed bogna dataset folder name encodes it
        # (e.g. bogna_60_stride30_300Hz_to_60Hz, FL2_60_stride30_300Hz_to_60Hz,
        # MoS1aD_drop_ankles_60_stride30_300Hz_to_60Hz), consistently "300Hz_to_60Hz" across
        # every cohort/task -- this is not one cohort's exception, it's the file type's rate.
        # Animal: CP1A's own info.txt -- "subjects: male c57BL mice".
        'mat_qualisys': {'sampling_rate': 300, 'animal': 'mouse', 'dims': 3, 'confidence_score': None,
                         'lab': 'Uusisaari Lab (OIST)', 'year': '2023',
                         'software': 'Qualisys Track Manager (QTM); paired with DISK (Deep Imputation for Skeleton Data)',
                         'doi': '10.1101/2023.06.25.546437'},
        # rat7M -- animal from the name itself (the Marshall/Olveczky rat 7-camera mocap
        # dataset); sampling rate not sourced yet.
        'mat_dannce': {'sampling_rate': 30, 'animal': 'rat', 'dims': 3, 'confidence_score': False,
                       'lab': 'Ölveczky (Harvard) & Dunn (Duke)', 'year': '2021',
                       'software': 'DANNCE', 'doi': '10.1038/s41592-021-01106-6'},
        # rodent3D -- neither sampling rate nor species confirmed from any local source yet;
        # "rodent" in the folder name is not specific enough to guess mouse vs rat from.
        'rodent3d_csv': {'sampling_rate': 30, 'animal': 'rat', 'dims': 3, 'confidence_score': False,
                         'lab': 'Betke & Hasselmo Labs (Boston University)', 'year': '2023',
                         'software': 'TokenPose and BehaVERT', 'doi': '10.1007/s11263-022-01714-5'},
    }

    def open_and_extract_data(f, file_type, dlc_likelihood_threshold):
        """
        :args f: (str) path to data file

        Supported formats:
           - .mat from QUALISYS software
           - .csv format with 3 columns per keypoints with names {kp}_x, {kp}_y, {kp}_z

        If keypoints not found in file, then they will be named '0', '1', '2', ...

        :return data_dict: dictionary mapping animal ids (or '' for single animal) to data arrays
        :return kp_dict: dictionary mapping animal ids to keypoint string lists
        :return sampling_rate: Hz for this file_type (DEFAULT_METADATA_BY_FILE_TYPE), or None
            if not yet sourced for this format
        :return animal: species default for this file_type (DEFAULT_METADATA_BY_FILE_TYPE), or
            None if not yet sourced for this format
        :return dims: 2 or 3 default for this file_type (DEFAULT_METADATA_BY_FILE_TYPE),
            hand-entered there; None until filled in
        :return confidence_score: True/False default for this file_type (DEFAULT_METADATA_BY_FILE_TYPE),
            hand-entered there; None until filled in
        :return lab, year, software, doi: citation metadata for this file_type's released
            dataset (DEFAULT_METADATA_BY_FILE_TYPE), hand-entered there; None until filled in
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
            # Qualisys' 4th channel is a reconstruction-quality "residual", not a coordinate --
            # drop it here the same way create_dataset.py does (data[..., :3]), so N_Dimensions
            # reports the real spatial dimensionality (3) instead of the raw channel count (4).
            data = data[:, :, :3]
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
            ## 14 of the 80 animal-tracks across the PAIR-R24M files are markerless (an2, all-NaN
            ## -- the recording's second rat was never fitted with retroreflective markers): skip
            ## them the same way sdannce_mat/mabe_npy skip their own empty/all-NaN tracks below,
            ## rather than counting a phantom animal's full frame count into the survey.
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

                animal_data = df.loc[:, columns].values.reshape((df.shape[0], len(keypoints), n_dims))
                if np.all(np.isnan(animal_data)):
                    continue
                data_dict[animal] = animal_data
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
                ## Extract Resident/Intruder (Mouse 0 / Mouse 1) -- skip an all-NaN track (as
                ## verified against the real data, doesn't currently occur here, but mars_json/
                ## calms21_json/sdannce_mat/pairs_csv all guard the same way, so this does too
                ## rather than silently overcounting if a future session lacks one mouse).
                black_cols = [(annotator, k, c) for k in keypoints_black for c in ['x', 'y']]
                black_data = seq_df[black_cols].values.reshape((len(seq_df), len(keypoints_black), 2))
                if not np.all(np.isnan(black_data)):
                    data_dict[f"{seq_name}_black_mouse"] = black_data
                    kp_dict[f"{seq_name}_black_mouse"] = base_kps_black

                white_cols = [(annotator, k, c) for k in keypoints_white for c in ['x', 'y']]
                white_data = seq_df[white_cols].values.reshape((len(seq_df), len(keypoints_white), 2))
                if not np.all(np.isnan(white_data)):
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

        # NOTE: not named `animal` -- that name is already the per-key loop variable above.
        file_type_defaults = DEFAULT_METADATA_BY_FILE_TYPE.get(file_type, {})
        return (data_dict, kp_dict, file_type_defaults.get('sampling_rate'),
                file_type_defaults.get('animal'), file_type_defaults.get('dims'),
                file_type_defaults.get('confidence_score'), file_type_defaults.get('lab'),
                file_type_defaults.get('year'), file_type_defaults.get('software'),
                file_type_defaults.get('doi'))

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
                                  animal=None, dataset=None, dims=None, confidence_score=None,
                                  lab=None, year=None, software=None, doi=None):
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
            "Dataset": dataset,
            "File_Type": file_type,
            "Animal": animal,
            "Animal_ID": animal_id if animal_id else None,
            "Dims": dims,
            "Confidence_Score": confidence_score,
            "Lab": lab,
            "Year": year,
            "Software": software,
            "DOI": doi,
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
            # sampling_rate and animal both now default from file_type (open_and_extract_data
            # resolves them via DEFAULT_METADATA_BY_FILE_TYPE below) -- these slots only
            # override those defaults for a cohort that genuinely differs from its file_type's
            # usual value. None just takes the file_type default; s_DANNCE_MOUSE is currently
            # the only cohort that needs the animal override (sdannce_mat defaults to 'rat',
            # but that one cohort's own .mat fields -- mouseid/mousestrain, not ratid/ratgen --
            # confirm it's mice).
            sampling_rate_override = config[2] if len(config) > 2 else None
            animal_override = config[3] if len(config) > 3 else None
            # dataset: which released dataset this cohort is part of. Defaults to the cohort's
            # own name -- correct as-is for a cohort that IS its whole dataset (rat7M, rodent3D,
            # PAIRS, MARS, MABE22_mouse, CRIM13); only cohorts split out of a larger released
            # dataset (bogna, s_DANNCE, CalMS21) need the 5th slot set.
            dataset = config[4] if len(config) > 4 else cohort_name
            # dims/confidence_score: same override mechanism as sampling_rate/animal -- None
            # just takes the file_type default from DEFAULT_METADATA_BY_FILE_TYPE. (Citation
            # metadata -- lab/year/software/DOI -- lives in that same dict, keyed by file_type,
            # and has no per-cohort override slot here: every file_type maps to exactly one
            # released dataset, so there's nothing for a per-cohort override to mean.)
            dims_override = config[5] if len(config) > 5 else None
            confidence_score_override = config[6] if len(config) > 6 else None

            cohort_rows = []
            n_missing, n_errors = 0, 0

            for filepath in tqdm(file_list, desc=f"Processing {cohort_name}"):
                if not os.path.exists(filepath):
                    n_missing += 1
                    continue

                try:
                    (data_dict, kp_dict, default_sampling_rate, default_animal, default_dims,
                     default_confidence_score, lab, year, software, doi) = open_and_extract_data(
                        filepath, file_type, dlc_likelihood_threshold)
                    sampling_rate = sampling_rate_override if sampling_rate_override is not None else default_sampling_rate
                    animal = animal_override if animal_override is not None else default_animal
                    dims = dims_override if dims_override is not None else default_dims
                    confidence_score = confidence_score_override if confidence_score_override is not None else default_confidence_score

                    for animal_id, data in data_dict.items():
                        keypoints = kp_dict[animal_id]
                        row = summarize_extracted_data(filepath, cohort_name, file_type, animal_id, data, keypoints,
                                                        sampling_rate, animal=animal, dataset=dataset,
                                                        dims=dims, confidence_score=confidence_score,
                                                        lab=lab, year=year, software=software, doi=doi)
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
    def build_config_mapping_tables(combined_metadata_df, output_dir=None):
        """
        Two tables, both keyed by the same Config Name numbering (config_col_map, also
        returned so other tables -- e.g. the cohort/dataset summaries -- can refer to
        "Config 00" and mean the same keypoint set):
        1. mapping_df: the exact keypoints for each Config Name.
        2. cohort_config_ratio_df: one row per cohort, one column per Config Name showing the
           % of that cohort's files using it, plus '# of files' / '% of files' (of the grand
           total) and Total_Frames (the full aggregated File_Length for that cohort, i.e. a
           sum, not an average).
        """
        if combined_metadata_df.empty:
            print("DataFrame is empty, cannot build config mapping tables.")
            return pd.DataFrame(), pd.DataFrame(), {}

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

        # 2. Per-cohort ratio of files across configs, plus each cohort's full aggregated
        # File_Length (a sum -- "how many frames this cohort represents", not an average).
        total_all_files = len(combined_metadata_df)
        config_counts = combined_metadata_df.groupby(['Cohort', 'Keypoint_Config']).size().unstack(fill_value=0)
        cohort_totals = combined_metadata_df.groupby('Cohort').size()
        cohort_total_frames = combined_metadata_df.groupby('Cohort')['File_Length'].sum()

        config_pcts = config_counts.div(cohort_totals, axis=0) * 100
        config_pcts = config_pcts.rename(columns=config_col_map)
        config_pcts['# of files'] = cohort_totals
        config_pcts['% of files'] = (cohort_totals / total_all_files) * 100
        config_pcts['Total_Frames'] = cohort_total_frames

        cohort_config_ratio_df = config_pcts.reset_index()
        config_cols = [c for c in cohort_config_ratio_df.columns if c.startswith('Config')]
        final_cols = ['Cohort'] + config_cols + ['# of files', '% of files', 'Total_Frames']
        cohort_config_ratio_df = cohort_config_ratio_df[final_cols]

        cols_to_round = config_cols + ['% of files']
        cohort_config_ratio_df[cols_to_round] = cohort_config_ratio_df[cols_to_round].round(2)

        # 3. Save to files
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

            mapping_path = os.path.join(output_dir, 'config_mapping.tsv')
            mapping_df.to_csv(mapping_path, sep='\t', index=False)
            print(f"Configuration mapping table saved to: {mapping_path}")

            ratio_path = os.path.join(output_dir, 'cohort_config_ratio.tsv')
            cohort_config_ratio_df.to_csv(ratio_path, sep='\t', index=False)
            print(f"Cohort config-ratio table saved to: {ratio_path}")

        return mapping_df, cohort_config_ratio_df, config_col_map

    return (build_config_mapping_tables,)

@app.cell
def _(os, pd):
    def build_summary_table(combined_metadata_df, group_col, output_path=None):
        """
        One row per `group_col` value -- called with group_col='Cohort' for the per-cohort
        table, and group_col='Dataset' for the per-dataset rollup (combined_metadata_df's
        'Dataset' column defaults to a cohort's own name when that cohort IS its whole
        dataset, e.g. rat7M/rodent3D/PAIRS/MARS/MABE22_mouse/CRIM13 -- see
        cohorts_configuration's 5th tuple element -- so bogna's 18 cohorts and s_DANNCE's 7
        genotype cohorts each collapse to one row when group_col='Dataset').

        A group spanning more than one species (only s_DANNCE currently: 'rat' for 6 genotype
        cohorts, 'mouse' for s_DANNCE_MOUSE) is split into one row per species instead of one
        blended row -- 's_DANNCE' becomes 's_DANNCE_rat' and 's_DANNCE_mouse'. A group with a
        single species keeps its plain name.

          - N_Sessions: number of file/animal rows in the group (one row per extracted animal
            -- e.g. a two-animal-per-file format like PAIRS/s_DANNCE counts m1 and m2 as 2).
          - N_Animals: number of distinct Animal_ID slots seen (e.g. 2 for PAIRS/s_DANNCE/MARS/
            CalMS21, up to 3 for MABe22, 1 for a single-animal format like bogna/rat7M/
            rodent3D, where Animal_ID is never set).
          - N_Dimensions / Sampling_Rate_Hz / Animal / Dims / Confidence_Score: first non-null
            value -- constant within the group in practice, since every cohort of one dataset
            shares one file_type. Dims (2 or 3) and Confidence_Score (True/False) are
            hand-entered in DEFAULT_METADATA_BY_FILE_TYPE, not derived from N_Dimensions.
          - Lab / Year / Software / DOI: from DEFAULT_METADATA_BY_FILE_TYPE, only included when
            group_col='Dataset' -- they're properties of the released dataset, not meaningful
            per-cohort, so they're left out of cohort_summary.tsv (group_col='Cohort').
          - N_Keypoints_Range: "min-max" across the group's own N_Keypoints column (a single
            number, not a range, when every row in the group has the same keypoint count).
          - Total_Frames: sum of File_Length across the group.
          - Pct_of_Total_Frames: this group's Total_Frames as a percentage of the grand total
            File_Length across every row in combined_metadata_df (i.e. across every
            cohort/dataset in cohorts_configuration, not just the rows in this one table) --
            "how many frames this group represents out of everything combined."
        """
        if combined_metadata_df.empty:
            print("DataFrame is empty, cannot build summary.")
            return pd.DataFrame()

        def _first_non_null(s):
            s = s.dropna()
            return s.iloc[0] if len(s) else None

        grand_total_frames = combined_metadata_df['File_Length'].sum()

        # A group spanning more than one species (e.g. s_DANNCE: 'rat' for 6 genotype cohorts,
        # 'mouse' for s_DANNCE_MOUSE) gets split into one row per species, named
        # '{group_name}_{animal}' (e.g. 's_DANNCE_rat' / 's_DANNCE_mouse') instead of one row
        # that can only report a single first-non-null Animal value. A group with a single
        # species (the common case) keeps its plain name, unaffected.
        if 'Animal' in combined_metadata_df:
            animals_per_group = combined_metadata_df.groupby(group_col)['Animal'].nunique(dropna=True)
            mixed_groups = set(animals_per_group[animals_per_group > 1].index)
        else:
            mixed_groups = set()

        if mixed_groups:
            effective_group = combined_metadata_df.apply(
                lambda row: f"{row[group_col]}_{row['Animal']}"
                if row[group_col] in mixed_groups and pd.notna(row['Animal']) else row[group_col],
                axis=1,
            )
        else:
            effective_group = combined_metadata_df[group_col]

        rows = []
        for group_name, group in combined_metadata_df.groupby(effective_group):
            kp_min, kp_max = int(group['N_Keypoints'].min()), int(group['N_Keypoints'].max())
            # Animal_ID is None for single-animal formats (never set, see open_and_extract_data's
            # data_dict[''] branches) -- nunique() would then read 0, not the correct 1.
            n_animals = group['Animal_ID'].nunique() if 'Animal_ID' in group else 0
            total_frames = int(group['File_Length'].sum())
            row = {
                group_col: group_name,
                'N_Sessions': len(group),
                'N_Animals': max(n_animals, 1),
                'N_Dimensions': _first_non_null(group['N_Dimensions']),
                'N_Keypoints_Range': f"{kp_min}-{kp_max}" if kp_min != kp_max else str(kp_min),
                'Sampling_Rate_Hz': _first_non_null(group['Sampling_Rate_Hz']),
                'Total_Frames': total_frames,
                'Pct_of_Total_Frames': round(100 * total_frames / grand_total_frames, 4) if grand_total_frames else 0.0,
                'Animal': _first_non_null(group['Animal']) if 'Animal' in group else None,
                'Dims': _first_non_null(group['Dims']) if 'Dims' in group else None,
                'Confidence_Score': _first_non_null(group['Confidence_Score']) if 'Confidence_Score' in group else None,
            }
            # Lab/Year/Software/DOI are dataset-level only -- not meaningful per-cohort (they're
            # properties of the released DATASET, see DEFAULT_METADATA_BY_FILE_TYPE), so they're
            # left out of cohort_summary.tsv (group_col='Cohort') and only appear in
            # dataset_summary.tsv.
            if group_col == 'Dataset':
                for col in ('Lab', 'Year', 'Software', 'DOI'):
                    row[col] = _first_non_null(group[col]) if col in group else None
            rows.append(row)

        summary_df = pd.DataFrame(rows).sort_values(group_col).reset_index(drop=True)

        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            summary_df.to_csv(output_path, sep='\t', index=False)
            print(f"{group_col} summary table saved to: {output_path}")

        return summary_df

    return (build_summary_table,)

@app.cell
def _(
    CP1A_clb, CP1B_clb, INH1A_clb, INH2B_clb, MoS1aD_clb,
    CP1A_fl2, CP1B_fl2, INH1A_fl2, INH2B_fl2, MoS1aD_fl2,
    MoS1aD_TRM1, MoS1aD_TRM10, MoS1aD_TRM15, MoS1aD_TRM20,
    MoS1aD_TRM2_5, MoS1aD_TRM30, MoS1aD_TRM40, MoS1aD_TRM5,
    PAIRS, MARS, MABE22_mouse,
    s_DANNCE_ASD_CNTNAP2, s_DANNCE_ASD_FMR1, s_DANNCE_ASD_GRIN2B,
    s_DANNCE_ASD_NRXN1, s_DANNCE_ASD_SCN2A, s_DANNCE_LE_CONTROL_AMPH, s_DANNCE_MOUSE,
    s_DANNCE_ASD_ARID1B, s_DANNCE_ASD_CHD8,
    rat7M, rodent3D, crim13, CalMS21_task1, CalMS21_task2, CalMS21_task3,
    export_cohort_metadata_to_tsv, build_config_mapping_tables, build_summary_table,
    ):
    # Map all the cohorts to the correct 'file_type' string parameter. Tuple is
    # (file_list, file_type, sampling_rate_override, animal_override, dataset, dims_override,
    # confidence_score_override). sampling_rate, animal, dims, and confidence_score all default
    # from file_type (see DEFAULT_METADATA_BY_FILE_TYPE in open_and_extract_data's cell) --
    # leave a slot None to just take that default; only set one when a specific cohort genuinely
    # differs from its file_type's usual value (only s_DANNCE_MOUSE does, below, for animal).
    # Citation metadata (lab/year/software/DOI) has no slot here at all -- it's also read
    # straight from DEFAULT_METADATA_BY_FILE_TYPE, keyed by file_type (see that dict's own
    # comment for why file_type is the right key for it too).
    #
    # `dataset` names which released dataset this cohort is one part of -- some datasets ARE a
    # single cohort (rat7M, rodent3D, PAIRS, MARS, MABE22_mouse, CRIM13: one entry each, so the
    # 5th slot is left out and defaults to the cohort's own key, see export_cohort_metadata_to_tsv
    # below), others are released as one dataset split into many cohorts (bogna: 19 entries below
    # all share dataset='bogna'; s_DANNCE: 7 genotype cohorts share dataset='s_DANNCE'; CalMS21:
    # 3 task splits share dataset='CalMS21'). This is what lets downstream aggregation roll
    # per-cohort rows back up to "how much data does this released dataset actually contribute".
    cohorts_configuration = {
        ############# BOGNA DATASETS #############
        # Climbing
        'CP1A_clb': (CP1A_clb, 'mat_qualisys', None, None, 'bogna'),
        'CP1B_clb': (CP1B_clb, 'mat_qualisys', None, None, 'bogna'),
        'INH1A_clb': (INH1A_clb, 'mat_qualisys', None, None, 'bogna'),
        'INH2B_clb': (INH2B_clb, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_clb': (MoS1aD_clb, 'mat_qualisys', None, None, 'bogna'),
        # Open Field
        'CP1A_fl2': (CP1A_fl2, 'mat_qualisys', None, None, 'bogna'),
        'CP1B_fl2': (CP1B_fl2, 'mat_qualisys', None, None, 'bogna'),
        'INH1A_fl2': (INH1A_fl2, 'mat_qualisys', None, None, 'bogna'),
        'INH2B_fl2': (INH2B_fl2, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_fl2': (MoS1aD_fl2, 'mat_qualisys', None, None, 'bogna'),
        # TRM
        'MoS1aD_TRM1': (MoS1aD_TRM1, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_TRM2_5': (MoS1aD_TRM2_5, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_TRM5': (MoS1aD_TRM5, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_TRM10': (MoS1aD_TRM10, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_TRM15': (MoS1aD_TRM15, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_TRM20': (MoS1aD_TRM20, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_TRM30': (MoS1aD_TRM30, 'mat_qualisys', None, None, 'bogna'),
        'MoS1aD_TRM40': (MoS1aD_TRM40, 'mat_qualisys', None, None, 'bogna'),
        ##############
        # Rat7M
        'rat7M': (rat7M, 'mat_dannce', None, None),
        # Rodent3D
        'rodent3D': (rodent3D, 'rodent3d_csv', None, None),
        'PAIRS': (PAIRS, 'pairs_csv', None, None),
        'MARS': (MARS, 'mars_json', None, None),
        # s_DANNCE split by cohort/genotype (DVN_* folder), same as bogna above. SCN2A_SOC1/
        # SOC3/WK1 (DVN_Q7CA6F/TPRHHX/BHQBB7) and SCN2A_SOC2 (empty on Dataverse itself) have
        # no entry here -- see the cohort-definition cell's comment for why (nested per-session
        # pose files, a layout this pipeline doesn't ingest yet, vs. SOC2 having no files at
        # all) -- rather than an empty one.
        's_DANNCE_ASD_CNTNAP2': (s_DANNCE_ASD_CNTNAP2, 'sdannce_mat', None, None, 's_DANNCE'),
        's_DANNCE_ASD_FMR1': (s_DANNCE_ASD_FMR1, 'sdannce_mat', None, None, 's_DANNCE'),
        's_DANNCE_ASD_GRIN2B': (s_DANNCE_ASD_GRIN2B, 'sdannce_mat', None, None, 's_DANNCE'),
        's_DANNCE_ASD_NRXN1': (s_DANNCE_ASD_NRXN1, 'sdannce_mat', None, None, 's_DANNCE'),
        's_DANNCE_ASD_SCN2A': (s_DANNCE_ASD_SCN2A, 'sdannce_mat', None, None, 's_DANNCE'),
        's_DANNCE_LE_CONTROL_AMPH': (s_DANNCE_LE_CONTROL_AMPH, 'sdannce_mat', None, None, 's_DANNCE'),
        's_DANNCE_ASD_ARID1B': (s_DANNCE_ASD_ARID1B, 'sdannce_mat', None, None, 's_DANNCE'),
        's_DANNCE_ASD_CHD8': (s_DANNCE_ASD_CHD8, 'sdannce_mat', None, None, 's_DANNCE'),
        # animal override: sdannce_mat defaults to 'rat', but this cohort's own .mat fields
        # (mouseid/mousestrain, not ratid/ratgen -- verified directly) confirm it's mice.
        's_DANNCE_MOUSE': (s_DANNCE_MOUSE, 'sdannce_mat', None, 'mouse', 's_DANNCE'),
        'MABE22_mouse': (MABE22_mouse, 'mabe_npy', None, None),
        'CRIM13': (crim13, 'crim13_csv', None, None),
        'CalMS21_task1': (CalMS21_task1, 'calms21_json', None, None, 'CalMS21'),
        'CalMS21_task2': (CalMS21_task2, 'calms21_json', None, None, 'CalMS21'),
        'CalMS21_task3': (CalMS21_task3, 'calms21_json', None, None, 'CalMS21'),
    }

    # 1. Generate the raw TSV files
    combined_metadata_df = export_cohort_metadata_to_tsv(
        cohorts_dict=cohorts_configuration,
        output_dir='./results/big_picture/cohort_metadata_tsvs',
    )

    # 2. Generate the config->keypoints mapping table and the per-cohort config-ratio table
    # (both share one Config Name numbering, config_col_map)
    mapping_df, cohort_config_ratio_df, config_col_map = build_config_mapping_tables(
        combined_metadata_df=combined_metadata_df,
        output_dir='./results/big_picture'
    )

    # 3. Generate the per-cohort and per-dataset summary tables (same columns; per-dataset
    # rolls a released dataset's cohorts back together, e.g. bogna's 18 cohorts and s_DANNCE's
    # 7 genotype cohorts each collapse to one row; a cohort that IS its whole dataset -- rat7M,
    # rodent3D, PAIRS, MARS, MABE22_mouse, CRIM13 -- still gets its own row either way)
    cohort_summary_df = build_summary_table(
        combined_metadata_df=combined_metadata_df,
        group_col='Cohort',
        output_path='./results/big_picture/cohort_summary.tsv'
    )
    dataset_summary_df = build_summary_table(
        combined_metadata_df=combined_metadata_df,
        group_col='Dataset',
        output_path='./results/big_picture/dataset_summary.tsv'
    )

    # Return all to Marimo so they can be viewed in the app
    return (combined_metadata_df, mapping_df, cohort_config_ratio_df, cohort_summary_df,
            dataset_summary_df)


@app.cell
def _(combined_metadata_df, np):
    # Privately named (_sns/_plt): 'sns'/'plt' are already imported (unused) in the notebook's
    # first cell, and marimo requires variable names to be unique across cells unless prefixed
    # with an underscore.
    import seaborn as _sns
    import matplotlib.pyplot as _plt

    _sns.set_theme(style="whitegrid")

    def _format_count(n):
        if n >= 1e6:
            return f'{n / 1e6:.1f}M'
        if n >= 1e3:
            return f'{n / 1e3:.0f}K'
        return f'{int(n)}'

    # 1. Group by Cohort only (ignore configs)
    cohort_totals = combined_metadata_df.groupby('Cohort')['File_Length'].sum().sort_values(ascending=False)
    cohorts_sorted = list(cohort_totals.index)
    values_sorted = cohort_totals.values

    # 2. Setup the figure
    fig, ax = _plt.subplots(figsize=(10, max(6, 0.32 * len(cohorts_sorted))))
    y_pos = np.arange(len(cohorts_sorted))

    # 3. Draw simple, unstacked bars
    bars = ax.barh(y_pos, values_sorted, color='#2a78d6', edgecolor='white', linewidth=0.5, height=0.75)

    # 4. Switch to logarithmic scale
    ax.set_xscale('log')

    # 5. Add text labels next to each bar
    for i, (bar, val) in enumerate(zip(bars, values_sorted)):
        # On a log scale, we multiply to add consistent visual padding (rather than adding)
        ax.text(val * 1.15, bar.get_y() + bar.get_height() / 2,
                _format_count(val),
                va='center', ha='left', fontsize=8, color='#52514e')

    # 6. Formatting
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cohorts_sorted, fontsize=8)
    ax.invert_yaxis()  # Largest cohort at the top

    # Pad the right limit so the text labels don't get cut off (10x due to log scale)
    ax.set_xlim(right=cohort_totals.max() * 10)

    ax.set_xlabel('Total frames (Logarithmic Scale)', fontsize=11)
    ax.set_title('Total frames per dataset', fontsize=13, fontweight='bold')

    # Clean up grid and spines
    ax.grid(axis='y', visible=False)
    # ONLY show major grid lines
    ax.grid(axis='x', which='major', linestyle='-', alpha=0.7)
    _sns.despine(ax=ax)

    fig.tight_layout()
    _out_path = './results/big_picture/frames_per_dataset_log.png'
    fig.savefig(_out_path, dpi=150)
    print(f'Saved: {_out_path}')

    return fig, cohort_totals


@app.cell
def _(combined_metadata_df, np):
    # Same chart as above, but by recording duration instead of raw frame count -- see the
    # frames-per-dataset cell for the shared setup comments. Kept as a separate cell (all locals
    # underscore-prefixed, bare return) rather than replacing it: raw frame count is what a
    # training pipeline actually consumes, duration is "how much behavior was recorded"; native
    # sampling rates span 30-300Hz across file types (a 10x spread), so the two rank cohorts
    # differently and both are worth seeing.
    import seaborn as _sns
    import matplotlib.pyplot as _plt

    _sns.set_theme(style="whitegrid")

    def _format_seconds(n):
        if n >= 1e6:
            return f'{n / 1e6:.1f}Ms'
        if n >= 1e3:
            return f'{n / 1e3:.0f}Ks'
        return f'{int(n)}s'

    # Duration per file (seconds) = File_Length (frames) / Sampling_Rate_Hz -- computed per row,
    # not by dividing a cohort's summed File_Length by one rate, so a cohort would still be
    # correct even if a row-level sampling_rate_override made it non-uniform. Without this,
    # cohorts recorded at different native rates aren't comparable: File_Length alone counts a
    # 300Hz file's frames as 10x an equal-length 30Hz file's, which is a recording-rate artifact,
    # not more recorded behavior.
    _duration_sec = combined_metadata_df['File_Length'] / combined_metadata_df['Sampling_Rate_Hz']

    _cohort_totals = _duration_sec.groupby(combined_metadata_df['Cohort']).sum().sort_values(ascending=False)
    _cohorts_sorted = list(_cohort_totals.index)
    _values_sorted = _cohort_totals.values

    _fig, _ax = _plt.subplots(figsize=(10, max(6, 0.32 * len(_cohorts_sorted))))
    _y_pos = np.arange(len(_cohorts_sorted))

    _bars = _ax.barh(_y_pos, _values_sorted, color='#2a78d6', edgecolor='white', linewidth=0.5, height=0.75)
    _ax.set_xscale('log')

    for _i, (_bar, _val) in enumerate(zip(_bars, _values_sorted)):
        # On a log scale, we multiply to add consistent visual padding (rather than adding)
        _ax.text(_val * 1.15, _bar.get_y() + _bar.get_height() / 2,
                 _format_seconds(_val),
                 va='center', ha='left', fontsize=8, color='#52514e')

    _ax.set_yticks(_y_pos)
    _ax.set_yticklabels(_cohorts_sorted, fontsize=8)
    _ax.invert_yaxis()  # Largest cohort at the top

    # Pad the right limit so the text labels don't get cut off (10x due to log scale)
    _ax.set_xlim(right=_cohort_totals.max() * 10)

    _ax.set_xlabel('Total recording duration, seconds (Logarithmic Scale)', fontsize=11)
    _ax.set_title('Total recording duration per dataset', fontsize=13, fontweight='bold')

    _ax.grid(axis='y', visible=False)
    _ax.grid(axis='x', which='major', linestyle='-', alpha=0.7)
    _sns.despine(ax=_ax)

    _fig.tight_layout()
    _out_path = './results/big_picture/duration_per_dataset_log.png'
    _fig.savefig(_out_path, dpi=150)
    print(f'Saved: {_out_path}')

    return

if __name__ == "__main__":
    app.run()