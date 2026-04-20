import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. Load your exact YAML configuration data into Pandas
data = {
    'conf_path': ['/home/hippolyte/projects/my_DISK/DISK/conf/network/hierarchical_disk/*', '/home/hippolyte/projects/my_DISK/DISK/conf/network/transformer.yaml'],
    'dataset': ['INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper', 'INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper'],
    'model_path': ['/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/*', '/home/hippolyte/projects/my_DISK/results/models/transformer/train/*'],
    'model_metrics': 