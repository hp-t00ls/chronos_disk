import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import yaml
import json
import os
from scipy import stats

basedir = os.getcwd()
# load exact YAML configuration data into Pandas
data = {
    'conf_path': [],
    'dataset': [],
    'model_path' : [
        '/home/hippolyte/projects/my_DISK/results/models/pk_encoder/train/pk_encoder_3_w0_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1000_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/pk_encoder/train/pk_encoder_3a_w0_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1000_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/pk_encoder/train/pk_encoder_4_w0_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1000_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3_two-stage-train_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1000_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3a_two-stage-train_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1000_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_4_two-stage-train_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1000_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_8_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_8_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3e_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3e_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_4_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_4_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_5_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_5_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_6_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_6_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_1_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_7_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_7_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3d_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3d_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3c_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3c_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3b_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3b_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3a_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3a_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_3_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_2_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_2_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/hierarchical_disk/train/hierarchical_disk_1_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs',
        '/home/hippolyte/projects/my_DISK/results/models/transformer/train/transformer_INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs'
        ],
    'model_metrics': [],
    'model_params': []
}

for i in range(len(data['model_path'])):
    data['model_params'].append(f"{data['model_path'][i]}/model_params.json")
    folder_name = data['model_path'][i].split('/')[-1]
    test_root = os.path.dirname(os.path.dirname(data['model_path'][i]))
    test_path = os.path.join(test_root, 'test', f"test_{folder_name}")
    data['model_metrics'].append(f"{test_path}/mean_metrics_3_repeats.tsv")
    with open(f"{data['model_path'][i]}/.hydra/config.yaml", 'r') as f:
        conf_train = yaml.safe_load(f)
        data['conf_path'].append(conf_train['conf_network'])
        data['dataset'].append(conf_train['dataset']['name'])

# print(my_dict)
print(f"# of models with metrics: {len(data['model_metrics'])}")
print(f"# of models with params: {len(data['model_params'])}")
print(f"# of models: {len(data['model_path'])}")
print(f"# of datasets assigned: {len(data['dataset'])}")
# create a DataFrame
df = pd.DataFrame(data)

model_params_dicts_list = []
model_metrics_df_list = []
model_paths_list = []
model_datasets_list = []
model_config_list = []

# each model is tested = mean_metrics*.yaml, each model has a parameter count = model_params.json
for param, metric, model, dataset in zip(df['model_params'],df['model_metrics'], df['model_path'], df['dataset']):
    #print(i)
    with open(param,'r') as f:
        model_params_dicts_list.append(json.load(f))
    model_metrics_df_list.append(pd.read_csv(metric, sep ='\t'))
    model_paths_list.append(model)
    model_datasets_list.append(dataset)
    # Load config.yaml
    with open(f"{model}/.hydra/config.yaml", 'r') as f:
        model_config_list.append(yaml.safe_load(f))

#print(model_metrics_df_list[0].shape)
my_dict = {
    'Model_Type': [],
    'Model_Name': [],
    'Params_Total': [],
    'W0': [],
    'W1': [],
    'RMSE': [],
    'MPJPE': [],
    'PCK@0.01': [],
    'Dataset': [],
    'network.num_layers': [],
    'network.d_model': [],
    'network.dim_ff': [],
    'network.num_heads': [],
    'pk_encoder.num_layers': [],
    'pk_encoder.d_model': [],
    'pk_encoder.dim_ff': [],
    'pk_encoder.d_latent': [],
    'pk_encoder.num_heads': []
}

for i,j,k,d,cfg in zip(model_params_dicts_list, model_metrics_df_list, model_paths_list, model_datasets_list, model_config_list):
    my_dict['Model_Type'].append(i['Model_Type'])
    my_dict['Params_Total'].append(i['Params_Total'])
    if i['Model_Type'] == "hierarchical_disk":
        my_dict['W0'].append(i['Params_W0'])
        my_dict['W1'].append(i['Params_W1'])
    else:
        my_dict['W0'].append('N/A')
        my_dict['W1'].append('N/A')
    filtered_df = j[j['method'] != 'linear_interp']
    my_dict['MPJPE'].append(filtered_df['MPJPE'].iloc[0])
    my_dict['RMSE'].append(filtered_df['RMSE'].iloc[0])
    my_dict['PCK@0.01'].append(filtered_df['PCK@0.01'].iloc[0])
    my_dict['Dataset'].append(d)
    clean_name = k.split('/')[-1].replace('train_','').replace('_1500_epochs','').replace(f'_{d}','')
    my_dict['Model_Name'].append(clean_name)
    
    # Extract network parameters
    network_cfg = cfg['network']
    my_dict['network.num_layers'].append(network_cfg.get('num_layers', 'N/A'))
    my_dict['network.d_model'].append(network_cfg.get('d_model', 'N/A'))
    my_dict['network.dim_ff'].append(network_cfg.get('dim_ff', 'N/A'))
    my_dict['network.num_heads'].append(network_cfg.get('num_heads', 'N/A'))
    
    # Extract pk_encoder parameters (only for hierarchical_disk)
    if i['Model_Type'] == "hierarchical_disk":
        pk_encoder_cfg = network_cfg.get('pk_encoder', {})
        my_dict['pk_encoder.num_layers'].append(pk_encoder_cfg.get('num_layers', 'N/A'))
        my_dict['pk_encoder.d_model'].append(pk_encoder_cfg.get('d_model', 'N/A'))
        my_dict['pk_encoder.dim_ff'].append(pk_encoder_cfg.get('dim_ff', 'N/A'))
        my_dict['pk_encoder.d_latent'].append(pk_encoder_cfg.get('d_latent', 'N/A'))
        my_dict['pk_encoder.num_heads'].append(pk_encoder_cfg.get('num_heads', 'N/A'))
    else:
        my_dict['pk_encoder.num_layers'].append('N/A')
        my_dict['pk_encoder.d_model'].append('N/A')
        my_dict['pk_encoder.dim_ff'].append('N/A')
        my_dict['pk_encoder.d_latent'].append('N/A')
        my_dict['pk_encoder.num_heads'].append('N/A')
            
plot_df = pd.DataFrame(my_dict)

# Create a dataframe with averaged metrics across datasets
print("\n--- Creating averaged dataframe (collapsed across datasets) ---")
metric_cols = ['RMSE', 'MPJPE', 'PCK@0.01']
param_cols = ['W0', 'W1', 'Params_Total', 'network.num_layers', 'network.d_model', 
              'network.dim_ff', 'network.num_heads', 'pk_encoder.num_layers', 
              'pk_encoder.d_model', 'pk_encoder.dim_ff', 'pk_encoder.d_latent', 
              'pk_encoder.num_heads']

# Convert numeric columns for averaging
plot_df_numeric = plot_df.copy()
for col in metric_cols + param_cols:
    plot_df_numeric[col] = pd.to_numeric(plot_df_numeric[col], errors='coerce')

# Group by Model_Name and Model_Type, aggregate metrics by mean and keep first value for parameters
agg_dict = {col: 'mean' for col in metric_cols}
agg_dict.update({col: 'first' for col in param_cols + ['Model_Type']})
collapsed_df = plot_df_numeric.groupby('Model_Name', as_index=False).agg(agg_dict)

print(f"Original df shape: {plot_df.shape}")
print(f"Averaged df shape: {collapsed_df.shape}")
print(f"\nAveraged dataframe (first 5 rows):")
print(collapsed_df.head())

def analyze_parameter_correlations(df, condition=None, metric='RMSE', title_suffix="", hue_col=None):
    """
    Analyze correlation between network parameters and a performance metric.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing model data
    condition : pd.Series or bool array, optional
        Condition to filter dataframe (e.g., df['Model_Type'] == 'hierarchical_disk')
        If None, all data is used
    metric : str
        Metric to correlate with parameters ('RMSE', 'MPJPE', 'PCK@0.01')
    title_suffix : str
        Optional suffix to add to plot titles
    hue_col : str, optional
        Column name to color code the scatter points (e.g., 'Dataset')
    """
    if condition is None:
        filtered_df = df.copy()
    else:
        filtered_df = df[condition].copy()
    
    # Convert numeric columns
    numeric_cols = ['W0', 'W1', 'Params_Total', 'network.num_layers', 'network.d_model', 
                    'network.dim_ff', 'network.num_heads', 'pk_encoder.num_layers', 
                    'pk_encoder.d_model', 'pk_encoder.dim_ff', 'pk_encoder.d_latent', 
                    'pk_encoder.num_heads']
    for col in numeric_cols:
        if col in filtered_df.columns:
            filtered_df[col] = pd.to_numeric(filtered_df[col], errors='coerce')
    
    # Parameters to plot
    param_configs = [
        ('W0', 'Temporal Encoder (W0)'),
        ('W1', 'Spatial Decoder (W1)'),
        ('Params_Total', 'Total Parameters'),
        ('network.num_layers', 'Network Layers'),
        ('network.d_model', 'Network d_model'),
        ('network.dim_ff', 'Network dim_ff'),
        ('network.num_heads', 'Network Num Heads'),
        ('pk_encoder.num_layers', 'PK Encoder Layers'),
        ('pk_encoder.d_model', 'PK Encoder d_model'),
        ('pk_encoder.dim_ff', 'PK Encoder dim_ff'),
        ('pk_encoder.d_latent', 'PK Encoder d_latent'),
        ('pk_encoder.num_heads', 'PK Encoder Num Heads'),
    ]
    
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    axes = axes.flatten()
    
    handles, labels = None, None  # initialise before the loop
    
    for idx, (param, title) in enumerate(param_configs):
        if hue_col:
            # Check if 'Dataset' column exists before including it
            cols_to_select = [param, metric, hue_col]
            if 'Dataset' in filtered_df.columns:
                cols_to_select.append('Dataset')
            plot_data = filtered_df[cols_to_select].dropna()        
        else:
            plot_data = filtered_df[[param, metric]].dropna()
        
        if len(plot_data) > 1:
            # Scale large parameters for better visualization
            plot_data_scaled = plot_data.copy()
            param_display = param
            if param in ['W0', 'W1', 'Params_Total']:
                plot_data_scaled[param] = plot_data_scaled[param] / 1000
                param_display = f"{param} (×10³)"
            
            slope, intercept, r_value, p_value, std_err = stats.linregress(plot_data_scaled[param], plot_data_scaled[metric])
            
            if hue_col:
                # Only use style='Dataset' if the column exists in the dataframe
                plot_kwargs = {'x': param, 'y': metric, 'hue': hue_col, 'ax': axes[idx], 'palette': 'tab10', 'legend': True}
                if 'Dataset' in plot_data_scaled.columns:
                    plot_kwargs['style'] = 'Dataset'
                    plot_kwargs['markers'] = {
                        'INH2B_CLB_60_stride30_300Hz_to_60Hz_like_in_paper': 'o',
                        'INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper': 'X'
                    }
                sns.scatterplot(data=plot_data_scaled, **plot_kwargs)
                sns.regplot(data=plot_data_scaled, x=param, y=metric, ax=axes[idx],
                            scatter=False, color='black', line_kws={'linestyle': '--', 'alpha': 0.5})
                
                # capture handles from first subplot that actually has a legend
                if handles is None and axes[idx].get_legend():
                    handles, labels = axes[idx].get_legend_handles_labels()
                
                # remove all per-subplot legends
                if axes[idx].get_legend():
                    axes[idx].get_legend().remove()
            else:
                sns.regplot(data=plot_data_scaled, x=param, y=metric, ax=axes[idx])
                
            axes[idx].set_title(f'{title} vs {metric}{title_suffix}\nSlope: {slope:.3e} | R²: {r_value**2:.3f}')
            axes[idx].set_xlabel(param_display)
        else:
            axes[idx].text(0.5, 0.5, 'Not enough data', ha='center', va='center')
            axes[idx].set_title(title)
    
    # single legend to the right, outside the subplots
    if hue_col and handles is not None and labels is not None:
        fig.legend(handles, labels,
                   title=hue_col,
                   loc='center left',
                   bbox_to_anchor=(0.89, 0.5),
                   borderaxespad=0,
                   frameon=True)
    
    plt.tight_layout(rect=(0, 0, 0.88, 1))  # only called once, reserves right-side space
    plt.show()

# Create figures for each metric
# metrics = ['RMSE', 'MPJPE', 'PCK@0.01']
metrics = ['RMSE']
condition = plot_df['Model_Type'] == "hierarchical_disk"

# Filter out hierarchical_disk_3e from collapsed_df
collapsed_df_filtered = collapsed_df[collapsed_df['Model_Name'] != 'hierarchical_disk_3e'].copy()
#collapsed_df_filtered = collapsed_df.copy()
condition_averaged = collapsed_df_filtered['Model_Type'] == "hierarchical_disk"

print(f"\nFiltered averaged df shape (excluding hierarchical_disk_3e): {collapsed_df_filtered.shape}")

# Execute all visualizations on original data
hue_col = 'Model_Name'
for metric in metrics:
    print(f"\n--- Generating visualizations for {metric} (with datasets) ---")
    analyze_parameter_correlations(plot_df, condition, metric=metric, title_suffix='', hue_col=hue_col)

# Execute all visualizations on averaged data
for metric in metrics:
    print(f"\n--- Generating visualizations for {metric} (averaged across datasets, excluding hierarchical_disk_3e) ---")
    analyze_parameter_correlations(collapsed_df_filtered, condition_averaged, metric=metric, title_suffix='', hue_col=hue_col)

# Export hierarchical_disk config parameters to TSV
print("\n--- Exporting hierarchical_disk configuration parameters to TSV ---")

def flatten_dict(d, parent_key='', sep='.'):
    """Flatten nested dictionary"""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

# Collect all hierarchical_disk configs
hierarchical_configs = []
for idx, (model_params, model_path, config, d) in enumerate(zip(
    model_params_dicts_list,
    model_paths_list,
    model_config_list,
    model_datasets_list
)):
    if model_params['Model_Type'] == "hierarchical_disk":
        # Apply the clean_name logic used earlier
        clean_name = model_path.split('/')[-1].replace('train_','').replace('_1500_epochs','').replace(f'_{d}','')
        
        flat_config = flatten_dict(config['network'])
        flat_config['Model_Name'] = clean_name
        flat_config['Dataset'] = d
        
        # Add parameter counts directly from the loaded JSON dicts
        flat_config['W0'] = model_params.get('Params_W0', 'N/A')
        flat_config['W1'] = model_params.get('Params_W1', 'N/A')
        flat_config['Params_Total'] = model_params.get('Params_Total', 'N/A')
        
        hierarchical_configs.append(flat_config)

# Create DataFrame from configs
config_df = pd.DataFrame(hierarchical_configs)

# Convert param counts to numeric types (Int64 allows for missing values/NaNs if any)
config_df['W0'] = pd.to_numeric(config_df['W0'], errors='coerce').astype('Int64')
config_df['W1'] = pd.to_numeric(config_df['W1'], errors='coerce').astype('Int64')
config_df['Params_Total'] = pd.to_numeric(config_df['Params_Total'], errors='coerce').astype('Int64')

# Reorder columns to put Model_Name and Dataset first, parameter counts after, then sort alphabetically
cols = config_df.columns.tolist()
cols.remove('Model_Name')
cols.remove('Dataset')
param_cols = ['W0', 'W1', 'Params_Total']

# Remove the param cols from the remaining cols list so we don't duplicate them
for p in param_cols:
    if p in cols:
        cols.remove(p)

other_cols = sorted(cols)
config_df = config_df[['Model_Name', 'Dataset'] + param_cols + other_cols]

# Sort rows by Model_Name alphabetically
config_df = config_df.sort_values('Model_Name').reset_index(drop=True)

# Export to TSV
output_path = 'hierarchical_disk_config_parameters.tsv'
config_df.to_csv(output_path, sep='\t', index=False)
print(f"✓ Configuration parameters exported to: {output_path}")
print(f"  Shape: {config_df.shape[0]} models × {config_df.shape[1]} parameters")

import numpy as np

params = ['network.num_layers', 'network.d_model', 'network.dim_ff',
          'network.num_heads', 'pk_encoder.num_layers', 'pk_encoder.d_model',
          'pk_encoder.dim_ff', 'pk_encoder.d_latent', 'pk_encoder.num_heads',
          'W0', 'W1', 'Params_Total']

# convert to numeric
for p in params:
    collapsed_df[p] = pd.to_numeric(collapsed_df[p], errors='coerce')

# compute correlation of each parameter with RMSE
corr_matrix = collapsed_df[params + ['RMSE']].corr()

# option 1: full parameter × parameter correlation matrix
fig, axes = plt.subplots(1, 2, figsize=(20, 8))

sns.heatmap(corr_matrix[params].loc[params],  # param × param
            annot=True, fmt='.2f', cmap='RdYlGn',
            center=0, ax=axes[0])
axes[0].set_title('Parameter × Parameter Correlation')

# option 2: single column — each parameter vs RMSE only
rmse_corr = corr_matrix['RMSE'][params].sort_values()
sns.barplot(x=rmse_corr.values, y=rmse_corr.index, 
            palette=['red' if v > 0 else 'green' for v in rmse_corr.values],
            ax=axes[1])
axes[1].axvline(0, color='black', linewidth=0.8)
axes[1].set_title('Parameter Correlation with RMSE\n(green=lower RMSE, red=higher RMSE)')
axes[1].set_xlabel('Pearson r')

plt.tight_layout()
plt.show()