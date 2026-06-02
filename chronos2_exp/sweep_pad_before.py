#!/usr/bin/env python3
"""
Sweep script: Vary --pad-before from 1 to 30 and plot RMSE convergence to baseline.
Baseline RMSE loaded from transformer model results.
"""

import subprocess
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import re

# --- CONFIGURATION ---
BASELINE_TSV = Path("/home/hippolyte/projects/my_DISK/results/models/transformer/test/test_transformer_INH2B_FL2_300_stride150_300Hz_1500_epochs_og_coord/mean_metrics_4_repeats.tsv")
DATASET = "INH2B_FL2_300_stride150_300Hz"
CHRONOS_MODEL = "amazon/chronos-2"
OUTPUT_DIR = Path(__file__).parent / "outputs_chronos2_forcast"
PLOT_DIR = OUTPUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Load baseline RMSE
baseline_df = pd.read_csv(BASELINE_TSV, sep='\t')
baseline_rmse = baseline_df[baseline_df['method'] == 'transformer']['RMSE'].values[0]
print(f"✓ Baseline RMSE (Transformer): {baseline_rmse:.6f}\n")

# Sweep pad-before values
pad_before_values = list(range(200, 250))  
results = []

print(f"Running {len(pad_before_values)} experiments with pad-before sweep...")
print("-" * 70)

for idx, pad_before in enumerate(pad_before_values, 1):
    print(f"[{idx:2d}/{len(pad_before_values)}] pad-before={pad_before:2d}...", end=" ", flush=True)
    
    cmd = [
        "python", "chronos2_disk_inference.py",
        "--dataset", DATASET,
        "--VI",
        "--disk",
        "--pad-before", str(pad_before),
        "--no-log",
    ]
    
    try:
        result = subprocess.run(
            cmd, 
            cwd=Path(__file__).parent,
            capture_output=True, 
            text=True, 
            timeout=300
        )
        
        # Extract RMSE from stdout using regex
        rmse_match = re.search(r"Aggregated Imputation Metrics:.*?RMSE:\s+([\d.]+)", result.stdout, re.DOTALL)
        if rmse_match:
            rmse = float(rmse_match.group(1))
            results.append({'pad_before': pad_before, 'rmse': rmse})
            delta = rmse - baseline_rmse
            status = "✓" if delta >= 0 else "✗"
            print(f"RMSE={rmse:.6f} (Δ={delta:+.6f}) {status}")
        else:
            print(f"⚠️  Could not extract RMSE")
            # Try to find RMSE in the output
            if "RMSE" in result.stdout:
                print(f"   Found RMSE in output but regex failed")
                print(f"   Output snippet: {result.stdout[-500:]}")
            
    except subprocess.TimeoutExpired:
        print("✗ TIMEOUT")
    except Exception as e:
        print(f"✗ ERROR: {e}")

print("-" * 70)

if not results:
    print("✗ No results collected. Exiting.")
    sys.exit(1)

results_df = pd.DataFrame(results)
print(f"\n✓ Collected {len(results_df)} results\n")
print(results_df.to_string(index=False))

# --- PLOTTING ---
sns.set_theme(style="whitegrid", palette="deep")

fig, ax = plt.subplots(figsize=(10, 5))

sns.lineplot(data=results_df, x='pad_before', y='rmse', marker='o', linewidth=2, 
             markersize=6, label='Chronos-2 (--disk)', ax=ax, color='steelblue')

ax.axhline(y=baseline_rmse, color='coral', linestyle='--', linewidth=1.5, 
           label=f'Transformer Baseline', alpha=0.8)

# Find where curve reaches baseline
crossing_idx = (results_df['rmse'] <= baseline_rmse).idxmax() if (results_df['rmse'] <= baseline_rmse).any() else None
if crossing_idx is not None and (results_df['rmse'] <= baseline_rmse).iloc[crossing_idx]:
    crossing_pad_before = results_df.loc[crossing_idx, 'pad_before']
    crossing_rmse = results_df.loc[crossing_idx, 'rmse']
    ax.axvline(x=crossing_pad_before, color='green', linestyle=':', linewidth=1.5, alpha=0.7)
    ax.text(crossing_pad_before, baseline_rmse * 1.02, f'pb={int(crossing_pad_before)}', 
            ha='center', fontsize=9, color='green', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='green', alpha=0.8))

ax.set_xlabel('pad-before (frames)', fontsize=11)
ax.set_ylabel('RMSE', fontsize=11)
ax.set_title(f'Chronos-2 RMSE vs pad-before', fontsize=12)
ax.legend(fontsize=10, loc='best')

plt.tight_layout()
plot_path = PLOT_DIR / f"pad_before_sweep_{DATASET}.png"
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"\n📊 Plot saved to: {plot_path}")
plt.close()

# Save results to TSV
results_path = OUTPUT_DIR / "tables" / f"pad_before_sweep_{DATASET}.tsv"
results_path.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(results_path, sep='\t', index=False)
print(f"💾 Results saved to: {results_path}\n")

# Summary statistics
best_idx = results_df['rmse'].idxmin()
best_pad_before = results_df.loc[best_idx, 'pad_before']
best_rmse = results_df.loc[best_idx, 'rmse']

print(f"📈 Summary:")
print(f"   Best RMSE: {best_rmse:.6f} at pad-before={int(best_pad_before)}")
print(f"   Baseline:  {baseline_rmse:.6f}")
print(f"   Gap:       {best_rmse - baseline_rmse:+.6f}")
print(f"   Improvement: {(1 - best_rmse/baseline_rmse)*100:.2f}%")
