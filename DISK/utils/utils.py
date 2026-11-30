import matplotlib.pyplot as plt
import copy
import importlib.util
import os
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
import math
import logging
import torch
import time
import json
import pandas as pd
from pathlib import Path as PathlibPath
from types import SimpleNamespace
from omegaconf import OmegaConf
import h5py
from DISK.utils import training_perfs


def compute_present_timepoints_pct(mask_holes, seq_length):
    """
    Compute percentage of present (non-missing) timepoints per keypoint per sample.
    For each sample and each keypoint, computes what % of timepoints are present for that keypoint.
    Then averages across all keypoints.
    
    Args:
        mask_holes: Tensor or numpy array of shape (batch, time, keypoints) or (time, keypoints)
                   where 1 indicates missing/hole, 0 indicates present
        seq_length: int, total number of timepoints in sequence
    
    Returns:
        dict with keys:
            'mean_count': average number of present timepoints across all samples & keypoints
            'mean_pct': average percentage of present timepoints across all samples & keypoints (0-100)
            'std_count': standard deviation of counts
            'std_pct': standard deviation of percentages
            'min_count', 'max_count': min/max number of present timepoints
            'min_pct', 'max_pct': min/max percentage of present timepoints
            'per_sample_count': array of average counts per sample (averaged over keypoints)
            'per_sample_pct': array of average percentages per sample (averaged over keypoints)
    """
    # Convert to numpy if needed
    if isinstance(mask_holes, torch.Tensor):
        mask_holes = mask_holes.cpu().numpy()
    
    # Handle different input shapes
    if len(mask_holes.shape) == 3:  # (batch, time, keypoints)
        batch_size = mask_holes.shape[0]
        n_keypoints = mask_holes.shape[2]
        
        # For each sample: compute % present per keypoint, then average across keypoints
        avg_present_per_sample = []
        per_kp_present = np.zeros(n_keypoints)  # accumulate for each keypoint
        
        for i in range(batch_size):
            # mask_holes[i] has shape (time, keypoints)
            # For each keypoint, count how many timepoints are present (value == 0)
            present_per_kp = np.sum(mask_holes[i] == 0, axis=0)  # shape: (keypoints,)
            per_kp_present += present_per_kp
            # Average across all keypoints
            avg_present = np.mean(present_per_kp)
            avg_present_per_sample.append(avg_present)
    
    elif len(mask_holes.shape) == 2:  # (time, keypoints)
        # Single sample case
        n_keypoints = mask_holes.shape[1]
        present_per_kp = np.sum(mask_holes == 0, axis=0)  # shape: (keypoints,)
        per_kp_present = present_per_kp
        avg_present = np.mean(present_per_kp)
        avg_present_per_sample = [avg_present]
        batch_size = 1
    
    else:
        raise ValueError(f"mask_holes must be 2D or 3D, got shape {mask_holes.shape}")
    
    avg_present_per_sample = np.array(avg_present_per_sample)
    avg_pct_per_sample = (avg_present_per_sample / seq_length) * 100
    
    # Average per keypoint across all samples
    per_kp_present = per_kp_present / batch_size
    per_kp_pct = (per_kp_present / seq_length) * 100
    
    return {
        'mean_count': float(np.mean(avg_present_per_sample)),
        'mean_pct': float(np.mean(avg_pct_per_sample)),
        'std_count': float(np.std(avg_present_per_sample)),
        'std_pct': float(np.std(avg_pct_per_sample)),
        'min_count': float(np.min(avg_present_per_sample)),
        'max_count': float(np.max(avg_present_per_sample)),
        'min_pct': float(np.min(avg_pct_per_sample)),
        'max_pct': float(np.max(avg_pct_per_sample)),
        'per_sample_count': avg_present_per_sample,
        'per_sample_pct': avg_pct_per_sample,
        'per_keypoint_count': per_kp_present,
        'per_keypoint_pct': per_kp_pct
    }


def add_lr_background(ax, x, lr_vals, color='lightgray', linewidth=1.5, alpha=0.6):
    ax_r = ax.twinx()
    ax_r.plot(x, lr_vals, linewidth=linewidth, linestyle='--', color=color, alpha=alpha, zorder=1)
    ax_r.set_ylabel('Learning Rate', fontsize=9, color='gray')
    ax_r.tick_params(axis='y', labelcolor='gray')
    ax_r.grid(False)
    
    # --- Push twin axis to background and preserve Seaborn styling ---
    # 1. Bring the main axis to the front
    ax.set_zorder(ax_r.get_zorder() + 1)
    
    # 2. Transfer the background color (the Seaborn grey) from ax to ax_r
    ax_r.patch.set_visible(True)
    ax_r.set_facecolor(ax.get_facecolor())
    
    # 3. Make the main axis background transparent so ax_r shows through
    ax.patch.set_visible(False)
    
    return ax_r


def read_training_losses(path):
    """
    Read a training_losses.txt (space separated, no header) into a DataFrame.

    The file can hold rows of different widths: the per-keypoint columns follow the skeleton, so
    a file written across a resume from a model trained on another dataset carries both widths.
    Pandas infers the width from the first rows and raises on the wider ones, which used to kill
    the run at the plotting step after training had finished, so the width is measured here and
    the short rows are padded with NaN instead.
    """
    with open(path, 'r') as f:
        n_columns = max((len(line.rstrip('\n').split(' ')) for line in f), default=0)
    if n_columns == 0:
        return pd.DataFrame()
    return pd.read_csv(path, sep=' ', header=None, skipinitialspace=True, names=range(n_columns))


def tensorboard_smooth(values, weight=0.6):
    """
    TensorBoard's scalar "Smoothing" slider, reproduced value for value: an exponential moving
    average with the Adam-style bias correction, so the first points are not dragged towards 0.

        last_t     = weight * last_{t-1} + (1 - weight) * x_t      (last_0 = 0)
        smoothed_t = last_t / (1 - weight ** t)                    (t counts the finite points seen)

    Ported from the smoothing code in the TensorBoard 2.20 web bundle (the scalar card's Angular
    code; the older vz-line-chart `resmoothDataset` is the same computation). Its edge cases are
    kept as they are: the weight is clamped to [0, 1] (NaN counts as 0); a non-finite value comes
    out unchanged and does not advance the average; a series whose points all equal the first one
    comes out unchanged; weight == 1 skips the correction, so the output is 0.0 throughout.
    Smoothing runs over the points in the order given, not by step number.

    :param values: 1-D sequence of floats, in step order
    :param weight: the slider value in [0, 1]; TensorBoard's default is 0.6
    :return: np.ndarray of the same length
    """
    values = np.asarray(values, dtype=float)
    weight = 0.0 if not math.isfinite(weight) else min(max(weight, 0.0), 1.0)
    if len(values) == 0 or np.all(values == values[0]):
        return values.copy()
    smoothed = np.empty_like(values)
    last, n_seen = 0.0, 0
    for i, x in enumerate(values):
        if not math.isfinite(x):
            smoothed[i] = x
            continue
        last = last * weight + (1 - weight) * x
        n_seen += 1
        smoothed[i] = last / (1.0 if weight == 1 else 1 - weight ** n_seen)
    return smoothed


def loss_tag(cfg):
    """
    Name of the objective a run trains on -- 'l1', 'l2', 'quantile_<n>q_<lowest>-<highest>' (the
    pinball loss is averaged over the quantile levels, so its value depends on the grid), or
    'mu_sigma' (which replaces the configured loss.type with its own NLL-style loss) -- used to
    keep TensorBoard's loss tags of different objectives apart: their values are not on a common
    scale (pinball loss averaged over the quantile levels is ~5x smaller than L1 at the same RMSE,
    and a 9-level and a 21-level grid differ from each other too), so overlaying them on one chart
    is meaningless. RMSE is computed the same way for every loss and keeps a shared tag.
    """
    if cfg.training.get('mu_sigma'):
        return 'mu_sigma'
    loss_type = cfg.training.loss.type
    if loss_type == 'quantile':
        levels = list(cfg.training.loss.quantile_levels)
        return f'quantile_{len(levels)}q_{min(levels):g}-{max(levels):g}'
    return loss_type


def drop_unused_quantile_levels(cfg):
    """
    training.loss.quantile_levels only means something when training.loss.type == 'quantile'
    (the output head's width and the pinball loss are its only readers). For any other loss it is
    set to None, so the config a run logs and uses carries the levels only when they are the ones
    in use -- the yaml can keep a preferred grid without every l1 run appearing to have one.
    """
    loss_cfg = cfg.training.loss
    if loss_cfg.get('type') != 'quantile' and loss_cfg.get('quantile_levels') is not None:
        loss_cfg.quantile_levels = None


def plot_training(df, offset=10, print_every=1, plot_per_keypoint=False, keypoints=None):
    x = np.arange(df.shape[0]) * print_every
    
    BLUE   = '#1f77b4'  # train
    ORANGE = '#ff7f0e'  # val

    def plot_pair(axes, x, train_vals, val_vals, lr_vals, title_loss, title_rmse, offset):
        for ax, train, val, title in zip(axes,
                                          [train_vals[0], train_vals[1]],
                                          [val_vals[0],   val_vals[1]],
                                          [title_loss,    title_rmse]):
            if lr_vals is not None:
                add_lr_background(ax, x[offset:], lr_vals[offset:])
            ax.plot(x[offset:], train[offset:], '-', lw=1.0, label='train', color=BLUE,   zorder=2)
            ax.plot(x[offset:], val[offset:],   '-', lw=1.0, label='val',   color=ORANGE, zorder=2)
            ax.set_title(title, fontsize=12, fontweight='bold')
            ax.set_ylabel('Loss Value', fontsize=10)
            ax.legend(loc='best', fontsize=10)
            ax.grid(True, alpha=0.3)
            ax.set_axisbelow(True)

    lr_vals = df[4].values if df.shape[1] > 4 else None

    # --- Main figure ---
    fig, axes = plt.subplots(2, 1, sharex='all', figsize=(10, 8))
    plot_pair(axes, x,
              train_vals=[df[0].values, df[1].values],
              val_vals  =[df[2].values, df[3].values],
              lr_vals=lr_vals,
              title_loss='Loss', title_rmse='RMSE',
              offset=offset)
    axes[0].set_ylabel('Loss Value', fontsize=10)
    axes[1].set_ylabel('RMSE Value', fontsize=10)
    axes[1].set_xlabel('Epoch', fontsize=10)
    fig.tight_layout()

    # --- Per-keypoint figures ---
    figs_per_kp = []
    if plot_per_keypoint and df.shape[1] > 5:
        n_kp = (df.shape[1] - 5) // 4  # 4 columns per keypoint: loss_train, rmse_train, loss_eval, rmse_eval
        if keypoints:
            n_kp = min(n_kp, len(keypoints))

        for i in range(n_kp):
            loss_train_col = 5 + i
            rmse_train_col = 5 + n_kp + i
            loss_eval_col  = 5 + 2*n_kp + i
            rmse_eval_col  = 5 + 3*n_kp + i
            kp_name = keypoints[i] if keypoints and i < len(keypoints) else f'Keypoint {i}'

            fig_kp, axes_kp = plt.subplots(2, 1, sharex='all', figsize=(10, 8))
            plot_pair(axes_kp, x,
                      train_vals=[df[loss_train_col].values, df[rmse_train_col].values],
                      val_vals  =[df[loss_eval_col].values,  df[rmse_eval_col].values],
                      lr_vals=lr_vals,
                      title_loss=f'Loss - {kp_name}', title_rmse=f'RMSE - {kp_name}',
                      offset=offset)
            axes_kp[0].set_ylabel('Loss Value', fontsize=10)
            axes_kp[1].set_ylabel('RMSE Value', fontsize=10)
            axes_kp[1].set_xlabel('Epoch', fontsize=10)
            fig_kp.tight_layout()
            figs_per_kp.append(fig_kp)

    return fig, figs_per_kp

def plot_history(history, every):
    fig, axes = plt.subplots(2, 1, sharex='all')
    x_train = np.arange(len(history['loss']))
    x_val = np.arange(0, len(history['loss']), every)
    pl_train = axes[0].plot(x_train, history['loss'])
    pl_val = axes[0].plot(x_val, history['val_loss'])
    axes[0].set_title('Loss')
    axes[1].plot(x_train, history['accuracy'], c=pl_train[0].get_color())
    axes[1].plot(x_val, history['val_accuracy'], c=pl_val[0].get_color())
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epochs')

def save_checkpoint(model, epoch, optimizer, dict_, PATH, scheduler=None, cfg=None):
    # A LoRA run's model is a peft wrapper (network.lora.rank): save the adapters merged into a copy
    # of the base model instead, so the checkpoint is a plain model state dict that test/impute and
    # a later training.load can load like any other. The live model stays wrapped for training.
    if hasattr(model, 'merge_and_unload'):
        model_state_dict = copy.deepcopy(model).merge_and_unload().state_dict()
    else:
        model_state_dict = model.state_dict()
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model_state_dict,
        'optimizer_state_dict': optimizer.state_dict(),
    }
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    if cfg is not None:
        checkpoint['freeze_time_attn'] = getattr(cfg.network, 'freeze_time_attn', False)
        checkpoint['freeze_w0'] = getattr(cfg.network, 'freeze_w0', False)

    checkpoint.update(dict_)
    torch.save(checkpoint, PATH)

def widen_and_load_chronos_checkpoint(model, state_dict, old_divider, new_divider, has_mask):
    """
    Load a chronos_disk checkpoint trained with `old_divider` coordinate channels (e.g. a 2D
    dataset) into a freshly-constructed model built at `new_divider` channels (e.g. this run's
    dataset.group also needs a 3D dataset's width). in_proj/out_proj are the only layers whose
    shape depends on the channel count -- everything after them operates on the fixed d_model
    width, so widening is a purely local edit to those two layers. The new coordinate channel(s)
    stay at the fresh model's own random init; old channels get the checkpoint's trained weights
    copied in verbatim, so x/y keep their pretrained start while z learns from scratch.

    in_proj.bias is NOT divider-dependent (nn.Linear bias is (d_model,) regardless of input
    width), so it loads normally along with every other key -- only in_proj.weight (extra input
    columns) and out_proj.weight/out_proj.bias (extra output rows) need surgery.

    Column/row layout: in_proj's input is [coord_0, ..., coord_{divider-1}, (mask)] -- the mask
    column, if enabled, sits after all coordinate columns, so it shifts from index old_divider
    to index new_divider once the new coordinate column(s) are inserted before it. out_proj's
    output rows map 1:1 to coordinate channels with no mask row to shift.
    """
    sd = dict(state_dict)
    if 'in_proj.weight' not in sd:
        raise ValueError(
            "widen_and_load_chronos_checkpoint only widens the in_proj/out_proj pair; this checkpoint has "
            "none (a network.patch_size model, whose input_patch_embedding/output_patch_embedding layouts "
            "mix the coordinate channels with the patch and quantile axes). Train it at the target width."
        )
    in_w = sd.pop('in_proj.weight')
    out_w = sd.pop('out_proj.weight')
    out_b = sd.pop('out_proj.bias')

    # Every remaining key (attention blocks, time embedding, in_proj.bias, ...) is identical
    # shape regardless of divider, so it loads verbatim. strict=False only because in_proj.weight/
    # out_proj.weight/out_proj.bias were deliberately popped above, not to mask other mismatches.
    missing, unexpected = model.load_state_dict(sd, strict=False)
    still_missing = [k for k in missing if k not in ('in_proj.weight', 'out_proj.weight', 'out_proj.bias')]
    if still_missing or unexpected:
        raise RuntimeError(
            f"widen_and_load_chronos_checkpoint: unexpected state_dict mismatch beyond the "
            f"divider-dependent layers -- missing={still_missing}, unexpected={unexpected}"
        )

    with torch.no_grad():
        model.in_proj.weight[:, :old_divider] = in_w[:, :old_divider]
        if has_mask:
            model.in_proj.weight[:, new_divider] = in_w[:, old_divider]

        model.out_proj.weight[:old_divider, :] = out_w
        model.out_proj.bias[:old_divider] = out_b

    logging.info(
        f"Widened checkpoint from {old_divider} to {new_divider} coordinate channels: copied "
        f"trained weights for channels 0-{old_divider - 1}, left channels "
        f"{old_divider}-{new_divider - 1} at their random initialization."
    )


def match_location_datasets(model, state_dict):
    """The location embedding has one projection per training dataset (AlternSTTransformer.location_dataset).
    A model fine-tuned on other datasets than its checkpoint's has other ones: the checkpoint's are
    left out, and the model's own start from their mean, which is what the checkpoint's model uses for a
    dataset it does not know. Everything else loads strictly."""
    own = model.state_dict()
    matched = {k: v for k, v in state_dict.items() if not k.startswith('location_dataset.') or k in own}
    for kind in ('weight', 'bias'):
        known = [v for k, v in state_dict.items() if k.startswith('location_dataset.') and k.endswith('.' + kind)]
        for k, v in own.items():
            if k.startswith('location_dataset.') and k.endswith('.' + kind) and k not in matched:
                matched[k] = torch.stack(known).mean(0) if known else v
    return matched


def load_checkpoint(model, optimizer, PATH, device, scheduler=None, load_model_weights=True, cfg=None,
                     channel_widen=None):
    """
    :param channel_widen: optional (old_divider, new_divider, has_mask) -- when set, load the
        checkpoint's in_proj/out_proj into the matching channels of a model built wider than the
        checkpoint was trained at, instead of a strict (shape-mismatched) load. See
        widen_and_load_chronos_checkpoint.
    """
    data = torch.load(PATH, map_location=torch.device(device))

    if load_model_weights:
        state_dict = match_location_datasets(model, data['model_state_dict'])
        if channel_widen is not None:
            old_divider, new_divider, has_mask = channel_widen
            widen_and_load_chronos_checkpoint(model, state_dict, old_divider, new_divider, has_mask)
        else:
            model.load_state_dict(state_dict)
            logging.info(f"Loaded full model state dict from {PATH}.")

    if optimizer is not None:
        try:
            optimizer.load_state_dict(data['optimizer_state_dict'])
            if 'lr' in data:
                for param_group in optimizer.param_groups:
                    param_group['lr'] = data['lr']
        except ValueError as e:
            logging.warning(
                f"Optimizer state not restored (parameter group mismatch, "
                f"freeze config likely changed): {e}. Starting optimizer fresh."
            )

    if scheduler is not None and 'scheduler_state_dict' in data:
        try:
            scheduler.load_state_dict(data['scheduler_state_dict'])
            logging.info('Restored scheduler state')
        except Exception as e:
            logging.warning(f"Scheduler state not restored: {e}. Starting scheduler fresh.")

    for key in data.keys():
        if key in ['model_state_dict', 'optimizer_state_dict', 'scheduler_state_dict']:
            continue
        logging.info(f'Loading with {key} = {data[key]}')

    print_every = data.get('print_every', 1)
    epoch = data['epoch']

    return epoch, print_every

def apply_freeze(model, net_type):
    """Freeze the appropriate parameters based on model type."""
    if 'hierarchical' in net_type:
        for p in model.pk_encoder.parameters():
            p.requires_grad = False
    elif 'chronos_disk' in net_type:
        for block in model.blocks:
            for p in block.time_attn.parameters():
                p.requires_grad = False
    else:
        raise ValueError(f'[apply_freeze] freeze not supported for net_type={net_type}')
    log_param_stats(model, net_type)


def log_param_stats(model, net_type):
    """Log total, frozen, and trainable parameter counts."""
    total     = sum(p.numel() for p in model.parameters())
    frozen    = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable = total - frozen
    logging.info(
        f'[{net_type}] '
        f'total={total:,}  frozen={frozen:,}  trainable={trainable:,} '
        f'({trainable / total:.1%} trainable)'
    )

def asMinutes(s):
    if s >= 61 * 60:
        h = math.floor(s / 60 / 60)
        s -= h * 60 * 60
        m = math.floor(s / 60)
        s -= m * 60
        return '%dh %02dm %02ds' % (h, m, s)
    else:
        m = math.floor(s / 60)
        s -= m * 60
        return '%dm %02ds' % (m, s)


def timeSince(since, percent):
    now = time.time()
    # time since beginning:
    s = now - since
    # estimated time per percent:
    if percent != 0:
        es = s / percent
    else:
        es = 0
    # estimated remaining time:
    rs = es - s
    return '%s (- %s)' % (asMinutes(s), asMinutes(rs))


def read_constant_file(constant_file):
    """import constant file as a python file from its path"""
    spec = importlib.util.spec_from_file_location("module.name", constant_file)
    constants = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(constants)

    try:
        constants.NUM_FEATURES, constants.DIVIDER, constants.KEYPOINTS, constants.SEQ_LENGTH
    except NameError:
        print('constant file should have following keys: NUM_FEATURES, DIVIDER, KEYPOINTS, SEQ_LENGTH')
    constants.N_KEYPOINTS = len(constants.KEYPOINTS)
    logging.info(f"Loaded constants from {constant_file}: NUM_FEATURES={constants.NUM_FEATURES}, DIVIDER={constants.DIVIDER}, N_KEYPOINTS={constants.N_KEYPOINTS}, SEQ_LENGTH={constants.SEQ_LENGTH}")

    return constants

def read_constants_from_h5(h5_path):
    with h5py.File(h5_path, 'r') as h5f:
        attrs = dict(h5f.attrs)

    if 'KEYPOINTS' in attrs and isinstance(attrs['KEYPOINTS'], (bytes, str)):
        attrs['KEYPOINTS'] = json.loads(attrs['KEYPOINTS'])
    elif 'KEYPOINTS' in attrs:
        attrs['KEYPOINTS'] = json.loads(attrs['KEYPOINTS'].decode() if hasattr(attrs['KEYPOINTS'], 'decode') else attrs['KEYPOINTS'])

    return SimpleNamespace(**attrs)

def get_group_max_divider(basedir, dataset_group, get_data_paths):
    """
    Resolve every dataset name in dataset_group to its own constants and return the max
    DIVIDER across the group. Used at test/impute time to reconstruct the real channel width
    a chronos_disk checkpoint was trained with -- when its training dataset.group mixed
    datasets of different dimensionality (e.g. 2D + 3D), that width is the group's max
    DIVIDER, not any single dataset's own DIVIDER.

    :param get_data_paths: the (basedir, name) -> (data_dir, data_file, constant_file, ext)
        resolver already defined locally in main_fillmissing.py/test_fillmissing.py/
        impute_dataset.py -- passed in rather than imported to avoid a circular import.
    """
    dividers = []
    for name in dataset_group:
        _, data_file, constant_file, ext = get_data_paths(basedir, name)
        if os.path.exists(constant_file):
            ds_constants = read_constant_file(constant_file)
        elif ext == 'h5' and os.path.exists(data_file):
            ds_constants = read_constants_from_h5(data_file)
        else:
            raise ValueError(f'Neither constants.py nor dataset found for {name}')
        dividers.append(ds_constants.DIVIDER)
    return max(dividers)

def find_checkpoint_file(load_dir):
    """
    Return the model_epoch* checkpoint inside load_dir (the file training resumes from), or
    None if the directory holds none. Kept in one place so every caller that inspects a
    checkpoint looks at the same file the weights are actually loaded from.
    """
    if not os.path.isdir(load_dir):
        return None
    for item in sorted(os.listdir(load_dir)):
        if item.startswith('model_epoch') and not item.endswith('txt'):
            return os.path.join(load_dir, item)
    return None

def get_checkpoint_model_divider(model_path, device='cpu'):
    """
    Return the coordinate-channel width a chronos_disk checkpoint was trained with, read
    straight from its weights: out_proj maps d_model -> that width -- EXCEPT in quantile mode,
    where out_proj maps d_model -> output_size * n_quantiles (see AlternSTTransformer), so
    out_proj.weight.shape[0] alone is n_quantiles times too wide. n_quantiles can't be recovered
    from the weights (many (divider, n_quantiles) pairs give the same product), so for a
    quantile checkpoint this also reads training.loss.quantile_levels off THAT CHECKPOINT'S OWN
    saved .hydra/config.yaml (not whatever config a caller may have in scope, e.g. a new run's
    config while resuming/fine-tuning -- may not describe this exact checkpoint) and divides it
    back out.

    The weights are otherwise authoritative where the training config is not. A model fine-tuned
    from a 3D group onto a 2D dataset keeps the wider width its weights were built with, while
    its own config.yaml lists only the 2D dataset -- so rebuilding it from the config's group max
    DIVIDER would give the wrong width. Returns None when the checkpoint has no out_proj (not
    a chronos_disk model, or a network.patch_size one, whose output_patch_embedding folds the
    width into the patch and quantile axes -- callers then use the training group's max DIVIDER)
    or cannot be read.
    """
    try:
        data = torch.load(model_path, map_location=torch.device(device))
    except Exception as e:
        logging.warning(f'Could not read the channel width from checkpoint {model_path}: {e}')
        return None
    state_dict = data.get('model_state_dict', data) if isinstance(data, dict) else None
    if not isinstance(state_dict, dict) or 'out_proj.weight' not in state_dict:
        return None
    width = int(state_dict['out_proj.weight'].shape[0])

    cfg_path = os.path.join(os.path.dirname(model_path), '.hydra', 'config.yaml')
    if not os.path.exists(cfg_path):
        return width
    try:
        cfg = OmegaConf.load(cfg_path)
        loss_cfg = cfg.training.loss
        quantile_levels = loss_cfg.get('quantile_levels', None) if loss_cfg.get('type') == 'quantile' else None
    except Exception as e:
        logging.warning(f'Could not read {cfg_path} to check for quantile mode: {e}. '
                        f'Returning out_proj\'s raw width ({width}), which is wrong if this '
                        f'checkpoint is in quantile mode.')
        return width
    if not quantile_levels:
        return width

    n_quantiles = len(quantile_levels)
    if width % n_quantiles != 0:
        logging.warning(f'{model_path}: out_proj width {width} is not evenly divisible by its '
                        f'{n_quantiles} quantile levels ({cfg_path}) -- cannot reliably recover '
                        f'the coordinate divider. Returning the raw (wrong) width {width}.')
        return width
    return width // n_quantiles

def load_proba_from_h5(h5_path: str, config_name: str = 'skeleton_00'):
    """
    Reads 'proba_missing' and 'proba_missing_length' from HDF5 metadata 
    and returns them as pandas DataFrames.
    """
    with h5py.File(h5_path, 'r') as h5f:
        if 'metadata' not in h5f or config_name not in h5f['metadata']:
            raise KeyError(f"Metadata group '{config_name}' not found in {h5_path}")
        
        cfg_meta = h5f['metadata'][config_name]
        
        # Load proba_missing
        proba_ds = cfg_meta['proba_missing'][:]
        proba_df = pd.DataFrame({
            'keypoint': [p[0].decode('utf-8') if isinstance(p[0], bytes) else p[0] for p in proba_ds],
            'proba': [float(p[1]) for p in proba_ds]
        })
        
        # Load proba_missing_length
        length_ds = cfg_meta['proba_missing_length'][:]
        length_proba_df = pd.DataFrame({
            'keypoint': [p[0].decode('utf-8') if isinstance(p[0], bytes) else p[0] for p in length_ds],
            'length': [int(p[1]) for p in length_ds],
            'proba': [float(p[2]) for p in length_ds]
        })
        
        return proba_df, length_proba_df

def plot_save(plot_fct, save_bool=True, title='', only_png=False, outputdir=''):
    # bbox_inches='tight': the saved image grows to hold anything drawn outside the axes (a legend
    # placed under the figure, long tick labels) instead of cropping it at the figure edge.
    # Use seaborn style if available, otherwise use default
    style_name = 'seaborn' if 'seaborn' in plt.style.available else 'seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default'
    
    with plt.style.context(style_name):
        plot_fct()
        if save_bool:
            if only_png:
                plt.savefig(os.path.join(outputdir, title + '_dark.png'), transparent=True, bbox_inches='tight')
            else:
                plt.savefig(os.path.join(outputdir, title + '.svg'), transparent=True, bbox_inches='tight')
            plt.close()
    with plt.style.context(style_name):
        plot_fct()
        if save_bool:
            plt.savefig(os.path.join(outputdir, title + '.png'), bbox_inches='tight')
            plt.close()


def compute_interp(data_with_holes_np, mask_holes_np, keypoints, n_dim, kind='linear'):
    """Fill every hole of each keypoint from that keypoint's observed frames, the no-training baselines.
    kind='linear': a straight line from the frame just before the gap to the frame just after it;
    kind='cubic': a cubic spline (scipy CubicSpline) through all of the keypoint's observed frames in
    the window -- it can overshoot far across a long gap; kind='pchip': a shape-preserving cubic
    (scipy PchipInterpolator) through the same frames, which never overshoots its neighbouring
    observed values. A hole touching the first or last frame has no anchor on one side and is left as is."""
    interp_data = np.copy(data_with_holes_np[..., :n_dim])
    for i_sample, (sample, mask_sample) in enumerate(zip(data_with_holes_np, mask_holes_np)):
        out = find_holes(mask_sample, keypoints, indep=True)
        mask_2d = mask_sample[..., 0] if mask_sample.ndim == 3 else mask_sample  # (time, keypoints), 1 = hole
        splines = {}
        for start, length, kpname in out:
            k = keypoints.index(kpname)
            if start == 0 or start + length >= len(sample):
                print(f'[WARNING] cannot compute interpolation on the segment [{start}, {start + length}]')
                continue
            frames = np.arange(start, start + length)
            if kind == 'linear':
                # length + 2 points from anchor to anchor, the anchors themselves dropped
                interp_data[i_sample, frames, k] = np.linspace(sample[start - 1, k, :n_dim],
                                                               sample[start + length, k, :n_dim], length + 2)[1:-1]
            elif kind in ('cubic', 'pchip'):
                if k not in splines:
                    observed = np.flatnonzero(mask_2d[:, k] == 0)
                    spline = CubicSpline if kind == 'cubic' else PchipInterpolator
                    splines[k] = spline(observed, sample[observed, k, :n_dim], axis=0)
                interp_data[i_sample, frames, k] = splines[k](frames)
            else:
                raise ValueError(f"compute_interp: kind must be 'linear', 'cubic' or 'pchip', got {kind!r}")
    return interp_data


def find_holes(mask, keypoints, target_val=1, indep=True):
    # Ensure module matches data type
    if isinstance(mask, np.ndarray):
        module_ = np
    else:
        module_ = torch
        
    # Force mask to be strictly 2D: (time, num_keypoints)
    if mask.ndim == 3:
        mask = mask[..., 0]
    elif mask.ndim == 1:
        mask = mask.view(-1, 1)

    num_kps = min(mask.shape[1], len(keypoints))
    out = []

    if indep:
        for i_kp in range(num_kps):
            start = 0
            mask_kp = mask[:, i_kp]  # Guaranteed 1D slice!
            while start < mask_kp.shape[0]:
                is_target = (mask_kp[start:] == target_val)
                if not module_.any(is_target):
                    break
                
                # Use .item() safely on 1D tensor to get scalar index
                index_start_nan = module_.where(is_target)[0][0].item() if module_ == torch else np.where(is_target)[0][0]
                
                is_not_target = ~(mask_kp[start + index_start_nan:] == target_val)
                if module_.any(is_not_target):
                    length_nan = module_.where(is_not_target)[0][0].item() if module_ == torch else np.where(is_not_target)[0][0]
                else:
                    length_nan = mask_kp.shape[0] - (start + index_start_nan)
                
                # Infinite loop failsafe
                if length_nan == 0:
                    length_nan = 1 
                    
                kp_name = keypoints[i_kp] if i_kp < len(keypoints) else f'kp_{i_kp}'
                out.append((start + index_start_nan, length_nan, kp_name))
                start = start + index_start_nan + length_nan
    else:
        # sets of keypoints
        mask_np = mask.cpu().numpy() if module_ == torch else mask
            
        times, kp_idx = np.where(mask_np == target_val)
        kp_per_time = [''] * mask_np.shape[0]
        set_kp = []
        for t in np.unique(times):
            tmp = ' '.join(np.sort([keypoints[v] if v < len(keypoints) else f'kp_{v}' for v in kp_idx[times == t]]))
            kp_per_time[t] = tmp
            set_kp.append(tmp)
        sets = np.unique(set_kp)
        kp_per_time = np.array(kp_per_time)
        
        for i_set in range(len(sets)):
            start = 0
            while start < mask_np.shape[0]:
                is_target = (kp_per_time[start:] == sets[i_set])
                if not np.any(is_target):
                    break
                index_start_nan = np.where(is_target)[0][0]
                
                is_not_target = ~(kp_per_time[start + index_start_nan:] == sets[i_set])
                if np.any(is_not_target):
                    length_nan = np.where(is_not_target)[0][0]
                else:
                    length_nan = mask_np.shape[0] - (start + index_start_nan)
                    
                if length_nan == 0:
                    length_nan = 1
                    
                out.append((start + index_start_nan, length_nan, sets[i_set]))
                start = start + index_start_nan + length_nan

    return out

def plot_distinct_missing_keypoints(df, dataset_constants, outputdir, initial=True, 
                                    no_original_missing=False, split_name='train', 
                                    dataset_type='', suffix=''):
    """
    Plot histogram of distinct missing keypoints per sequence - original vs fake.
    
    Args:
        df: DataFrame with columns ['original', 'keypoint', 'index_sample']
        dataset_constants: constants with KEYPOINTS list
        outputdir: directory to save plot
        initial: bool, if True only plot original, if False plot both original and fake
        no_original_missing: bool, if True use uniform distribution for original
        split_name: str, dataset split name (e.g., 'train', 'val')
        dataset_type: str, additional dataset type suffix for plot title
        suffix: str, file suffix for saved plots
    """
    original_mask = df['original']
    
    n_missing_kp_original = df.loc[original_mask & (df['keypoint'] != 'non_missing'), :].groupby('index_sample')['keypoint'].nunique()

    if not initial:
        n_missing_kp_fake = df.loc[~original_mask & (df['keypoint'] != 'non_missing'), :].groupby('index_sample')['keypoint'].nunique()
    
    # Define bins: 0 to max_keypoints
    max_keypoints = len(dataset_constants.KEYPOINTS)
    bins = np.arange(0, max_keypoints + 2) - 0.5
    bin_centers = (bins[1:] + bins[:-1]) / 2
    
    # Calculate histograms
    hist_original, _ = np.histogram(n_missing_kp_original.values, bins=bins, density=True)
    if not initial:
        hist_fake, _ = np.histogram(n_missing_kp_fake.values, bins=bins, density=True)
    else:
        hist_fake = None
    
    # Create bar plot with side-by-side bars
    fig, ax = plt.subplots(figsize=(12, 5))
    
    x = np.arange(len(bin_centers))
    width = 0.35
    
    if not no_original_missing:
        ax.bar(x - width/2, hist_original, width, label='original', alpha=0.7, color='cornflowerblue')
    else:
        # Uniform distribution if no original missing
        ax.bar(x - width/2, [1 / len(hist_original)] * len(hist_original), width, label='original', alpha=0.7, color='cornflowerblue')
    
    if not initial and hist_fake is not None:
        ax.bar(x + width/2, hist_fake, width, label='fake', alpha=0.7, color='seagreen')
    
    ax.set_xlabel('Number of Missing Keypoints per Sequence')
    ax.set_ylabel('Probability Density')
    ax.set_title(f'Distribution of Missing Keypoints per Sequence ({split_name}{dataset_type})')
    ax.set_xticks(x)
    ax.set_xticklabels(bin_centers.astype(int))
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(outputdir, f'hist_n_missing{suffix}.png'))
    plt.close()


def compare_model_training(checkpoint_paths, model_names=None, outputdir='', offset=10, 
                          plot_per_keypoint=False, keypoints=None, print_every=1, suffix=''):
    """
    Compare training metrics (loss and RMSE) across multiple models.
    When multiple models: creates separate plots for each metric, all showing all models.
    When single model: creates training plots with metric data (labels adjusted to not say "comparison").
    Optionally creates per-keypoint comparison figures.
    
    Parameters:
    -----------
    checkpoint_paths : list
        List of checkpoint paths (one per model)
    model_names : list, optional
        Names of models for legend. If None, extracted from checkpoint paths.
    outputdir : str
        Directory to save plots
    offset : int
        Skip first N epochs in plot
    plot_per_keypoint : bool, default False
        If True, create per-keypoint plots
    keypoints : list, optional
        Keypoint names for per-keypoint plots. If None, auto-labeled as "Keypoint 0", etc.
    print_every : int, default 1
        Epoch interval for printing (for x-axis scaling)
    suffix : str, default ''
        Suffix to append to filenames (e.g., '_dark' for dark mode plots)
    """
    logging.info(f"compare_model_training called with {len(checkpoint_paths)} checkpoints, outputdir={outputdir}, suffix={suffix}")
    COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # Check if we're comparing multiple models or just displaying a single model
    is_comparison = len(checkpoint_paths) > 1
    
    # Extract model names from paths if not provided
    if model_names is None:
        model_names = [os.path.basename(cp).split('_')[0] for cp in checkpoint_paths]
    
    # Load training data
    all_data = {}
    
    for i, checkpoint in enumerate(checkpoint_paths):
        training_file = os.path.join(checkpoint, 'training_losses.txt')
        logging.info(f"Looking for training file: {training_file}")
        if os.path.exists(training_file) and os.path.getsize(training_file) > 0:
            try:
                # File is space-separated with no headers
                df = read_training_losses(training_file)
                all_data[model_names[i]] = df
                logging.info(f"Loaded training data for {model_names[i]}: {df.shape}")
            except Exception as e:
                logging.warning(f"Could not load {training_file}: {e}")
        else:
            logging.warning(f"Training file not found or empty: {training_file}")
    
    if not all_data:
        logging.warning("No training data found for comparison")
        return None
    
    logging.info(f"Loaded data for {len(all_data)} models: {list(all_data.keys())}")
    
    # Determine metric columns (file format: loss_train, rmse_train, loss_eval, rmse_eval, lr, loss_per_kp_train, rmse_per_kp_train, loss_per_kp_eval, rmse_per_kp_eval)
    sample_df = list(all_data.values())[0]
    # Columns: 0=loss_train, 1=rmse_train, 2=loss_eval, 3=rmse_eval, 4=lr, 5+=per-keypoint metrics
    
    # Create comparison plots
    figs = []
    max_len = max(len(df) for df in all_data.values())
    
    # Dynamically adjust offset based on data length (same as in main_fillmissing.py)
    actual_offset = offset if max_len >= 100 else 0
    if actual_offset != offset:
        logging.info(f"Adjusted offset from {offset} to {actual_offset} (data length: {max_len})")
    
    x = np.arange(max_len) * print_every
    
    # Get LR from first model
    first_df = list(all_data.values())[0]
    lr_vals = first_df.iloc[:, 4].values if first_df.shape[1] > 4 else None
    
    # Choose LR color based on style (dark=light color, light=dark color)
    lr_color = 'lightgray' if suffix == '_dark' else '#555555'
    
    # 4 separate plots: train_loss, val_loss, train_rmse, val_rmse
    plots_config = [
        ('Training Loss', [0]),  # column 0
        ('Validation Loss', [2]),  # column 2
        ('Training RMSE', [1]),  # column 1
        ('Validation RMSE', [3]),  # column 3
    ]
    
    for title, col_list in plots_config:
        logging.info(f"Creating plot: {title}")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Add LR background (ensure x and lr_vals have same length)
        if lr_vals is not None:
            lr_start = actual_offset
            lr_end = min(len(lr_vals), len(x))
            if lr_end > lr_start:
                add_lr_background(ax, x[lr_start:lr_end], lr_vals[lr_start:lr_end], color=lr_color)
        
        # Plot all models for this metric
        for idx, (model_name, df) in enumerate(all_data.items()):
            values = df.iloc[:, col_list[0]].values
            if len(values) > actual_offset:
                ax.plot(x[actual_offset:len(values)], values[actual_offset:], 
                       linewidth=1.0, 
                       label=model_name, color=COLORS[idx % len(COLORS)], zorder=2)
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_ylabel('Loss Value', fontsize=10)
        ax.set_xlabel('Epoch', fontsize=10)
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
        fig.tight_layout()
        
        # Save plot
        if outputdir:
            filename = title.lower().replace(' ', '_')
            prefix = 'comparison_' if is_comparison else ''
            svg_path = os.path.join(outputdir, f'{prefix}{filename}{suffix}.svg')
            if suffix == '_dark':
                fig.savefig(svg_path, transparent=True)
            else:
                fig.savefig(svg_path)
            logging.info(f"Saved plot: {svg_path}")
        
        figs.append(fig)
        plt.close(fig)
    
    # --- Per-keypoint comparison plots ---
    if plot_per_keypoint and sample_df.shape[1] > 5:
        n_kp = (sample_df.shape[1] - 5) // 4  # 4 columns per keypoint
        if keypoints:
            n_kp = min(n_kp, len(keypoints))
        
        for i in range(n_kp):
            loss_train_col = 5 + i
            rmse_train_col = 5 + n_kp + i
            loss_eval_col = 5 + 2 * n_kp + i
            rmse_eval_col = 5 + 3 * n_kp + i
            kp_name = keypoints[i] if keypoints and i < len(keypoints) else f'Keypoint {i}'
            
            # 4 plots for this keypoint: train_loss, val_loss, train_rmse, val_rmse
            kp_plots_config = [
                ('Training Loss', loss_train_col),
                ('Validation Loss', loss_eval_col),
                ('Training RMSE', rmse_train_col),
                ('Validation RMSE', rmse_eval_col),
            ]
            
            for metric_title, col_idx in kp_plots_config:
                logging.info(f"Creating per-keypoint plot: {metric_title} — {kp_name}")
                fig, ax = plt.subplots(figsize=(10, 6))
                
                # Add LR background (ensure x and lr_vals have same length)
                if lr_vals is not None:
                    lr_start = actual_offset
                    lr_end = min(len(lr_vals), len(x))
                    if lr_end > lr_start:
                        add_lr_background(ax, x[lr_start:lr_end], lr_vals[lr_start:lr_end], color=lr_color)
                
                # Plot all models for this metric
                for idx, (model_name, df) in enumerate(all_data.items()):
                    if col_idx < len(df.columns):
                        values = df.iloc[:, col_idx].values
                        if len(values) > actual_offset:
                            ax.plot(x[actual_offset:len(values)], values[actual_offset:],
                                   linewidth=1.0,
                                   label=model_name, color=COLORS[idx % len(COLORS)], zorder=2)
                
                ax.set_title(f'{metric_title} - {kp_name}', fontsize=12, fontweight='bold')
                ax.set_ylabel('Loss Value', fontsize=10)
                ax.set_xlabel('Epoch', fontsize=10)
                ax.legend(loc='best', fontsize=10)
                ax.grid(True, alpha=0.3)
                ax.set_axisbelow(True)
                fig.tight_layout()
                
                # Save plot
                if outputdir:
                    filename = metric_title.lower().replace(' ', '_')
                    prefix = 'comparison_' if is_comparison else ''
                    svg_path = os.path.join(outputdir, f'{prefix}per_kp_{kp_name}_{filename}{suffix}.svg')
                    if suffix == '_dark':
                        fig.savefig(svg_path, transparent=True)
                    else:
                        fig.savefig(svg_path)
                    logging.info(f"Saved per-keypoint plot: {svg_path}")
                
                figs.append(fig)
                plt.close(fig)
    
    logging.info(f"compare_model_training completed: created {len(figs)} plots in {outputdir}")
    return figs


def create_model_ranking(mean_metrics_df, checkpoint_paths, metric='RMSE', ascending=None, results_dir=None, keypoint_metrics=None):
    """
    Create a ranking of models with parameter counts, training cost and performance weights.

    Parameters:
    -----------
    mean_metrics_df : pd.DataFrame
        DataFrame with mean metrics (has columns: method, method_param, PCK@0.01, RMSE, MPJPE, repeat --
        one row per (method_param, repeat), as written by test_fillmissing.py's n_repeat loop).
    checkpoint_paths : list
        List of checkpoint paths (from config.evaluate.checkpoints)
    metric : str, default 'RMSE'
        Metric to rank by: 'PCK@0.01', 'RMSE', or 'MPJPE'. Also the metric the paired per-repeat
        difference (below) is computed on.
    ascending : bool, optional
        If None, auto-determines: True for PCK@0.01 (higher is better), False for RMSE/MPJPE (lower is better)
    results_dir : str, optional
        Path to results directory to load per-keypoint metrics from total_metrics_repeat files
    keypoint_metrics : list, optional
        Which per-keypoint metrics to include (e.g., ['RMSE'], ['RMSE', 'MPJPE']). If None, no keypoint columns added.

    Returns:
    --------
    pd.DataFrame
        Ranking dataframe with model, PCK@0.01, RMSE, MPJPE, param_count, W0, W1 (hierarchical_disk
        only), total_training_flops, best_epoch, early_stopping_enabled, <metric>_diff_vs_best_mean/std/n
        (paired per-repeat difference against the top-ranked model), plus optional per-keypoint columns.
    """
    # Auto-determine ascending based on metric
    if ascending is None:
        ascending = (metric != 'PCK@0.01')  # PCK: higher is better (sort desc), RMSE/MPJPE: lower is better (sort asc)

    # Group by method_param (full model name with checkpoint IDs) instead of method (just network type)
    ranking_data = []

    for model_name in mean_metrics_df['method_param'].unique():
        subset = mean_metrics_df[mean_metrics_df['method_param'] == model_name]

        # Get mean values for all three metrics
        pck_val = subset['PCK@0.01'].mean()
        rmse_val = subset['RMSE'].mean()
        mpjpe_val = subset['MPJPE'].mean()

        # Find corresponding checkpoint and load model_params / training_perfs / training config
        params_w0 = np.nan
        params_w1 = np.nan
        param_count = 0
        total_training_flops = np.nan
        best_epoch = np.nan
        early_stopping_enabled = np.nan  # NaN, not False, when the checkpoint's own config can't be read
        for checkpoint in checkpoint_paths:
            checkpoint_name = os.path.basename(checkpoint)
            # Extract checkpoint ID from model_name (it's at the end after the last underscore separating config from checkpoint)
            # model_name format: type-hierarchical_disk_mu_sigma-False_hierarchical_disk_8_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs
            # checkpoint_name format: hierarchical_disk_8_INH2B_FL2_60_stride30_300Hz_to_60Hz_like_in_paper_1500_epochs
            if checkpoint_name.lower() in model_name.lower():
                model_params_path = os.path.join(checkpoint, 'model_params.json')
                if os.path.exists(model_params_path):
                    with open(model_params_path, 'r') as f:
                        model_params = json.load(f)
                    params_w0 = model_params.get('Params_W0', np.nan)
                    params_w1 = model_params.get('Params_W1', np.nan)
                    param_count = model_params.get('Params_Total', 0)

                # train_perfs.json: same directory, holds the training cost (FLOPs) and the epoch
                # its kept model_epoch* checkpoint was saved at (the one test_fillmissing.py loads --
                # every improvement replaces the previous model_epoch* file, so this is always the
                # epoch actually being scored, whether or not early stopping ended the run).
                # For a transfer run: its whole training (pre-training included), epochs numbered
                # from scratch like its checkpoint files.
                perfs = training_perfs.read(checkpoint)
                if perfs is not None:
                    perfs = training_perfs.total_training(perfs)
                    total_training_flops = perfs.get('total_training_flops', np.nan)
                    best_epoch = perfs.get('best_epoch', np.nan)

                # The checkpoint's own training config: whether ITS run had early stopping on, not
                # whether this test run does -- tells you if "best_epoch" was picked by early
                # stopping firing, or is just wherever a run capped at training.epochs landed.
                config_path = os.path.join(checkpoint, '.hydra', 'config.yaml')
                if os.path.exists(config_path):
                    try:
                        train_cfg = OmegaConf.load(config_path)
                        early_stopping_enabled = bool(train_cfg.training.early_stopping.enabled)
                    except Exception:
                        pass
                break

        ranking_data.append({
            'model': model_name,
            'PCK@0.01': pck_val,
            'RMSE': rmse_val,
            'MPJPE': mpjpe_val,
            'param_count': param_count,
            'Params_W0': params_w0,
            'Params_W1': params_w1,
            'total_training_flops': total_training_flops,
            'best_epoch': best_epoch,
            'early_stopping_enabled': early_stopping_enabled,
        })

    df_ranking = pd.DataFrame(ranking_data)

    # Load per-keypoint metrics if requested
    if keypoint_metrics and results_dir is not None:
        # Written by test_fillmissing.py as tab-separated .tsv (total_rmse.to_csv(..., sep='\t')),
        # not .csv -- glob and read must match, or this silently finds/parses nothing.
        total_metrics_files = sorted(PathlibPath(results_dir).glob('total_metrics_repeat-*.tsv'))

        if total_metrics_files:
            for metric_col in keypoint_metrics:
                # Aggregate per-keypoint metrics across all repeats
                all_kp_metrics = []
                for metrics_file in total_metrics_files:
                    df_total = pd.read_csv(metrics_file, sep='\t')
                    # Group by method_param (not method) to keep individual checkpoint IDs
                    kp_metrics = df_total.groupby(['method_param', 'keypoint'])[metric_col].mean().reset_index()
                    all_kp_metrics.append(kp_metrics)

                if all_kp_metrics:
                    # Concatenate all repeats and average
                    df_all_kp = pd.concat(all_kp_metrics)
                    # Filter out 'all' keypoint (it's redundant with main metric)
                    df_all_kp = df_all_kp[df_all_kp['keypoint'] != 'all']
                    df_kp_avg = df_all_kp.groupby(['method_param', 'keypoint'])[metric_col].mean().reset_index()

                    # Pivot so each keypoint is a column
                    df_kp_pivot = df_kp_avg.pivot(index='method_param', columns='keypoint', values=metric_col)
                    df_kp_pivot = df_kp_pivot.reset_index()

                    # Rename columns to include metric name
                    kp_columns = [col for col in df_kp_pivot.columns if col != 'method_param']
                    df_kp_pivot = df_kp_pivot.rename(columns={kp: f'{kp}_{metric_col}' for kp in kp_columns})

                    # Merge with ranking on model/method_param
                    df_ranking = df_ranking.merge(df_kp_pivot, left_on='model', right_on='method_param', how='left')
                    # Drop duplicate method_param column
                    if 'method_param' in df_ranking.columns:
                        df_ranking = df_ranking.drop('method_param', axis=1)

    # Sort by chosen metric
    df_ranking = df_ranking.sort_values(metric, ascending=ascending).reset_index(drop=True)

    # Paired per-repeat difference against the top-ranked model: mean_metrics_df has one row per
    # (method_param, repeat), and every model in one evaluate.checkpoints=[...] call is scored on
    # the same holes per repeat (see feed_data.transforms.add_missing.seed's docstring), so pairing
    # on 'repeat' isolates the model-to-model gap from repeat-to-repeat hole-sampling noise -- the
    # thing a plain mean-of-repeats (above) can't tell you apart from. n is the number of repeats
    # both models share (== n_repeat when every model ran the same repeats).
    # Absolute diff, in the metric's own units, is what the std needs to be read against (is a
    # std of 0.001 small? only answerable in RMSE units). The _pct columns are the same paired
    # comparison expressed as % of the best model's value -- more readable for RMSE/MPJPE, and
    # what lets a gap be compared across datasets/metrics with different native scales. For
    # PCK@0.01 (itself already a 0-1 fraction), read _pct as "% relative change in PCK", not
    # percentage points -- the absolute diff column is the percentage-point version of that one.
    diff_mean_col, diff_std_col, diff_n_col = f'{metric}_diff_vs_best_mean', f'{metric}_diff_vs_best_std', f'{metric}_diff_vs_best_n'
    diff_pct_mean_col, diff_pct_std_col = f'{metric}_diff_vs_best_pct_mean', f'{metric}_diff_vs_best_pct_std'
    if len(df_ranking) > 1 and 'repeat' in mean_metrics_df.columns and metric in mean_metrics_df.columns:
        best_model = df_ranking.loc[0, 'model']
        per_repeat = mean_metrics_df.pivot_table(index='repeat', columns='method_param', values=metric, aggfunc='mean')
        diffs_mean, diffs_std, diffs_n, diffs_pct_mean, diffs_pct_std = [], [], [], [], []
        for model_name in df_ranking['model']:
            if model_name == best_model or model_name not in per_repeat.columns or best_model not in per_repeat.columns:
                is_best = model_name == best_model
                diffs_mean.append(0.0 if is_best else np.nan)
                diffs_std.append(0.0 if is_best else np.nan)
                diffs_pct_mean.append(0.0 if is_best else np.nan)
                diffs_pct_std.append(0.0 if is_best else np.nan)
                diffs_n.append(per_repeat[model_name].notna().sum() if model_name in per_repeat.columns else 0)
            else:
                best_per_repeat = per_repeat[best_model]
                paired = (per_repeat[model_name] - best_per_repeat).dropna()
                # % per repeat against THAT repeat's best-model value, not the mean best value --
                # keeps every repeat's pct term paired to its own denominator before averaging.
                paired_pct = (100 * paired / best_per_repeat.reindex(paired.index)).replace([np.inf, -np.inf], np.nan).dropna()
                diffs_mean.append(paired.mean() if len(paired) else np.nan)
                diffs_std.append(paired.std(ddof=1) if len(paired) > 1 else 0.0 if len(paired) == 1 else np.nan)
                diffs_pct_mean.append(paired_pct.mean() if len(paired_pct) else np.nan)
                diffs_pct_std.append(paired_pct.std(ddof=1) if len(paired_pct) > 1 else 0.0 if len(paired_pct) == 1 else np.nan)
                diffs_n.append(len(paired))
        df_ranking[diff_mean_col] = diffs_mean
        df_ranking[diff_std_col] = diffs_std
        df_ranking[diff_n_col] = diffs_n
        df_ranking[diff_pct_mean_col] = diffs_pct_mean
        df_ranking[diff_pct_std_col] = diffs_pct_std

    # Round metrics to 3 decimal places (1 for the _pct columns -- they're already on a 0-100ish
    # scale, 3 decimals there would be false precision). Per-keypoint columns too -- they're
    # merged in above with full float precision and were never rounded.
    per_kp_cols = [c for c in df_ranking.columns if c.endswith(('_RMSE', '_MPJPE', '_PCK@0.01'))]
    for col in ['PCK@0.01', 'RMSE', 'MPJPE', diff_mean_col, diff_std_col] + per_kp_cols:
        if col in df_ranking.columns:
            try:
                df_ranking[col] = pd.to_numeric(df_ranking[col], errors='coerce').round(3)
            except:
                pass  # Skip if conversion fails
    for col in [diff_pct_mean_col, diff_pct_std_col]:
        if col in df_ranking.columns:
            try:
                df_ranking[col] = pd.to_numeric(df_ranking[col], errors='coerce').round(1)
            except:
                pass

    # Same 3-decimal rule, in scientific notation (the values span orders of magnitude, e.g.
    # 5.5e16 vs 3.2e17 -- rounding to 3 decimal PLACES the normal way would print 16 digits before
    # the decimal point and mean nothing). NaN (linear_interp has no training FLOPs) stays NaN, not
    # the string 'nan'.
    if 'total_training_flops' in df_ranking.columns:
        df_ranking['total_training_flops'] = df_ranking['total_training_flops'].apply(
            lambda v: f'{v:.3e}' if pd.notna(v) else v)

    # Reorder columns: model, metrics, paired diff (absolute then %), training cost, param counts
    # (if hierarchical_disk present), then keypoint metrics
    cols = ['model', 'PCK@0.01', 'RMSE', 'MPJPE', diff_mean_col, diff_std_col, diff_pct_mean_col, diff_pct_std_col, diff_n_col,
            'param_count', 'total_training_flops', 'best_epoch', 'early_stopping_enabled']

    # Check if hierarchical_disk is in the checkpoint paths
    has_hierarchical = any('hierarchical_disk' in str(cp).lower() for cp in checkpoint_paths)
    if has_hierarchical:
        cols.extend(['Params_W0', 'Params_W1'])

    # Add keypoint columns (sorted)
    kp_cols = [c for c in df_ranking.columns if c.endswith(('_RMSE', '_MPJPE', '_PCK@0.01'))]
    cols.extend(sorted(kp_cols))
    # Keep only existing columns
    cols = [c for c in cols if c in df_ranking.columns]

    return df_ranking[cols]