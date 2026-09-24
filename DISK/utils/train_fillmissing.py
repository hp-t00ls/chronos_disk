from chronos.chronos2 import model
import numpy as np
import torch
import logging
import os
import itertools

from DISK.models.TCN import TemporalConvNet
from DISK.models.stgcn_AE import STGCN_Model
from DISK.models.sts_gcn import STS_GCN
from DISK.models.GRU_models import BiGRU
from DISK.models.transformer import TransformerModel
from DISK.models.transformer import PKEncoder, HierarchicalDISK, PKEncoderStandalone
from DISK.models.transformer import AlternSTTransformer

def _rmse(data, de_out, mask_holes_tensor, n_missing_per_sample):
    rmse = torch.sum(torch.sum(((de_out - data) ** 2) * mask_holes_tensor, dim=3)[:, 1:, :], dim=(1, 2))
    rmse = torch.sqrt(torch.masked_select(rmse, n_missing_per_sample > 0) / \
                      torch.masked_select(n_missing_per_sample, n_missing_per_sample > 0))
    # np.sum(((out - full_data_np) ** 2) * reshaped_mask_holes, axis=3)
    # mean_rmse = np.sqrt(np.mean(rmse[i_model][slice_]))

    if torch.any(torch.isnan(rmse)):
        raise ValueError('[ERROR][TRAIN_FILMISSING][_rmse function] !!!! nan in RMSE !!!!')

    return rmse

def _rmse_per_keypoint(data, de_out, mask_holes_tensor, n_missing_per_sample):
    """Compute RMSE per keypoint.
    
    Returns:
        rmse_per_kp: tensor of shape (K,) with mean RMSE per keypoint
    """
    # Compute squared error per keypoint: (B, T, K, D)
    sq_err = (de_out - data) ** 2
    
    # Mask and sum over batch, time, and dimensions: (K,)
    # mask_holes_tensor shape: (B, T, K, D)
    rmse_per_kp = torch.sum(sq_err * mask_holes_tensor, dim=(0, 1, 3))
    # Missing keypoints, not coordinates (channel 0 only) -- per-keypoint Euclidean RMSE, like _rmse.
    n_missing_per_kp = torch.sum(mask_holes_tensor[..., 0], dim=(0, 1))
    
    # Avoid division by zero
    rmse_per_kp = torch.sqrt(torch.clamp(rmse_per_kp / torch.clamp(n_missing_per_kp, min=1e-8), min=0))
    
    return rmse_per_kp

def _rmse_mixed_k(data, de_out, mask_holes_tensor, group_ids, batch_kp_names=None, batch_dataset_names=None):
    """
    data, de_out, mask_holes_tensor: (BK, T, D)
    group_ids: (BK,) -- which skeleton instance each row belongs to
    batch_dataset_names: (BK,) optional -- which dataset/config each row came from. When given,
        the per-keypoint dict is keyed by (dataset_name, keypoint_name) instead of keypoint_name
        alone, so two datasets that happen to share a keypoint name (e.g. both have "nose")
        don't get silently averaged together.
    """
    sq_err = ((de_out - data) ** 2) * mask_holes_tensor          # (BK, T, D)
    sq_err_time = torch.sum(sq_err[:, 1:, :], dim=2)             # (BK, T-1) -- sum over D

    # Per-row partial sums, reused for both the per-group RMSE and the per-keypoint dict below.
    row_sq_err = torch.sum(sq_err_time, dim=1)                            # (BK,)
    # Count missing KEYPOINTS (channel 0 only -- always a real coordinate, even when zero-padded
    # channels are masked out), not coordinates: the squared error above is summed over x/y(/z),
    # so this gives the per-keypoint Euclidean RMSE, the same convention as _rmse and the test
    # script. Counting every coordinate made chronos_disk's RMSE sqrt(D) too small.
    row_n_missing = torch.sum(mask_holes_tensor[:, 1:, 0], dim=1)         # (BK,)

    # Vectorized per-group aggregation via scatter_add: mathematically identical to looping
    # `for g in range(n_groups)` and summing rows where group_ids == g, but as two kernels
    # instead of ~4 per group, and with no per-group `if n_missing == 0` host sync.
    n_groups = int(group_ids.max().item()) + 1
    group_sq_err = torch.zeros(n_groups, device=data.device, dtype=row_sq_err.dtype).scatter_add_(
        0, group_ids, row_sq_err)
    group_n_missing = torch.zeros(n_groups, device=data.device, dtype=row_n_missing.dtype).scatter_add_(
        0, group_ids, row_n_missing)
    valid_groups = group_n_missing > 0
    rmse = torch.sqrt(group_sq_err[valid_groups] / group_n_missing[valid_groups])

    # NEW: Dictionary aggregation for multi-skeleton
    rmse_per_kp_dict = None
    if batch_kp_names is not None:
        # Move both tensors to host ONCE (2 syncs total) rather than calling .item() per row --
        # at 224 rows per batch that was ~450 GPU->CPU synchronizations every single step.
        row_sq_err_host = row_sq_err.tolist()
        row_n_missing_host = row_n_missing.tolist()

        sq_err_dict = {}
        n_missing_dict = {}
        # ZIP safely maps the names to the exact length of the batch rows. Key on
        # (dataset_name, keypoint_name) when dataset origin is available so same-named
        # keypoints from different datasets don't collide into one entry.
        row_keys = zip(batch_dataset_names, batch_kp_names) if batch_dataset_names is not None \
            else batch_kp_names
        for key, sq_err_val, n_miss in zip(row_keys, row_sq_err_host, row_n_missing_host):
            sq_err_dict[key] = sq_err_dict.get(key, 0.0) + sq_err_val
            n_missing_dict[key] = n_missing_dict.get(key, 0) + n_miss

        rmse_per_kp_dict = {}
        for k in sq_err_dict:
            if n_missing_dict[k] > 0:
                rmse_per_kp_dict[k] = (sq_err_dict[k] / n_missing_dict[k]) ** 0.5

    if torch.any(torch.isnan(rmse)):
        raise ValueError('[ERROR][TRAIN_FILMISSING][_rmse_mixed_k function] !!!! nan in RMSE !!!!')
    return rmse, rmse_per_kp_dict

def _pinball_loss(quantile_preds, data, quantile_levels):
    """
    Standard quantile (pinball) loss, averaged over quantile levels so the result has the same
    (BK, T, D) shape criterion_seq(de_out, data) would have produced -- everything downstream
    (masking, per-group/per-keypoint aggregation in _loss_mixed_k) stays unaware this ever ran.

    :param quantile_preds: (BK, T, Q, D) -- one prediction per quantile level
    :param data: (BK, T, D) -- ground truth, same for every quantile level
    :param quantile_levels: list of Q floats in (0, 1)
    :return: (BK, T, D)
    """
    errors = data.unsqueeze(2) - quantile_preds  # (BK, T, Q, D)
    q = torch.tensor(quantile_levels, device=errors.device, dtype=errors.dtype).view(1, 1, -1, 1)
    pinball = torch.maximum(q * errors, (q - 1) * errors)  # (BK, T, Q, D)
    return pinball.mean(dim=2)  # (BK, T, D)

def _loss(data, de_out, out_distribution, uncertainty_estimate, mask_holes_tensor, criterion_seq, cfg):
    """
    Computes the loss given data and network output.

    :params data:
    :return: (loss, loss_original, loss_per_kp)
             where loss_per_kp is shape (K,) with mean loss per keypoint over batch
    """

    # if training mask_loss
    if cfg.training.loss.get('mask'):
        # copy mask with holes
        mask_loss = mask_holes_tensor[:, 1:, :]
    else:
        # all ones, no mask
        mask_loss = torch.ones_like(mask_holes_tensor[:, 1:, :])
    n_missing_per_sample = torch.sum(mask_loss[..., -1], dim=(1, 2))
    # Every sample should carry at least one synthetic hole: dataset_w-0-nans.h5 (what training
    # always loads) already strips any timestep with real missing data before windows are chopped
    # out (see create_dataset.py step 3), and a correctly-normalized proba_missing_length table
    # has no length=0 support for a keypoint with real hole history, so AddMissing's while-loop
    # always inserts a real hole on its first draw. A zero here means one of those invariants
    # broke -- most likely a corrupted proba table (see create_proba_missing_files.py's
    # current_kps handling) -- not something to silently tolerate.
    if not torch.all(n_missing_per_sample != 0):
        logging.info(f'n_missing_per_sample: {n_missing_per_sample}')
        raise ValueError('[ERROR][TRAIN_FILLMISSING][_loss function] at least one sample has no missing value. '
                         'It is usually caused by a problem in the gap making (see transforms code and proba_missing files).')

    # if mu_sigma
    if cfg.training.get('mu_sigma'):
        # NLL loss
        loss = - out_distribution.log_prob(data)
        if cfg.training.beta_mu_sigma > 0:
            ### from paper "On the Pitfalls of Heteroscedastic Uncertainty Estimation with Probabilistic Neural Networks"
            loss *= torch.mean(uncertainty_estimate.detach(), dim=-1) ** cfg.training.beta_mu_sigma

        # Per-keypoint loss: sum over time and dims, mean per keypoint across batch
        # loss shape: (B, T, K, D), mask_loss shape: (B, T, K, D)
        loss_per_kp_sum = torch.sum(loss[:, 1:] * mask_loss[..., 0].unsqueeze(-1), dim=(1, 3))  # (B, T, K) -> (B, K)
        loss_per_kp = torch.mean(loss_per_kp_sum, dim=0)  # (K,)

        # sum over time and keypoints
        loss = torch.sum(loss[:, 1:] * mask_loss[..., 0], dim=(1, 2)) / n_missing_per_sample
    else:
        # normal loss
        loss = criterion_seq(de_out[:, 1:, :], data[:, 1:, :])

        # Per-keypoint loss: sum over time and dims, mean per keypoint across batch
        # loss shape: (B, T, K, D), mask_loss shape: (B, T, K, D)
        loss_per_kp_sum = torch.sum(loss * mask_loss, dim=(1, 3))  # (B, T, K) -> (B, K)
        loss_per_kp = torch.mean(loss_per_kp_sum, dim=0)  # (K,)

        # sum over time, keypoint, 3D dimensions
        loss = torch.sum(loss * mask_loss, dim=(1, 2, 3)) / n_missing_per_sample

    # mean over batch
    loss_original = torch.mean(loss)

    # clamping the loss because sometimes one sample give an absurd big loss (in DF3D??)
    loss = torch.clamp(loss, -20, 20)  # at the sample level

    # multiply by loss factor
    # mean per batch
    loss = torch.mean(loss)
    if cfg.training.loss.get('factor'):
       loss *= cfg.training.loss.factor

    return loss, loss_original, loss_per_kp

def _loss_mixed_k(data, de_out, mask_holes_tensor, group_ids, criterion_seq, cfg, attention_mask=None, batch_kp_names=None,
                  channel_mask=None, batch_dataset_names=None, quantile_preds=None):
    if cfg.training.loss.type == 'quantile':
        if quantile_preds is None:
            raise ValueError("training.loss.type is 'quantile' but apply_model passed no quantile_preds "
                             "-- only the chronos_disk backbone currently produces them.")
        loss = _pinball_loss(quantile_preds[:, 1:, :, :], data[:, 1:, :], cfg.training.loss.quantile_levels)  # (BK, T-1, D)
    else:
        loss = criterion_seq(de_out[:, 1:, :], data[:, 1:, :])    # (BK, T-1, D)
    if cfg.training.loss.get('mask'):
        mask_loss = mask_holes_tensor[:, 1:, :]
    else:
        # Every timepoint counts here, but zero-padded coordinate channels still must not.
        # mask_holes_tensor already has them zeroed (apply_model folds channel_mask in), and
        # ones_like would wipe that out -- so re-apply channel_mask to keep the denominator
        # below counting real channels only.
        mask_loss = torch.ones_like(mask_holes_tensor[:, 1:, :])
        if channel_mask is not None:
            mask_loss = mask_loss * channel_mask.unsqueeze(1).to(mask_loss.dtype)

    if attention_mask is not None:
        valid_frames = attention_mask[:, 1:].unsqueeze(-1).to(mask_loss.dtype)
        mask_loss = mask_loss * valid_frames

    # Per-row partial sums, shared by the per-group loss and the per-keypoint dict below.
    # Normalize by every (row, timepoint, channel) entry the numerator sums over, NOT by
    # channel 0 alone. mask_loss already has zero-padded channels zeroed out, so this sum is
    # exactly n_missing_timepoints * n_real_channels for each group whatever its own DIVIDER
    # -- no need to track the group's dimensionality separately. Dividing by channel 0 alone
    # would leave group_loss proportional to that dimensionality, so a 3D skeleton would carry
    # 1.5x the weight of a 2D one at identical per-coordinate error once a group mixes 2D and
    # 3D datasets. This matches how _rmse_mixed_k already normalizes.
    row_loss_sum = torch.sum(loss * mask_loss, dim=(1, 2))   # (BK,)
    row_n_missing = torch.sum(mask_loss, dim=(1, 2))         # (BK,)

    # Vectorized per-group aggregation via scatter_add: mathematically identical to looping
    # `for g in range(n_groups)` and summing rows where group_ids == g, but as two kernels
    # instead of ~5 per group, and with a single fused emptiness check instead of a host sync
    # per group (`if n_missing == 0`). Autograd flows through scatter_add_ normally.
    n_groups = int(group_ids.max().item()) + 1
    group_loss_sum = torch.zeros(n_groups, device=loss.device, dtype=row_loss_sum.dtype).scatter_add_(
        0, group_ids, row_loss_sum)
    group_n_missing = torch.zeros(n_groups, device=loss.device, dtype=row_n_missing.dtype).scatter_add_(
        0, group_ids, row_n_missing)
    # A sample can legitimately draw zero synthetic holes from add_missing -- more likely for a
    # sparsely-represented config or a low per-keypoint hole probability, not necessarily a sign
    # anything is broken. It has nothing to reconstruct either way, so exclude it from this
    # batch's loss average instead of crashing the whole step, matching how _rmse_mixed_k already
    # handles the identical case (see its valid_groups above).
    valid_groups = group_n_missing > 0
    per_group_losses = torch.clamp(group_loss_sum[valid_groups] / group_n_missing[valid_groups], -20, 20)

    loss_original = torch.mean(per_group_losses)

    # NEW: Dictionary aggregation for multi-skeleton
    loss_per_kp_dict = None
    if batch_kp_names is not None:
        # Move both tensors to host ONCE (2 syncs total) rather than calling .item() per row --
        # at 224 rows per batch that was ~450 GPU->CPU synchronizations every single step.
        row_loss_sum_host = row_loss_sum.detach().tolist()
        row_n_missing_host = row_n_missing.detach().tolist()

        loss_sum_dict = {}
        n_missing_dict = {}
        # ZIP safely maps the names to the exact length of the batch rows. Key on
        # (dataset_name, keypoint_name) when dataset origin is available so same-named
        # keypoints from different datasets don't collide into one entry.
        row_keys = zip(batch_dataset_names, batch_kp_names) if batch_dataset_names is not None \
            else batch_kp_names
        for key, loss_val, n_miss in zip(row_keys, row_loss_sum_host, row_n_missing_host):
            loss_sum_dict[key] = loss_sum_dict.get(key, 0.0) + loss_val
            n_missing_dict[key] = n_missing_dict.get(key, 0) + n_miss
            
        loss_per_kp_dict = {}
        for k in loss_sum_dict:
            if n_missing_dict[k] > 0:
                val = loss_sum_dict[k] / n_missing_dict[k]
                if cfg.training.loss.get('factor'):
                    val *= cfg.training.loss.factor
                loss_per_kp_dict[k] = val

    final_loss = loss_original
    if cfg.training.loss.get('factor'):
        final_loss = final_loss * cfg.training.loss.factor
    return final_loss, loss_original, loss_per_kp_dict

def apply_model(model, input_tensor_with_holes, mask_holes, n_dim, cfg,
                data_full=None, criterion_seq=None, **kwargs):
    """

    Parameters
    ----------
    model : pytorch model
    input_tensor_with_holes : tensor of shape (batch, time, keypoints, n_dim)
    mask_holes : tensor of shape (batch, time, keypoints)
    n_dim : last dimension of the tensor (2D or 3D, can have an additional dimension )
    cfg : configuration dictionary from hydra
    data_full : tensor of same shape as input_tensor_with_holes but without holes
    criterion_seq : criterion of the loss
    kwargs : additional arguments for the pytorch model

    Returns
    -------
    de_out : pytorch tensor with predictions, shape (batch, time, keypoints, n_dim)
    uncertainty_estimate : None if the model has no probability head,
                           else pytorch tensor of shape shape (batch, time, keypoints, n_dim)
    loss : [optional, only if ground truth data_full is not None] average loss per batch,
           according to the given criterion_seq
    loss_original : [optional, only if ground truth data_full is not None] original value of the loss,
                    without clamping and scaling
    rmse : [optional, only if ground truth data_full is not None] rmse per sample
    """

    uncertainty_estimate = None
    out_distribution = None

    if cfg.network.type in ['GRU', 'BiGRU']:
        input_tensor_with_holes = input_tensor_with_holes.view(
            (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], -1))
        de_out, _ = model(input_tensor_with_holes, **kwargs)

        if cfg.training.mu_sigma:
            de_out, uncertainty_estimate = de_out
            uncertainty_estimate = uncertainty_estimate.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], -1, n_dim))
            de_out = de_out.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], -1, n_dim))
            out_distribution = model.distribution_output.distribution((de_out, uncertainty_estimate))

        else:
            de_out = de_out.view(
                    (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], -1, n_dim))

        de_out = de_out.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], -1, n_dim))

    elif cfg.network.type == 'ST_GCN':
        inputs = torch.unsqueeze(torch.moveaxis(input_tensor_with_holes, -1, 1), -1)
        de_out = model(inputs, **kwargs)
        de_out = torch.squeeze(torch.moveaxis(de_out, 1, 3), -1)

    elif cfg.network.type == 'TCN':
        inputs = torch.moveaxis(input_tensor_with_holes.view(
            (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], -1)), 1, 2)
        de_out = model(inputs, **kwargs)
        de_out = torch.moveaxis(de_out, 1, 2)
        de_out = de_out.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], -1, n_dim))

    elif cfg.network.type == 'STS_GCN':
        de_out = model(torch.moveaxis(input_tensor_with_holes, 3, 1), **kwargs)
        de_out = torch.moveaxis(de_out, 3, 2)\
            .reshape(input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], -1, n_dim)

    elif cfg.network.type in 'transformer':
        de_out = model(input_tensor_with_holes, mask_holes, **kwargs)
        if cfg.training.mu_sigma:
            de_out, uncertainty_estimate = de_out
            uncertainty_estimate = uncertainty_estimate.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], input_tensor_with_holes.shape[2], -1))
            de_out = de_out.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], input_tensor_with_holes.shape[2], -1))
            out_distribution = model.distribution_output.distribution((de_out, uncertainty_estimate))
        else:
            de_out = de_out.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], input_tensor_with_holes.shape[2], -1))
    
    elif cfg.network.type == 'chronos_disk':
        group_ids = kwargs.get('group_ids', None)
        attention_mask = kwargs.get('attention_mask', None)   # NEW: (N_tokens, T) validity, optional

        if group_ids is None:
            raise ValueError("chronos_disk requires group_ids for tokenized training.")

        model_kwargs = dict(kwargs)
        model_kwargs.pop('group_ids', None)
        model_kwargs.pop('attention_mask', None)
        model_kwargs.pop('channel_mask', None)  # consumed below for loss/RMSE masking, not by the model

        de_out = model(input_tensor_with_holes, mask_holes, group_ids=group_ids,
                    attention_mask=attention_mask, **model_kwargs)

        if cfg.training.loss.get('type') == 'quantile':
            # de_out is (N_tokens, T, Q, D) here (see AlternSTTransformer.forward). Stash the
            # full quantile tensor as uncertainty_estimate -- the same output slot mu_sigma
            # already uses for its own per-point uncertainty -- and collapse de_out itself to
            # the median quantile, so every existing consumer of de_out (RMSE, plotting,
            # test_fillmissing.py, impute_dataset.py) keeps seeing a single point estimate per
            # keypoint without needing to know quantile mode exists. AlternSTTransformer's own
            # __init__ already requires 0.5 in quantile_levels for exactly this reason.
            quantile_levels = list(cfg.training.loss.quantile_levels)
            median_idx = quantile_levels.index(0.5)
            uncertainty_estimate = de_out
            de_out = de_out[:, :, median_idx, :]

    # we need to handle the hierarchical disk and standalone pk_encoder cases
    # because the output shape is different (they don't have the mask channel)
    elif cfg.network.type in ['hierarchical_disk', 'pk_encoder']:
        de_out = model(input_tensor_with_holes, mask_holes, **kwargs)
        if cfg.training.mu_sigma:
            # Note: For PKEncoderStandalone, mu_sigma logic might need adjustment if you use it,
            # but standard L1/MSE loss will pass through the else block perfectly.
            de_out = de_out.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], input_tensor_with_holes.shape[2], -1))
            uncertainty_estimate = de_out[..., -1]
            de_out = de_out[..., :-1]
            de_out = de_out.view(
                (input_tensor_with_holes.shape[0], input_tensor_with_holes.shape[1], input_tensor_with_holes.shape[2], -1))
            
            if cfg.network.type == 'hierarchical_disk':
                out_distribution = model.transformer_model.distribution_output.distribution((de_out, uncertainty_estimate))
            else:
                pass # Or handle standalone mu_sigma if you ever implement it
        else:
            de_out = de_out.view(
                input_tensor_with_holes.shape[0],
                input_tensor_with_holes.shape[1],
                input_tensor_with_holes.shape[2], -1)
                
    else:
        raise ValueError(f'[TRAIN_FILLMISSING][APPLY_MODEL function] model type {cfg.network.type} not understood. Supported: GRU, BiGRU, ST_GCN, STS_GCN, TCN, transformer, hierarchical_disk, pk_encoder')

    # quantile mode deliberately passes criterion_seq=None (main_fillmissing.py's criterion
    # construction: _loss_mixed_k's pinball-loss branch uses quantile_preds directly, not a
    # criterion object) -- criterion_seq is None alone must not mean "skip loss computation"
    # when that's the reason it's None, or quantile-loss training can never compute a loss at
    # all despite data_full being given.
    _quantile_active = cfg.network.type == 'chronos_disk' and cfg.training.loss.get('type') == 'quantile'
    if data_full is None or (criterion_seq is None and not _quantile_active):
        return de_out, uncertainty_estimate
    else:
        mask_holes_tensor = torch.repeat_interleave(mask_holes, n_dim, dim=-1).reshape(data_full.shape)

        if cfg.network.type == 'chronos_disk':
            group_ids_local = kwargs.get('group_ids', None)
            batch_kp_names = kwargs.get('batch_kp_names', None)
            batch_dataset_names = kwargs.get('batch_dataset_names', None)
            if group_ids_local is None:
                raise ValueError("chronos_disk requires group_ids for tokenized training.")

            # Zero-padded coordinate channels (from mixing datasets of different DIVIDER in one
            # group) must never count as "a hole to impute" -- exclude them from loss/RMSE here,
            # once, so every downstream consumer of mask_holes_tensor inherits the fix for free.
            channel_mask = kwargs.get('channel_mask', None)
            if channel_mask is not None:
                mask_holes_tensor = mask_holes_tensor * channel_mask.unsqueeze(1).to(mask_holes_tensor.dtype)

            rmse, rmse_per_kp = _rmse_mixed_k(
                data_full, de_out, mask_holes_tensor, group_ids_local, batch_kp_names=batch_kp_names,
                batch_dataset_names=batch_dataset_names
            )
            loss, loss_original, loss_per_kp = _loss_mixed_k(
                data_full, de_out, mask_holes_tensor, group_ids_local, criterion_seq, cfg,
                attention_mask=kwargs.get('attention_mask', None),
                batch_kp_names=batch_kp_names,
                channel_mask=channel_mask,
                batch_dataset_names=batch_dataset_names,
                quantile_preds=uncertainty_estimate if cfg.training.loss.get('type') == 'quantile' else None
            )
        else:
            n_missing_per_sample = torch.sum(mask_holes, dim=(1, 2))

            rmse = _rmse(data_full, de_out, mask_holes_tensor, n_missing_per_sample)
            rmse_per_kp = _rmse_per_keypoint(data_full, de_out, mask_holes_tensor, n_missing_per_sample)

            loss, loss_original, loss_per_kp = _loss(data_full, de_out, out_distribution, uncertainty_estimate, mask_holes_tensor,
                                        criterion_seq, cfg)

        return de_out, uncertainty_estimate, loss, loss_original, rmse, loss_per_kp, rmse_per_kp


def feed_forward_list(data_with_holes, mask_holes, n_dim, models, cfgs,  data_full=None, criterion_seq=None,
                       model_dividers=None, **kwargs):
    """

    Parameters
    ----------
    data_with_holes : tensor of shape (batch, time, keypoints, n_dim)
    mask_holes : tensor of shape (batch, time, keypoints)
    n_dim : original dimension 2D or 3D
    models : list of pytorch models
    cfgs : list of configuration dictionaries from hydra
    data_full : [optional] tensor of same shape as input_tensor_with_holes but without holes,
                to compute the loss and RMSE
    criterion_seq : [optional] criterion of the loss
    model_dividers : [optional] list (same length as models) of each model's own trained channel
        width, for chronos_disk models trained on a mixed-dimensionality group -- may exceed
        n_dim (the dataset being evaluated here). None entries mean "same as n_dim".

    Returns
    -------
    de_out : list of model outputs, pytorch tensors of shape (batch, time, keypoints, n_dim)
    uncertainty_estimate : lsit of None if the model has no probability head,
                           else pytorch tensor of shape (batch, time, keypoints, n_dim)
    loss : [optional, only if ground truth data_full is not None] numpy array of average losses per model,
           according to the given criterion_seq
    rmse : [optional, only if ground truth data_full is not None] numpy array of average RMSEs per mndel
    loss_per_kp : [optional] list of per-keypoint loss tensors
    """
    de_out = []
    uncertainty_out = []
    loss_out = []
    rmse_out = []
    loss_per_kp_out = []
    for i, (m, cfg) in enumerate(zip(models, cfgs)):
        model_divider = model_dividers[i] if model_dividers is not None else None
        if data_full is None or criterion_seq is None:
            out, uncertainty_estimate, loss, _, list_rmse, loss_kp, rmse_per_kp = feed_forward(
                data_with_holes, mask_holes, n_dim, m, cfg,
                data_full=data_full, criterion_seq=criterion_seq, model_divider=model_divider, **kwargs
            )
            de_out.append(out)
            if uncertainty_estimate:
                uncertainty_out.append(uncertainty_estimate)
        else:
            out, uncertainty_estimate, loss, _, list_rmse, loss_kp, rmse_per_kp = feed_forward(
                data_with_holes, mask_holes, n_dim, m, cfg,
                data_full=data_full, criterion_seq=criterion_seq, model_divider=model_divider, **kwargs)
            de_out.append(out)
            uncertainty_out.append(uncertainty_estimate)
            loss_out.append(loss.item())
            rmse_out.append(torch.mean(list_rmse).item())
            loss_per_kp_out.append(loss_kp)

    if data_full is None or criterion_seq is None:
        return de_out, uncertainty_out
    else:
        return de_out, uncertainty_out, np.array(loss_out), np.array(rmse_out), loss_per_kp_out


def feed_forward(data_with_holes, mask_holes, n_dim, model, cfg,
                 data_full=None, criterion_seq=None, model_divider=None, **kwargs):
    """

    Parameters
    ----------
    data_with_holes : tensor of shape (batch, time, keypoints, n_dim)
    mask_holes : tensor of shape (batch, time, keypoints)
    n_dim : original dimension 2D or 3D
    model : pytorch model
    cfg : configuration dictionary from hydra
    data_full : [optional] tensor of same shape as input_tensor_with_holes but without holes,
                to compute the loss and RMSE
    criterion_seq : [optional] criterion of the loss
    model_divider : [optional] the model's own trained channel width, for a chronos_disk model
        trained on a mixed-dimensionality group -- may exceed n_dim (this dataset's own
        DIVIDER), in which case the coordinate channels are zero-padded up to model_divider
        before being fed to the model, mirroring chronos_collate_fn's training-time padding.
        None (the common case: single-dimensionality group, or a non-chronos_disk backbone)
        means "same as n_dim", i.e. no padding.
    kwargs : additional arguments for the pytorch model

    Returns
    -------
    de_out : model output, pytorch tensor of shape (batch, time, keypoints, n_dim)
    uncertainty_estimate : None if the model has no probability head,
                           else pytorch tensor of shape (batch, time, keypoints, n_dim)
    loss : [optional, only if ground truth data_full is not None] average loss per batch,
           according to the given criterion_seq
    loss_original : [optional, only if ground truth data_full is not None] original value of the loss,
                    without clamping and scaling
    rmse : [optional, only if ground truth data_full is not None] rmse per sample
    loss_per_kp : [optional] per-keypoint loss tensor of shape (K,)
    """
    is_4d = data_with_holes.dim() == 4
    coord_width = model_divider if (model_divider is not None and model_divider > n_dim) else n_dim

    def _pad_coords(coords):
        if coord_width == n_dim:
            return coords
        pad_shape = list(coords.shape)
        pad_shape[-1] = coord_width - n_dim
        return torch.cat([coords, torch.zeros(*pad_shape, dtype=coords.dtype, device=coords.device)], dim=-1)

    # 1. Build input_tensor_with_holes dynamically based on dimensions
    if is_4d:
        if cfg.feed_data.mask:
            input_tensor_with_holes = torch.cat([_pad_coords(data_with_holes[..., :n_dim]), mask_holes.unsqueeze(-1)], dim=-1)
        else:
            input_tensor_with_holes = _pad_coords(data_with_holes[..., :n_dim].float())
        input_tensor_with_holes[:, 1:, :, :] = input_tensor_with_holes[:, :-1, :, :].clone()
    else:
        if cfg.feed_data.mask:
            input_tensor_with_holes = torch.cat([_pad_coords(data_with_holes[..., :n_dim]), mask_holes.unsqueeze(-1)], dim=-1)
        else:
            input_tensor_with_holes = _pad_coords(data_with_holes[..., :n_dim].float())
        input_tensor_with_holes[:, 1:, :] = input_tensor_with_holes[:, :-1, :].clone()

    # 2. Auto-reshape 4D test data to 3D for chronos_disk
    reshaped_for_chronos = False
    if is_4d and cfg.network.type == 'chronos_disk':
        B, T, K, D_in = input_tensor_with_holes.shape
        # Flatten Batch and Keypoints (B, T, K, D) -> (B*K, T, D)
        input_tensor_with_holes = input_tensor_with_holes.transpose(1, 2).reshape(B * K, T, D_in)
        mask_holes = mask_holes.transpose(1, 2).reshape(B * K, T)
        if data_full is not None:
            # Ground truth is never padded upstream (it's this dataset's real, unpadded data) --
            # pad it here too so its last dim matches de_out's (coord_width), which the model
            # produces whenever it was trained on a mixed-dimensionality group wider than n_dim.
            data_full = _pad_coords(data_full)
            data_full = data_full.transpose(1, 2).reshape(B * K, T, data_full.shape[-1])

        # Inject group_ids for the test script
        if 'group_ids' not in kwargs:
            kwargs['group_ids'] = torch.arange(B, device=data_with_holes.device).repeat_interleave(K)

        # All rows here come from the same single dataset (n_dim channels real), so the
        # channel_mask is uniform: mark the padded (coord_width - n_dim) channels as invalid.
        if coord_width > n_dim and 'channel_mask' not in kwargs:
            channel_mask = torch.zeros(B * K, coord_width, device=data_with_holes.device)
            channel_mask[:, :n_dim] = 1.0
            kwargs['channel_mask'] = channel_mask
        reshaped_for_chronos = True

    # 3. Apply model
    # NOTE: pass coord_width (not n_dim) here -- input_tensor_with_holes and data_full were
    # padded up to coord_width above whenever model_divider > n_dim, so apply_model's internal
    # mask_holes_tensor = repeat_interleave(mask_holes, ..., dim=-1).reshape(data_full.shape)
    # must expand to that same (already-padded) width or the reshape fails.
    # Same criterion_seq=None-means-quantile-mode exception as apply_model's own gate -- see the
    # comment there. Duplicated (not shared) because this gate decides what to pass INTO
    # apply_model before it's called, so it can't just delegate to apply_model's own check.
    _quantile_active = cfg.network.type == 'chronos_disk' and cfg.training.loss.get('type') == 'quantile'
    if data_full is None or (criterion_seq is None and not _quantile_active):
        ret = apply_model(
            model, input_tensor_with_holes, mask_holes, coord_width, cfg,
            data_full=None, criterion_seq=None, **kwargs
        )
    else:
        ret = apply_model(
            model, input_tensor_with_holes, mask_holes, coord_width, cfg,
            data_full=data_full, criterion_seq=criterion_seq, **kwargs
        )

    # 4. Un-reshape back to 4D for the evaluation metrics
    if reshaped_for_chronos:
        de_out = ret[0]
        D_out = de_out.shape[-1]
        de_out = de_out.view(B, K, T, D_out).transpose(1, 2)
        
        uncertainty = ret[1]
        if uncertainty is not None:
            uncertainty = uncertainty.view(B, K, T, -1).transpose(1, 2)
        
        if len(ret) == 2:
            return de_out, uncertainty
        else:
            return de_out, uncertainty, ret[2], ret[3], ret[4], ret[5], ret[6]
    
    # 5. Standard return
    if len(ret) == 2:
        return ret[0], ret[1]
    else:
        return ret[0], ret[1], ret[2], ret[3], ret[4], ret[5], ret[6]


def compute_loss(model, data_loader, n_dim, criterion_seq, cfg, device, max_steps=None):
    total_loss = 0
    total_rmse = 0
    loss_original = 0
    accum_loss_per_kp = None
    accum_rmse_per_kp = None

    try:
        n_steps = len(data_loader)
        iterator = data_loader
    except TypeError:
        batch_size = cfg.training.batch_size
        n_steps = len(data_loader.flat_index) // batch_size
        if n_steps == 0:
            n_steps = 100 
        iterator = itertools.islice(data_loader, n_steps)

    for ind, data_dict in enumerate(iterator):
        data_with_holes = data_dict['X'].to(device)
        data_full = data_dict['x_supp'].to(device)
        mask_holes = data_dict['mask_holes'].to(device)
        
        extra_kwargs = {}
        if 'group_ids' in data_dict:
            extra_kwargs['group_ids'] = data_dict['group_ids'].to(device)
        if 'attention_mask' in data_dict:
            extra_kwargs['attention_mask'] = data_dict['attention_mask'].to(device)
        if 'channel_mask' in data_dict:
            extra_kwargs['channel_mask'] = data_dict['channel_mask'].to(device)
        if 'batch_kp_names' in data_dict:
            extra_kwargs['batch_kp_names'] = data_dict['batch_kp_names']
        if 'batch_dataset_names' in data_dict:
            extra_kwargs['batch_dataset_names'] = data_dict['batch_dataset_names']

        max_len = (data_full.shape[0])
        data_full = data_full[:max_len]
        data_with_holes = data_with_holes[:max_len]
        mask_holes = mask_holes[:max_len]
        
        de_out, _, batch_loss, batch_loss_orig, batch_rmse, batch_loss_kp, batch_rmse_kp = feed_forward(
            data_with_holes, mask_holes, n_dim, model, cfg,
            data_full=data_full, criterion_seq=criterion_seq, **extra_kwargs)
            
        total_loss += batch_loss.item()
        total_rmse += torch.mean(batch_rmse).item()
        loss_original += batch_loss_orig.item()
        
        if accum_loss_per_kp is None:
            if isinstance(batch_loss_kp, dict):
                accum_loss_per_kp = {k: [v] for k, v in batch_loss_kp.items()}
                accum_rmse_per_kp = {k: [v] for k, v in batch_rmse_kp.items()}
            else:
                accum_loss_per_kp = batch_loss_kp.detach().cpu() if batch_loss_kp is not None else torch.zeros(1)
                accum_rmse_per_kp = batch_rmse_kp.detach().cpu() if batch_rmse_kp is not None else torch.zeros(1)
        else:
            if isinstance(batch_loss_kp, dict):
                for k, v in batch_loss_kp.items():
                    accum_loss_per_kp.setdefault(k, []).append(v)
                    accum_rmse_per_kp.setdefault(k, []).append(batch_rmse_kp[k])
            else:
                if batch_loss_kp is not None: accum_loss_per_kp += batch_loss_kp.detach().cpu()
                if batch_rmse_kp is not None: accum_rmse_per_kp += batch_rmse_kp.detach().cpu()

    ave_loss = total_loss / (ind + 1)
    ave_rmse = total_rmse / (ind + 1)
    loss_original = loss_original / (ind + 1)
    
    if isinstance(accum_loss_per_kp, dict):
        ave_loss_per_kp = {k: sum(v)/len(v) for k, v in accum_loss_per_kp.items()}
        ave_rmse_per_kp = {k: sum(v)/len(v) for k, v in accum_rmse_per_kp.items()}
    else:
        ave_loss_per_kp = accum_loss_per_kp / (ind + 1)
        ave_rmse_per_kp = accum_rmse_per_kp / (ind + 1)
        
    return ave_loss, ave_rmse, loss_original, ave_loss_per_kp, ave_rmse_per_kp

def construct_NN_model(cfg, dataset_constants, skeleton_file, device, model_divider=None):
    """
    :args n_dim: 2 or 3, for 2D or 3D
    :args model_divider: for chronos_disk multi-skeleton groups that mix datasets of different
        DIVIDER (e.g. 2D + 3D), the group's max DIVIDER -- the model's channel width must fit
        every dataset in the group, not just this one. Ignored by every other backbone, which
        only ever trains on a single dataset and so always sizes from dataset_constants.DIVIDER.
    """
    dim = dataset_constants.DIVIDER + int(cfg.feed_data.mask)
    output_size = dataset_constants.DIVIDER * dataset_constants.N_KEYPOINTS

    if cfg.network.type in ['GRU', 'BiGRU']:
        input_size = dim * dataset_constants.N_KEYPOINTS
        model = BiGRU(input_size, output_size, cfg=cfg, mu_sigma=cfg.training.mu_sigma, device=device)

    elif cfg.network.type == 'ST_GCN':
        if skeleton_file is None:
            raise ValueError('You need to provide a valid skeleton file when using ST_GCN architecture.')
        # ST GCN
        graph_args = {'file': skeleton_file,
                      'strategy': 'uniform',
                      'max_hop': 1,
                      'dilation': 1}
        edge_importance_weighting = True
        model = STGCN_Model(dim, cfg.network.num_layers, graph_args, edge_importance_weighting,
                            dim_start=cfg.network.size_layer, out_channels=dataset_constants.DIVIDER).to(device)
    elif cfg.network.type == 'STS_GCN':
        model = STS_GCN(input_channels=dim, # input_dim
                        output_channels=dataset_constants.DIVIDER,
                         input_time_frame=dataset_constants.SEQ_LENGTH,
                         output_time_frame=dataset_constants.SEQ_LENGTH,
                         st_gcnn_dropout=0,
                         joints_to_consider=dataset_constants.N_KEYPOINTS,
                         n_gcn_layers=cfg.network.en_num_layers,
                         n_txcnn_layers=cfg.network.de_num_layers,
                         txc_kernel_size=(cfg.network.kernel_size, cfg.network.kernel_size),
                         txc_dropout=0.,
                         size_layer=cfg.network.size_layer).to(device)

    elif cfg.network.type == 'TCN':
        model = TemporalConvNet(dim * dataset_constants.N_KEYPOINTS,
                                [cfg.network.size_layer for _ in range(cfg.network.num_layers - 1)] + [output_size],
                                kernel_size=cfg.network.kernel_size, dropout=cfg.network.dropout).to(device)

    elif cfg.network.type == 'transformer':
        model = TransformerModel(dim, dataset_constants.DIVIDER, max_seq_len=dataset_constants.SEQ_LENGTH,
                                 n_keypoints=dataset_constants.N_KEYPOINTS, cfg=cfg, mu_sigma=cfg.training.mu_sigma,
                                 device=device)
    
    elif cfg.network.type == 'chronos_disk':
        chronos_divider = model_divider if model_divider is not None else dataset_constants.DIVIDER
        model = AlternSTTransformer(
            input_size=chronos_divider + int(cfg.feed_data.mask),   # coords (padded to group max) + mask
            output_size=chronos_divider,
            max_seq_len=dataset_constants.SEQ_LENGTH,
            n_keypoints=dataset_constants.N_KEYPOINTS,
            cfg=cfg,
            device=device
        ).to(device)
    
    # ---------------------------------------------------------
    # 1. STANDALONE W0 (Pre-training)
    # ---------------------------------------------------------
    elif cfg.network.type == 'pk_encoder':
        pk_encoder = PKEncoder(
            input_size=dim, 
            max_seq_len=dataset_constants.SEQ_LENGTH,
            cfg=cfg,
            device=device
        )
        model = PKEncoderStandalone(pk_encoder, output_size=dataset_constants.DIVIDER).to(device)

    # ---------------------------------------------------------
    # 2. HIERARCHICAL DISK (Joint Training or W1 Transfer)
    # ---------------------------------------------------------
    elif cfg.network.type == 'hierarchical_disk':
        pk_encoder = PKEncoder(
            input_size=dim,
            max_seq_len=dataset_constants.SEQ_LENGTH,
            cfg=cfg,
            device=device
        )

        skel_transformer = TransformerModel(
            input_size=cfg.network.pk_encoder.d_latent,
            output_size=dataset_constants.DIVIDER,
            max_seq_len=dataset_constants.SEQ_LENGTH,
            n_keypoints=dataset_constants.N_KEYPOINTS,
            cfg=cfg,
            mu_sigma=cfg.training.mu_sigma,
            device=device
        )

        model = HierarchicalDISK(pk_encoder, skel_transformer, cfg).to(device)

    else:
        raise ValueError(f'[TRAIN_FILLMISSING][APPLY_MODEL function] model type {cfg.network.type} not understood. Supported: GRU, BiGRU, ST_GCN, STS_GCN, TCN, transformer, hierarchical_disk, pk_encoder'
                                  f'Given: {cfg.network.type}')
    
    return model