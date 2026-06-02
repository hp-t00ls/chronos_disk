import numpy as np
import torch
import logging
import os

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
    n_missing_per_kp = torch.sum(mask_holes_tensor, dim=(0, 1, 3))
    
    # Avoid division by zero
    rmse_per_kp = torch.sqrt(torch.clamp(rmse_per_kp / torch.clamp(n_missing_per_kp, min=1e-8), min=0))
    
    return rmse_per_kp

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
        # mean over batch
        loss_original = torch.mean(loss)
    else:
        # normal loss
        loss = criterion_seq(de_out[:, 1:, :], data[:, 1:, :])
        
        # Per-keypoint loss: sum over time and dims, mean per keypoint across batch
        # loss shape: (B, T, K, D), mask_loss shape: (B, T, K, D)
        loss_per_kp_sum = torch.sum(loss * mask_loss, dim=(1, 3))  # (B, T, K) -> (B, K)
        loss_per_kp = torch.mean(loss_per_kp_sum, dim=0)  # (K,)
        
        # sum over time, keypoint, 3D dimensions
        loss = torch.sum(loss * mask_loss, dim=(1, 2, 3)) / n_missing_per_sample
        loss_original = torch.mean(loss)

    # clamping the loss because sometimes one sample give an absurd big loss (in DF3D??)
    loss = torch.clamp(loss, -20, 20)  # at the sample level

    # multiply by loss factor
    # mean per batch
    loss = torch.mean(torch.masked_select(loss, n_missing_per_sample > 0))
    if cfg.training.loss.get('factor'):
       loss *= cfg.training.loss.factor

    return loss, loss_original, loss_per_kp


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

    elif cfg.network.type in ['transformer', 'chronos_disk']:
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

    if data_full is None or criterion_seq is None:
        return de_out, uncertainty_estimate
    else:
        mask_holes_tensor = torch.repeat_interleave(mask_holes, n_dim, dim=-1).reshape(data_full.shape)
        n_missing_per_sample = torch.sum(mask_holes, dim=(1, 2))

        rmse = _rmse(data_full, de_out, mask_holes_tensor, n_missing_per_sample)
        rmse_per_kp = _rmse_per_keypoint(data_full, de_out, mask_holes_tensor, n_missing_per_sample)

        loss, loss_original, loss_per_kp = _loss(data_full, de_out, out_distribution, uncertainty_estimate, mask_holes_tensor,
                                    criterion_seq, cfg)

        return de_out, uncertainty_estimate, loss, loss_original, rmse, loss_per_kp, rmse_per_kp


def feed_forward_list(data_with_holes, mask_holes, n_dim, models, cfgs,  data_full=None, criterion_seq=None):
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
    for m, cfg in zip(models, cfgs):
        if data_full is None or criterion_seq is None:
            out, uncertainty_estimate = feed_forward(data_with_holes, mask_holes, n_dim, m, cfg,  data_full=None,
                                                     criterion_seq=None)
            de_out.append(out)
            if uncertainty_estimate:
                uncertainty_out.append(uncertainty_estimate)
        else:
            out, uncertainty_estimate, loss, _, list_rmse, loss_kp, rmse_per_kp = feed_forward(data_with_holes, mask_holes, n_dim, m, cfg,
                                                   data_full=data_full, criterion_seq=criterion_seq)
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
                 data_full=None, criterion_seq=None, **kwargs):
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
    if cfg.feed_data.mask:
        input_tensor_with_holes = torch.cat([data_with_holes[..., :n_dim],
                                             torch.unsqueeze(mask_holes, dim=-1)], dim=3)
    else:
        input_tensor_with_holes = data_with_holes[..., :3].detach().clone().type(torch.float32)
    input_tensor_with_holes[:, 1:, :] = input_tensor_with_holes[:, :-1, :].clone()
    if data_full is None or mask_holes is None or criterion_seq is None:
        de_out, uncertainty_estimate = apply_model(model, input_tensor_with_holes, mask_holes, n_dim, cfg,
                                                   data_full=None, criterion_seq=None)

        return de_out, uncertainty_estimate
    else:
        de_out, uncertainty_estimate, loss, loss_original, list_rmse, loss_per_kp, rmse_per_kp = apply_model(model, input_tensor_with_holes,
                                                                                   mask_holes, n_dim, cfg,
                                                                                   data_full=data_full,
                                                                                   criterion_seq=criterion_seq,
                                                                                   **kwargs)

        return de_out, uncertainty_estimate, loss, loss_original, list_rmse, loss_per_kp, rmse_per_kp


def compute_loss(model, data_loader, n_dim, criterion_seq, cfg, device):
    """
    Compute average loss for all the data in the loader (iterates on the loader)

    :args model: torch model object
    :args data_loader: torch data loader
    :args criterion_seq: torch loss function
    :args device: device on which the model is loaded ('cpu' or 'cuda' e.g.)

    :return: average loss, average rmse, loss_original, loss_per_kp, rmse_per_kp
    """
    total_loss = 0
    total_rmse = 0
    loss_original = 0
    accum_loss_per_kp = None
    accum_rmse_per_kp = None
    
    for ind, data_dict in enumerate(data_loader):
        data_with_holes = data_dict['X'].to(device)
        data_full = data_dict['x_supp'].to(device)
        mask_holes = data_dict['mask_holes'].to(device)

        max_len = (data_full.shape[0])
        data_full = data_full[:max_len]
        data_with_holes = data_with_holes[:max_len]
        mask_holes = mask_holes[:max_len]

        _, _, tl, lo, lr, loss_kp, rmse_kp = feed_forward(data_with_holes, mask_holes, n_dim, model, cfg, data_full=data_full,
                                        criterion_seq=criterion_seq)
        total_loss += tl.item()
        total_rmse += torch.mean(lr).item()
        loss_original += lo.item()
        
        # Accumulate per-keypoint loss and RMSE
        if accum_loss_per_kp is None:
            accum_loss_per_kp = loss_kp.detach().cpu()
            accum_rmse_per_kp = rmse_kp.detach().cpu()
        else:
            accum_loss_per_kp += loss_kp.detach().cpu()
            accum_rmse_per_kp += rmse_kp.detach().cpu()

    ave_loss = total_loss / (ind + 1)
    ave_rmse = total_rmse / (ind + 1)
    loss_original = loss_original / (ind + 1)
    ave_loss_per_kp = accum_loss_per_kp / (ind + 1)
    ave_rmse_per_kp = accum_rmse_per_kp / (ind + 1)

    return ave_loss, ave_rmse, loss_original, ave_loss_per_kp, ave_rmse_per_kp


def construct_NN_model(cfg, dataset_constants, skeleton_file, device):
    """
    :args n_dim: 2 or 3, for 2D or 3D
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
        model = AlternSTTransformer(
            input_size=dim,   # dim = DIVIDER + mask if cfg.feed_data.mask else DIVIDER
            output_size=dataset_constants.DIVIDER,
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

        model = HierarchicalDISK(pk_encoder, skel_transformer).to(device)

        # Optional: Load frozen W0 weights for transfer learning
        w0_checkpoint_path = cfg.network.get('w0_weights_path', None)
        if w0_checkpoint_path:
            # Auto-resolve directory → best epoch file, mirroring training.load logic
            if os.path.isdir(w0_checkpoint_path):
                candidates = [
                    f for f in os.listdir(w0_checkpoint_path)
                    if f.startswith('model_epoch') and not f.endswith('.txt')
                ]
                if not candidates:
                    raise FileNotFoundError(f"No model_epoch* file found in {w0_checkpoint_path}")
                if len(candidates) > 1:
                    logging.warning(f"Multiple checkpoints in {w0_checkpoint_path}, picking: {candidates[0]}")
                w0_checkpoint_path = os.path.join(w0_checkpoint_path, candidates[0])

            logging.info(f"Loading pre-trained W0 weights from {w0_checkpoint_path}")
            data = torch.load(w0_checkpoint_path, map_location=device)
            w0_state_dict = {
                k.replace('pk_encoder.', ''): v
                for k, v in data['model_state_dict'].items()
                if k.startswith('pk_encoder.')
            }
            model.pk_encoder.load_state_dict(w0_state_dict)

            if cfg.network.get('freeze_w0', False):
                logging.info("Freezing W0 (PKEncoder) parameters...")
                for param in model.pk_encoder.parameters():
                    param.requires_grad = False

    else:
        raise ValueError(f'[TRAIN_FILLMISSING][APPLY_MODEL function] model type {cfg.network.type} not understood. Supported: GRU, BiGRU, ST_GCN, STS_GCN, TCN, transformer, hierarchical_disk, pk_encoder'
                                  f'Given: {cfg.network.type}')
    
    return model