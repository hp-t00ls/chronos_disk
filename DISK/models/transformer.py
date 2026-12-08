"""
Models. chronos_disk = AlternSTTransformer: a Chronos-2-style encoder whose blocks (AlternSTBlock) alternate
time attention (each keypoint along its own trajectory, RoPE) and group attention (the keypoints of one
skeleton at one frame), then an FFN; output = quantiles (or a point / Gaussian prediction) at every position.
TransformerModel is the original DISK model (one token per frame, all keypoints together).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_
from omegaconf import DictConfig
from DISK.models.transformer_utils import EncoderLayer, Normalization, LearnablePositionalEncoding, \
    FixedPositionalEncoding
from DISK.models.distribution_head import NormalOutput
from DISK.utils.transforms import N_LOCATION_FEATURES
from DISK.models.transformer_utils import ChronosRMSNorm, ChronosMHA, ChronosFeedForward, _get_activation_fn

class InputEncoding(nn.Module):
    def __init__(self, input_size: int, d_model: int, n_keypoints: int, max_seq_len: int):
        super(InputEncoding, self).__init__()
        self.d_model = d_model
        self.n_keypoints = n_keypoints
        self.max_seq_len = max_seq_len
        self.input_size = input_size

class InputEncodingMixed(InputEncoding):
    def __init__(self, input_size: int, d_model: int, n_keypoints: int, max_seq_len: int, device: str, enc_type: str):
        super(InputEncodingMixed, self).__init__(input_size, d_model, n_keypoints, max_seq_len)
        self.in_proj = nn.Linear(input_size * n_keypoints, self.d_model)
        if enc_type == 'learnable':
            self.pos_encoder = LearnablePositionalEncoding(d_model=self.d_model, max_len=max_seq_len)
        else:
            self.pos_encoder = FixedPositionalEncoding(d_model=self.d_model, max_len=max_seq_len, device=device)

    def forward(self, x, missing_mask):
        x = x.view(-1, self.max_seq_len, self.n_keypoints * self.input_size)
        x = self.in_proj(x)
        x = self.pos_encoder(x)
        return x

class InputEncodingIndependent(InputEncoding):
    def __init__(self, input_size: int, d_model: int, n_keypoints: int, max_seq_len: int, device: str):
        super(InputEncodingIndependent, self).__init__(input_size, d_model, n_keypoints, max_seq_len)

        self.in_proj = nn.Linear(input_size, self.d_model)

        self.time_emb = nn.Embedding(num_embeddings=max_seq_len, embedding_dim=self.d_model)
        self.keypoints_emb = nn.Embedding(num_embeddings=n_keypoints, embedding_dim=self.d_model)
        self.given_emb = nn.Embedding(num_embeddings=2, embedding_dim=self.d_model)

        self.register_buffer('time_pos', torch.arange(self.max_seq_len))
        self.register_buffer('keypoints_pos', torch.arange(self.n_keypoints))

    def forward(self, x, missing_mask):
        x = x.view(-1, self.max_seq_len * self.n_keypoints, self.input_size)

        x = self.in_proj(x)
        t = self.time_emb(self.time_pos.repeat_interleave(self.n_keypoints))
        k = self.keypoints_emb(self.keypoints_pos.repeat(self.max_seq_len))
        missing_mask = missing_mask.view(missing_mask.shape[0], self.max_seq_len * self.n_keypoints)
        

        x = x + t + k + self.given_emb(missing_mask)
        return x

class TransformerModel(nn.Module):
    def __init__(self, input_size: int, output_size: int, max_seq_len: int, n_keypoints: int, cfg: DictConfig,
                 mu_sigma: bool=False, device: str = 'cpu'):
        super(TransformerModel, self).__init__()
        self.device = device
        self.d_model = cfg.network.d_model
        self.num_heads = cfg.network.num_heads
        self.num_layers = cfg.network.num_layers
        self.norm_first = cfg.network.norm_first

        if cfg.network.input_type == 'mixed':
            self.proj_input = InputEncodingMixed(input_size, self.d_model, n_keypoints, max_seq_len, self.device,
                                                 enc_type=cfg.network.encoding).to(device)
        else:
            self.proj_input = InputEncodingIndependent(input_size, self.d_model, n_keypoints, max_seq_len, device).to(device)

        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model=self.d_model,
                                                          dim_ff=cfg.network.dim_ff,
                                                          num_heads=self.num_heads,
                                                          activation=cfg.network.activation,
                                                          attn_type=cfg.network.attn_type,
                                                          norm_first=cfg.network.norm_first,
                                                          norm=cfg.network.norm) for _ in range(self.num_layers)]).to(device)

        if self.norm_first:
            self.final_norm = Normalization(method=cfg.network.norm, d_model=self.d_model).to(device)

        self.mu_sigma = mu_sigma
        if self.mu_sigma:
            self.distribution_output = NormalOutput(dim=output_size)
            self.parameter_projection = self.distribution_output.get_parameter_projection(self.d_model).to(device)
        else:
            if cfg.network.input_type == 'mixed':
                self.out_linear = nn.Linear(self.d_model, output_size * n_keypoints, bias=True).to(device)
            else:
                self.out_linear = nn.Linear(self.d_model, output_size, bias=True).to(device)

        self.init_weights()

    def init_weights(self):
        for layer in self.encoder_layers:
            for param in layer.parameters():
                if param.dim() > 1:
                    xavier_uniform_(param)

    def forward(self, x, missing_mask, **kwargs):  # can be generalized to one model
        if 'key_padding_mask' in kwargs:
            # when sequences don't have the same length
            key_padding_mask = kwargs['key_padding_mask']
        else:
            key_padding_mask = None

        x = self.proj_input(x, missing_mask)

        for i in range(self.num_layers):
            x = self.encoder_layers[i](x, key_padding_mask=key_padding_mask)

        if self.norm_first:
            x = self.final_norm(x)

        if self.mu_sigma:
            x = self.parameter_projection(x)
        else:
            x = self.out_linear(x)
        return x

###### The following classes are for the Chronos2-style transformer, which uses RMSNorm and RoPE. ######
class TimeSelfAttention(nn.Module):
    """Chronos-2's time attention sublayer: each row (one keypoint of one window) attends along its own
    trajectory. Pre-norm (RMSNorm) residual: x + dropout(MHA(norm(x))). attention_mask hides padded frames;
    position_ids feed RoPE (frame indices, or seconds with network.rate_aware_time)."""
    def __init__(self, d_model, num_heads, dropout, layer_norm_eps=1e-6, use_rope=False, rope_theta=10000,
                 qk_norm=False):
        super().__init__()
        self.layer_norm = ChronosRMSNorm(d_model, eps=layer_norm_eps)
        self.self_attention = ChronosMHA(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_rope=use_rope,  
            rope_theta=rope_theta,
            qk_norm=qk_norm,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask, position_ids=None):
        normed_hidden_states = self.layer_norm(hidden_states)
        attn_out = self.self_attention(
            normed_hidden_states,
            mask=attention_mask,
            position_ids=position_ids,
        )
        return hidden_states + self.dropout(attn_out)


class GroupSelfAttention(nn.Module):
    """Chronos-2's group attention sublayer: at one frame, the rows of one group (the keypoints of one
    skeleton) attend to each other. Same pre-norm residual as TimeSelfAttention, no positional encoding
    (keypoints have no order). AlternSTBlock decides which rows form a group."""
    def __init__(self, d_model, num_heads, dropout, layer_norm_eps=1e-6, qk_norm=False):
        super().__init__()
        self.layer_norm = ChronosRMSNorm(d_model, eps=layer_norm_eps)
        self.self_attention = ChronosMHA(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_rope=False,
            qk_norm=qk_norm,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask):
        normed_hidden_states = self.layer_norm(hidden_states)
        attn_out = self.self_attention(
            normed_hidden_states,
            mask=attention_mask,
            position_ids=None,
        )
        return hidden_states + self.dropout(attn_out)


GROUP_ATTN_MODES = ('multivariate', 'fixed_k', 'univariate')
# Spelling an earlier version of network.group_attn_mode used for 'multivariate'
_LEGACY_MULTIVARIATE = 'group_id_mask'


def resolve_group_attn_mode(network_cfg) -> str:
    """network.group_attn_mode: how the group-attention sublayer delimits its groups (see
    conf/network/chronos_disk.yaml for what each value does).

    Configs saved before this key existed carry the boolean network.use_group_attn instead, so when
    group_attn_mode is absent False maps to 'fixed_k' and anything else to 'multivariate' --
    silently defaulting those runs to 'multivariate' would flip every run trained with False into
    the other mode."""
    mode = network_cfg.get('group_attn_mode', None)
    if mode is None:
        return 'multivariate' if network_cfg.get('use_group_attn', True) else 'fixed_k'
    if mode == _LEGACY_MULTIVARIATE:
        return 'multivariate'
    if mode not in GROUP_ATTN_MODES:
        raise ValueError(f"network.group_attn_mode must be one of {GROUP_ATTN_MODES}, got {mode!r}")
    return mode


class AlternSTBlock(nn.Module):
    """One chronos_disk block, as a Chronos-2 encoder block: time attention -> group attention -> FFN.
    x is (rows, T, D), one row per keypoint of each window. group_attn_mode (network.group_attn_mode):
    'multivariate' = the keypoints of the same window form a group (group_ids), any skeleton size;
    'univariate' = every row its own group (no attention across keypoints); 'fixed_k' = consecutive
    blocks of n_keypoints rows (original DISK layout, one skeleton size). time_only (network.time_only_blocks)
    drops the group attention."""
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dim_ff: int,
        activation: str,
        norm_first: bool,
        dropout: float = 0.0,
        layer_norm_eps: float = 1e-6,
        use_rope: bool = False,
        rope_theta: float = 10000,
        qk_norm: bool = False,
        group_attn_mode: str = 'multivariate',
        n_keypoints: int = None,
        time_only: bool = False,
        device: str = "cpu",
    ):
        super().__init__()
        self.norm_first = norm_first
        self.group_attn_mode = group_attn_mode
        self.n_keypoints = n_keypoints
        # time_only (network.time_only_blocks): time attention + FFN, no attention across keypoints
        # (Falcon-X's temporal-only stage), so this block has no group_attn module at all.
        self.time_only = bool(time_only)

        if not self.time_only:
            self.group_attn = GroupSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                dropout=dropout,
                layer_norm_eps=layer_norm_eps,
                qk_norm=qk_norm,
            ).to(device)

        self.time_attn = TimeSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps,
            use_rope=use_rope,
            rope_theta=rope_theta,
            qk_norm=qk_norm,
        ).to(device)
             
        self.ffn = ChronosFeedForward(
            d_model=d_model,
            d_ff=dim_ff,
            activation=activation,
            dropout=dropout,
        ).to(device)

    def forward(self, x, T, group_ids, time_attention_mask=None, group_buckets=None, group_time_mask=None,
                position_scale=None):
        BK, T_, D = x.shape

        # 1. TIME ATTENTION. position_scale (BK,): network.rate_aware_time, RoPE positions in units of
        # 1 / network.time_ref_rate seconds instead of frames; None = frame indices (every run before)
        position_ids = torch.arange(T, dtype=torch.long, device=x.device).unsqueeze(0).expand(BK, T)
        if position_scale is not None:
            position_ids = position_ids.to(position_scale.dtype) * position_scale[:, None]
        x = self.time_attn(x, attention_mask=time_attention_mask, position_ids=position_ids)
        if self.time_only:   # network.time_only_blocks: no attention across keypoints in this block
            return self.ffn(x)

        # 2. GROUP (SPATIAL) ATTENTION
        x = x.transpose(0, 1)  # (T, BK, D)

        if self.group_attn_mode in ('multivariate', 'univariate') and group_time_mask is not None:
            # network.dense_group_attn -- Chronos-2's own computation: one attention per frame
            # over all BK rows with the block-diagonal mask, so every cross-group score is computed and
            # then masked. Same output as the buckets below, at N^2 instead of sum(K^2) scores.
            x = self.group_attn(x, attention_mask=group_time_mask)
        elif self.group_attn_mode in ('multivariate', 'univariate'):
            # Any keypoint count per sample: one attention per group and frame, over that group's
            # rows only, computed per group size (see AlternSTTransformer._group_buckets). The result
            # is the block-diagonal masked N x N attention's, without computing the N^2 - sum(K^2)
            # scores the mask would discard. 'univariate' takes the same path with identity
            # group_ids: every group has one row, which attends to itself only.
            buckets, inverse = group_buckets
            outs = []
            for K, rows, key_mask in buckets:
                n_groups = rows.numel() // K
                # (T, n_groups * K, D) -> (T * n_groups, K, D): each group of each frame its own sequence
                xb = x[:, rows].reshape(T * n_groups, K, D)
                outs.append(self.group_attn(xb, attention_mask=key_mask).view(T, n_groups * K, D))
            x = torch.cat(outs, dim=1)[:, inverse]   # back to the batch's row order
        else:  # 'fixed_k'
            # Vanilla DISK mode: Reshape to isolate batches structurally
            K = self.n_keypoints
            B = BK // K

            # Reshape (T, B*K, D) -> (T*B, K, D)
            x = x.view(T, B, K, D).reshape(T * B, K, D)

            # Apply spatial attention without any cross-batch mask
            x = self.group_attn(x, attention_mask=None)

            # Reshape back (T*B, K, D) -> (T, B*K, D)
            x = x.view(T, B, K, D).reshape(T, BK, D)

        x = x.transpose(0, 1)

        # 3. FEED FORWARD
        x = self.ffn(x)
        return x
class ResidualBlock(nn.Module):
    """
    Chronos-2's ResidualBlock (chronos2/layers.py), the layer it uses for both its input and its
    output patch embedding: a one-hidden-layer MLP with a linear skip connection,
    out = dropout(W_out act(W_hidden x)) + W_res x. Submodule names match Chronos-2's, so a
    state_dict of one loads into the other.
    """
    def __init__(self, in_dim: int, h_dim: int, out_dim: int, activation: str, dropout_p: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout_p)
        self.hidden_layer = nn.Linear(in_dim, h_dim)
        self.act = _get_activation_fn(activation)
        self.output_layer = nn.Linear(h_dim, out_dim)
        self.residual_layer = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hid = self.act(self.hidden_layer(x))
        out = self.dropout(self.output_layer(hid))
        res = self.residual_layer(x)
        return out + res


class AlternSTTransformer(nn.Module):
    """
    Chronos-2-style DISK encoder. Input per (keypoint, frame) token: the coordinates (padded to the batch's
    widest dimension) + the mask channel. Time positions: RoPE (network.use_rope, default) or a learned
    absolute embedding.
    freeze_time_attn: if True, all TimeSelfAttention parameters are frozen at init.

    Output head is a point projection (output_size per token) unless
    cfg.training.loss.type == 'quantile', matching Chronos-2's own move from a parametric
    distribution head to direct quantile regression: out_proj then projects to
    output_size * len(quantile_levels), and forward() reshapes the last axis into
    (n_quantiles, output_size) instead of collapsing straight to output_size. With
    cfg.training.mu_sigma (original DISK's Gaussian head; not a Chronos-2 method) out_proj gives
    2 values per coordinate and forward() returns (mu, sigma).

    cfg.network.patch_size (null = off, the default) switches the per-timestep in_proj / out_proj
    pair for Chronos-2's patch embedding: the sequence is cut into patches of patch_size
    timesteps, each patch becomes ONE token through input_patch_embedding (a ResidualBlock over
    [time encoding, values, observed mask]), the transformer blocks run over the patch tokens,
    and output_patch_embedding (a ResidualBlock) decodes every token back into patch_size
    timesteps. forward() still takes and returns per-timestep tensors, so nothing outside the
    model changes. See _patchify for the details and where DISK's masks differ from Chronos-2's.
    """
    def __init__(
        self,
        input_size: int,
        output_size: int,
        max_seq_len: int,
        n_keypoints: int,
        cfg: DictConfig,
        device: str = "cpu",
    ):
        super().__init__()
        self.device = device
        self.d_model = cfg.network.d_model
        self.norm_first = cfg.network.norm_first
        self.n_keypoints = n_keypoints
        self.max_seq_len = max_seq_len
        self.output_size = output_size

        # quantile_levels lives under training.loss (it's a loss-type choice, not an
        # architecture choice) but the output head's width depends on it, so it's read here
        # too -- single source of truth in the config, both model and loss code point at it.
        self.quantile_levels = (
            list(cfg.training.loss.quantile_levels)
            if cfg.training.loss.get('type') == 'quantile' else None
        )
        if self.quantile_levels is not None:
            if 0.5 not in self.quantile_levels:
                raise ValueError(
                    "training.loss.quantile_levels must include 0.5 -- it is used as the "
                    "point/median estimate everywhere downstream (RMSE, plotting, test, "
                    "impute) that still expects a single prediction per keypoint."
                )
        self.n_quantiles = len(self.quantile_levels) if self.quantile_levels is not None else 1
        # training.mu_sigma (original DISK's Gaussian head, not a Chronos-2 method): the head gives
        # two values per coordinate, mu and sigma (made positive by NormalOutput's squareplus).
        self.mu_sigma = bool(cfg.training.get('mu_sigma', False))
        if self.mu_sigma and self.quantile_levels is not None:
            raise ValueError("training.mu_sigma and training.loss.type=quantile are two different output heads: "
                             "pick one (with mu_sigma, set loss.type to l1 or l2; the NLL replaces it).")
        # values per coordinate given by the output head: quantiles, (mu, sigma), or one point
        self.n_outputs = 2 if self.mu_sigma else self.n_quantiles
        self.input_size = input_size

        # Chronos-2's patch embedding (input_patch_size == output_patch_size == input_patch_stride
        # = patch_size: the patches tile the sequence, so every timestep is decoded exactly once).
        patch_size = getattr(cfg.network, "patch_size", None)
        self.patch_size = None if patch_size is None else int(patch_size)
        if self.patch_size is not None and self.patch_size < 1:
            raise ValueError(f"network.patch_size must be null or >= 1, got {patch_size}")

        if self.patch_size is None:
            self.max_tokens = max_seq_len
            self.in_proj = nn.Linear(input_size, self.d_model).to(device)
        else:
            self.max_tokens = -(-max_seq_len // self.patch_size)   # ceil: the sequence is left-padded to a multiple of patch_size
            # Chronos-2 scales its [-C, ..., -1] time indices by its context length
            # (time_encoding_scale defaults to it); the model's context here is the sequence length.
            # A persistent buffer, so it is saved in the checkpoint and restored on load: with
            # time_encoding_scale null it is derived from the sequence length of whatever dataset
            # the model was built for, and test / impute rebuild the model from the dataset they
            # evaluate, which can be a different length than the one it was trained on.
            time_encoding_scale = getattr(cfg.network, "time_encoding_scale", None)
            self.register_buffer('time_encoding_scale',
                                 torch.tensor(float(time_encoding_scale if time_encoding_scale else max_seq_len)))
            embed_kwargs = dict(activation=cfg.network.activation, dropout_p=getattr(cfg.network, "dropout", 0.0))
            # Input per patch: [time encoding | one block of patch_size values per coordinate | observed
            # mask], every block patch_size wide -- Chronos-2's 3 * patch_size for one coordinate.
            self.input_patch_embedding = ResidualBlock(
                in_dim=self.patch_size * (2 + output_size), h_dim=cfg.network.dim_ff, out_dim=self.d_model,
                **embed_kwargs).to(device)

        # feed_data.transforms.location: where the animal is in its arena at each frame (transforms.Location),
        # projected and added to every keypoint's token of that frame. Zero-initialised (after
        # _init_weights, at the end of __init__): the model starts as the one without it.
        self.location_proj = None
        if cfg.feed_data.transforms.get('location', False):
            if self.patch_size is not None:
                raise ValueError('feed_data.transforms.location is per frame: not available with network.patch_size')
            self.location_proj = nn.Linear(N_LOCATION_FEATURES, self.d_model).to(device)
            # Arenas differ between datasets: each dataset the model is trained on adds its own projection
            # to the shared one (also zero-initialised). A dataset the model was not trained on gets
            # the shared one alone; fine-tuning on it gives it its own (utils.load_checkpoint).
            datasets = cfg.dataset.get('group') or [cfg.dataset.name]
            self.location_dataset = nn.ModuleDict({
                name.replace('.', '_'): nn.Linear(N_LOCATION_FEATURES, self.d_model) for name in datasets}).to(device)

        self.use_rope = getattr(cfg.network, "use_rope", False)

        # Only initialize absolute embeddings if RoPE is OFF
        if not self.use_rope:
            self.max_seq_len = max_seq_len
            self.time_emb = nn.Embedding(num_embeddings=self.max_tokens, embedding_dim=self.d_model).to(device)
            self.register_buffer('time_pos', torch.arange(self.max_tokens))

        self.group_attn_mode = resolve_group_attn_mode(cfg.network)
        # How group attention is computed ('multivariate' / 'univariate'); both give the same output.
        # False: one attention per group size over that size's groups, every score used.
        # True: Chronos-2's single masked N x N attention per frame (N = rows in the batch).
        self.dense_group_attn = bool(getattr(cfg.network, "dense_group_attn", False))

        # Chronos-2's [REG] token (chronos2/model.py, use_reg_token): one learned embedding appended
        # to every row after its last token, always attended, removed before the output layer. Time
        # attention can gather a summary of the row's whole window there, and group attention lets
        # a window's rows exchange those summaries at that position -- a whole-window channel across
        # the skeleton, where the real positions only mix keypoints frame by frame. Same init as
        # Chronos-2's embedding (normal, std 1); no time embedding, as in Chronos-2.
        self.use_reg_token = bool(getattr(cfg.network, "use_reg_token", False))
        if self.use_reg_token:
            self.reg_token = nn.Parameter(torch.randn(self.d_model, device=device))

        n_time_only = int(getattr(cfg.network, 'time_only_blocks', 0) or 0)
        self.blocks = nn.ModuleList([
            AlternSTBlock(
                d_model=self.d_model,
                num_heads=cfg.network.num_heads,
                dim_ff=cfg.network.dim_ff,
                activation=cfg.network.activation,
                norm_first=cfg.network.norm_first,
                dropout=getattr(cfg.network, "dropout", 0.0),
                layer_norm_eps=getattr(cfg.network, "layer_norm_eps", 1e-6),
                use_rope=getattr(cfg.network, "use_rope", False),
                rope_theta=getattr(cfg.network, "rope_theta", 10000),
                qk_norm=bool(getattr(cfg.network, "qk_norm", False)),
                group_attn_mode=self.group_attn_mode,
                n_keypoints=self.n_keypoints,
                time_only=i < n_time_only,
                device=device,
            )
            # network.time_only_blocks: that many time-only blocks first (Falcon-X: time attention alone, before
            # any mixing across keypoints), then network.num_layers alternating blocks. 0 = the usual model.
            for i in range(n_time_only + cfg.network.num_layers)
        ])

        if self.norm_first:
            self.final_norm = ChronosRMSNorm(
                self.d_model,
                eps=getattr(cfg.network, "layer_norm_eps", 1e-6)
            ).to(device)

        if self.patch_size is None:
            self.out_proj = nn.Linear(self.d_model, output_size * self.n_outputs).to(device)
        else:
            # Chronos-2's output patch embedding: one token -> n_outputs x patch_size x output_size values
            self.output_patch_embedding = ResidualBlock(
                in_dim=self.d_model, h_dim=cfg.network.dim_ff,
                out_dim=self.n_outputs * self.patch_size * output_size, **embed_kwargs).to(device)
        # network.rate_aware_time: the time attention's RoPE positions count seconds (in units of 1/time_ref_rate),
        # so a window at 15 Hz and one at 60 Hz place the same movement at the same distances
        self.rate_aware_time = bool(getattr(cfg.network, 'rate_aware_time', False))
        self.time_ref_rate = float(getattr(cfg.network, 'time_ref_rate', 30.0))
        if self.rate_aware_time and (self.patch_size is not None or not self.use_rope):
            raise ValueError('network.rate_aware_time scales the RoPE positions of per-frame tokens: '
                             'it needs network.use_rope=true and no network.patch_size')
        # network.relative_timestamp (Falcon-X's relative timestamp): each frame's place in its window, -1 at the
        # first real frame to +1 at the last, whatever the window's length or frame rate; projected and added to
        # every token (= one more input channel, in_proj being linear). RoPE still gives the distances in frames.
        # network.rate_embedding (TimesFM's frequency embedding, continuous): log(frame rate / rate_embedding_ref)
        # through a small MLP, added to every token of the window. Both zero-initialised (after _init_weights, below):
        # the model starts as the one without them.
        self.timestamp_proj = self.rate_proj = None
        self.rate_embedding_ref = float(getattr(cfg.network, 'rate_embedding_ref', 30.0))
        if (getattr(cfg.network, 'relative_timestamp', False) or getattr(cfg.network, 'rate_embedding', False)) \
                and self.patch_size is not None:
            raise ValueError('network.relative_timestamp / rate_embedding are per frame: not available with network.patch_size')
        if getattr(cfg.network, 'relative_timestamp', False):
            self.timestamp_proj = nn.Linear(1, self.d_model).to(device)
        if getattr(cfg.network, 'rate_embedding', False):
            self.rate_proj = nn.Sequential(nn.Linear(1, 32), nn.SiLU(), nn.Linear(32, self.d_model)).to(device)
        self._init_weights(getattr(cfg.network, 'init', 'xavier'), float(getattr(cfg.network, 'init_factor', 0.05)))
        if self.location_proj is not None:
            for layer in (self.location_proj, *self.location_dataset.values()):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        for layer in ([self.timestamp_proj] if self.timestamp_proj is not None else []) + \
                ([self.rate_proj[-1]] if self.rate_proj is not None else []):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    @property
    def input_embedding(self) -> nn.Module:
        """The layer that turns the input into d_model tokens: in_proj, or the patch embedding."""
        return self.in_proj if self.patch_size is None else self.input_patch_embedding

    @property
    def output_head(self) -> nn.Module:
        """The layer that turns d_model tokens into predictions: out_proj, or the patch embedding."""
        return self.out_proj if self.patch_size is None else self.output_patch_embedding

    def _patchify(self, x_tokens: torch.Tensor, missing_mask_tokens, attention_mask: torch.Tensor):
        """
        Chronos-2's _prepare_patched_context, for DISK's tokens: (N_tokens, T, .) -> one feature
        vector per patch of patch_size timesteps.

        - Left-padding to a multiple of patch_size, as Chronos-2's Patch does: the padded steps are
          not observed and not attended to. Returned as `pad` so forward() can drop them again.
        - Per patch the features are [time encoding | values | observed mask], concatenated in that
          order, each block patch_size wide (values: one block per coordinate channel). The time
          encoding is Chronos-2's: every step gets its index counted back from the end of the
          (padded) sequence, [-T', ..., -1], divided by time_encoding_scale.
        - Chronos-2 zeroes every value whose mask is 0. Here the mask is 1 where a value is observed:
          a real frame (attention_mask) that is not a hole (missing_mask_tokens, 1 = hole).
          Padded frames are 0, and the hole values are zeroed, so nothing hidden can leak in.
        - Where DISK differs from Chronos-2: Chronos-2 attends to a patch that has at least one
          OBSERVED value. Imputation must also predict a patch whose values are all holes, so a patch
          here is attended to when it holds at least one REAL frame, observed or not.
        Returns (features (N, n_patches, patch_size * (2 + output_size)), patch_valid (N, n_patches), pad).
        """
        N, T, _ = x_tokens.shape
        P, D = self.patch_size, self.output_size
        if missing_mask_tokens is None:
            if self.input_size <= D:
                raise ValueError("patch_size needs the hole mask, but neither missing_mask_tokens nor a "
                                 "mask channel in x_tokens was given")
            missing_mask_tokens = x_tokens[..., D]
        valid = attention_mask.to(x_tokens.dtype)
        observed = valid * (1.0 - missing_mask_tokens.to(x_tokens.dtype))
        coords = torch.nan_to_num(x_tokens[..., :D], nan=0.0)

        n_patches = -(-T // P)
        pad = n_patches * P - T
        coords = F.pad(coords, (0, 0, pad, 0))
        observed = F.pad(observed, (pad, 0))
        valid = F.pad(valid, (pad, 0))
        coords = torch.where(observed.unsqueeze(-1) > 0, coords, torch.zeros_like(coords))

        time_enc = torch.arange(-n_patches * P, 0, device=x_tokens.device, dtype=torch.float32)
        time_enc = (time_enc / self.time_encoding_scale).view(1, n_patches, P).expand(N, -1, -1).to(coords.dtype)
        coords = coords.view(N, n_patches, P, D).transpose(2, 3).reshape(N, n_patches, D * P)
        features = torch.cat([time_enc, coords, observed.view(N, n_patches, P)], dim=-1)
        patch_valid = valid.view(N, n_patches, P).sum(dim=-1) > 0
        return features, patch_valid, pad


    def _init_weights(self, mode: str = 'xavier', factor: float = 0.05) -> None:
        """network.init. xavier: every weight matrix Xavier-uniform (every run before this option).
        chronos2: Chronos2Model._init_weights (Mesh TensorFlow / T5), layer type by layer type, with
        network.init_factor (Chronos-2's initializer_factor, 0.05): norm weights = factor; attention
        q ~ N(0, factor / sqrt(d_model * head_dim)) -- the 1/sqrt(head_dim) the scores are NOT scaled by
        (scale=1.0) is folded in here --, k, v ~ N(0, factor / sqrt(d_model)), o ~ N(0, factor /
        sqrt(n_heads * head_dim)); feed-forward in ~ N(0, factor / sqrt(d_model)), out ~ N(0, factor /
        sqrt(d_ff)); residual-block layers and the plain in_proj / out_proj (no Chronos-2 counterpart:
        its input and output are residual blocks) ~ N(0, factor / sqrt(fan_in)), biases 0. Anything
        else keeps Xavier."""
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)
        if mode == 'xavier':
            return
        if mode != 'chronos2':
            raise ValueError(f"network.init must be 'xavier' or 'chronos2', got {mode!r}")

        def normal(linear, std):
            linear.weight.data.normal_(mean=0.0, std=std)
            if linear.bias is not None:
                linear.bias.data.zero_()

        for module in self.modules():
            if isinstance(module, ChronosRMSNorm):
                module.weight.data.fill_(factor)
            elif isinstance(module, ChronosFeedForward):
                normal(module.linear1, factor * module.linear1.in_features ** -0.5)
                normal(module.linear2, factor * module.linear2.in_features ** -0.5)
            elif isinstance(module, ChronosMHA):
                normal(module.q, factor * (module.d_model * module.head_dim) ** -0.5)
                normal(module.k, factor * module.d_model ** -0.5)
                normal(module.v, factor * module.d_model ** -0.5)
                normal(module.o, factor * (module.num_heads * module.head_dim) ** -0.5)
            elif isinstance(module, ResidualBlock):
                for layer in (module.hidden_layer, module.residual_layer, module.output_layer):
                    normal(layer, factor * layer.in_features ** -0.5)
        for name in ('in_proj', 'out_proj'):
            layer = getattr(self, name, None)
            if isinstance(layer, nn.Linear):
                normal(layer, factor * layer.in_features ** -0.5)

    def _location_embedding(self, location: torch.Tensor, dataset_names) -> torch.Tensor:
        """location: (N_tokens, T, features); dataset_names: one per row, '<dataset>' or
        '<dataset>__<skeleton config>'. Shared projection plus the row's dataset's own (the mean of all of them for an unknown dataset)."""
        keys = list(self.location_dataset)
        weight = torch.stack([self.location_dataset[k].weight for k in keys])
        bias = torch.stack([self.location_dataset[k].bias for k in keys])
        # last row, for a dataset the model was not trained on: the mean of the known ones. Leaving the
        # dataset's part out instead would shift the tokens away from everything seen in training
        weight = torch.cat([weight, weight.mean(0, keepdim=True)])
        bias = torch.cat([bias, bias.mean(0, keepdim=True)])
        index = {key: i for i, key in enumerate(keys)}
        row = torch.tensor([index.get(name.split('__')[0].replace('.', '_'), len(keys)) for name in dataset_names],
                           device=location.device)
        own = torch.einsum('ndf,ntf->ntd', weight[row].to(location.dtype), location) + bias[row].to(location.dtype)[:, None]
        return self.location_proj(location) + own

    @staticmethod
    def _expand_and_invert_time_attention_mask(attention_mask: torch.Tensor, floating_type: torch.dtype) -> torch.Tensor:
        # attention_mask: (N_tokens, T) binary, 1 = real frame, 0 = padding
        assert attention_mask.ndim == 2, "attention_mask must have shape (N_tokens, T)"
        attention_mask = attention_mask[:, None, None, :]          # (N_tokens, 1, 1, T)
        attention_mask = attention_mask.to(dtype=floating_type)
        attention_mask = (1.0 - attention_mask) * torch.finfo(floating_type).min
        return attention_mask

    @staticmethod
    def _construct_and_invert_group_time_mask(group_ids: torch.Tensor, attention_mask: torch.Tensor,
                                              floating_type: torch.dtype) -> torch.Tensor:
        """Chronos-2's dense group mask (network.dense_group_attn): (T, 1, N, N), allowing a key
        only when it is in the query's group and its frame is real. group_ids: (N_tokens,),
        attention_mask: (N_tokens, T) binary."""
        group_mask = group_ids[:, None] == group_ids[None, :]                 # (N_tokens, N_tokens)
        group_time_mask = torch.einsum("qb, bt -> qbt", group_mask.to(attention_mask.dtype), attention_mask)
        group_time_mask = group_time_mask.permute(2, 0, 1).unsqueeze(1)      # (T, 1, N_tokens, N_tokens)
        return (1.0 - group_time_mask) * torch.finfo(floating_type).min

    @staticmethod
    def _group_buckets(group_ids: torch.Tensor, attention_mask: torch.Tensor, floating_type: torch.dtype):
        """The rows of every group, bucketed by group size, for AlternSTBlock's group attention.

        Chronos-2 builds a (T, 1, N, N) block-diagonal mask (group_ids[q] == group_ids[k], key frame
        real) and runs one dense N x N attention per frame, so it computes N^2 scores per frame and
        keeps sum(K^2) of them -- 3% on a rat_FM batch. Here the groups of each size K are gathered
        into one (T * n_groups, K, D) attention instead, with only the key-frame part of that mask
        left: the same output at every real frame, for sum(K^2) scores.

        group_ids: (N_tokens,), attention_mask: (N_tokens, T) binary, 1 = real frame.
        Returns ([(K, rows, key_mask), ...], inverse): rows (n_groups * K,) the bucket's row
        indices, group by group; key_mask (T * n_groups, 1, 1, K) additive; inverse the permutation
        that puts the buckets' concatenated rows back in the batch's order.
        """
        # chronos_collate_fn concatenates the samples, so every group is one contiguous run of rows
        group_sizes = torch.unique_consecutive(group_ids, return_counts=True)[1]
        if group_sizes.numel() != torch.unique(group_ids).numel():
            raise ValueError("group attention needs every group's rows to be contiguous in the batch")
        starts = torch.cumsum(group_sizes, 0) - group_sizes
        T = attention_mask.shape[1]
        buckets = []
        for K in torch.unique(group_sizes).tolist():
            groups = (group_sizes == K).nonzero().squeeze(1)
            rows = (starts[groups, None] + torch.arange(K, device=group_ids.device)).reshape(-1)
            key_real = attention_mask[rows].view(len(groups), K, T).permute(2, 0, 1)   # (T, n_groups, K)
            key_real = key_real.reshape(T * len(groups), 1, 1, K).to(floating_type)
            buckets.append((K, rows, (1.0 - key_real) * torch.finfo(floating_type).min))
        inverse = torch.argsort(torch.cat([rows for _, rows, _ in buckets]))
        return buckets, inverse

    def forward(self, x_tokens: torch.Tensor, missing_mask_tokens: torch.Tensor, group_ids: torch.Tensor,
                attention_mask: torch.Tensor = None, **kwargs):
        # x_tokens: (N_tokens, T, C)
        N_tokens, T, C = x_tokens.shape

        if self.patch_size is None:
            h = torch.nan_to_num(x_tokens, nan=0.0)
            h = self.in_proj(h)
            if self.location_proj is not None:
                h = h + self._location_embedding(kwargs['location'].to(h.dtype),
                                                 kwargs.get('location_datasets') or kwargs['batch_dataset_names'])
            if self.timestamp_proj is not None:   # windows are right-padded: real frames are 0 .. length-1
                length = attention_mask.sum(1) if attention_mask is not None \
                    else torch.full((N_tokens,), T, device=h.device)
                t = torch.arange(T, device=h.device, dtype=torch.float32)
                tau = 2 * t[None] / (length.float()[:, None] - 1).clamp(min=1) - 1     # (N_tokens, T)
                h = h + self.timestamp_proj(tau.unsqueeze(-1).to(h.dtype))
            if self.rate_proj is not None:
                frame_rate = kwargs.get('frame_rate')
                if frame_rate is None:
                    raise ValueError("network.rate_embedding needs each window's frame_rate (dataset FREQ)")
                frame_rate = frame_rate.to(device=h.device, dtype=torch.float32).reshape(-1, 1)
                h = h + self.rate_proj(torch.log(frame_rate / self.rate_embedding_ref).to(h.dtype))[:, None, :]
        else:
            if attention_mask is None:
                attention_mask = torch.ones(N_tokens, T, device=x_tokens.device, dtype=x_tokens.dtype)
            features, attention_mask, pad = self._patchify(x_tokens, missing_mask_tokens, attention_mask)
            h = self.input_patch_embedding(features)
            attention_mask = attention_mask.to(h.dtype)
        T = h.shape[1]   # from here on, the number of tokens the blocks see: T timesteps, or n_patches patches

        if not self.use_rope:
            assert T <= self.max_tokens, f"T={T} exceeds max_tokens={self.max_tokens}"
            t_emb = self.time_emb(self.time_pos[:T]).unsqueeze(0)
            h = h + t_emb

        if attention_mask is None:
            attention_mask = torch.ones(N_tokens, T, device=x_tokens.device, dtype=h.dtype)

        if self.use_reg_token:
            # one more position per row, always attended (RoPE gives it position T); see __init__
            h = torch.cat([h, self.reg_token.to(h.dtype).expand(N_tokens, 1, -1)], dim=1)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(N_tokens, 1)], dim=1)
        T_blocks = h.shape[1]

        extended_time_mask = self._expand_and_invert_time_attention_mask(attention_mask, h.dtype)

        if self.group_attn_mode == 'univariate':
            # Chronos-2's univariate mode: its default when no group_ids are given is
            # torch.arange(batch_size) (chronos2/model.py), i.e. every row is its own group of one
            # and attends to nothing but itself.
            group_ids = torch.arange(N_tokens, dtype=torch.long, device=x_tokens.device)

        # Built once per batch, shared by every block; 'fixed_k' reshapes instead (see AlternSTBlock.forward)
        group_buckets = group_time_mask = None
        if self.group_attn_mode in ('multivariate', 'univariate'):
            if self.dense_group_attn:
                group_time_mask = self._construct_and_invert_group_time_mask(group_ids, attention_mask, h.dtype)
            else:
                group_buckets = self._group_buckets(group_ids, attention_mask, h.dtype)

        # Pass through the blocks EXACTLY ONCE
        position_scale = None
        if self.rate_aware_time:
            frame_rate = kwargs.get('frame_rate')
            if frame_rate is None:
                raise ValueError("network.rate_aware_time needs each window's frame_rate (dataset FREQ)")
            frame_rate = frame_rate.to(device=h.device, dtype=torch.float32).reshape(-1)
            if not torch.all(frame_rate > 0):
                raise ValueError(f"network.rate_aware_time: frame_rate must be > 0, got {frame_rate.unique().tolist()}")
            position_scale = self.time_ref_rate / frame_rate   # (N_tokens,): frames -> 1/ref-rate seconds

        for block in self.blocks:
            h = block(h, T=T_blocks, group_ids=group_ids,
                      time_attention_mask=extended_time_mask,
                      group_buckets=group_buckets, group_time_mask=group_time_mask,
                      position_scale=position_scale)

        if self.norm_first:
            h = self.final_norm(h)
        h = h[:, :T]   # drops the [REG] position, if any

        if self.patch_size is not None:
            # Chronos-2's "b n (q p) -> b q (n p)", with the output_size coordinates innermost:
            # (N, n_patches, Q * P * D) -> (N, n_patches * P, Q, D), then the left padding is dropped
            out = self.output_patch_embedding(h)
            out = out.view(N_tokens, T, self.n_outputs, self.patch_size, self.output_size)
            out = out.transpose(2, 3).reshape(N_tokens, T * self.patch_size, self.n_outputs, self.output_size)
            return self._split_outputs(out[:, pad:])

        out_tokens = self.out_proj(h)
        # (N_tokens, T, output_size * n_outputs) -> (N_tokens, T, n_outputs, output_size)
        N_tokens, T_out, _ = out_tokens.shape
        return self._split_outputs(out_tokens.view(N_tokens, T_out, self.n_outputs, self.output_size))

    def _split_outputs(self, out: torch.Tensor):
        """(N_tokens, T, n_outputs, D) -> the quantiles (N_tokens, T, Q, D), the pair (mu, sigma) of
        (N_tokens, T, D) tensors (training.mu_sigma), or the point prediction (N_tokens, T, D)."""
        if self.quantile_levels is not None:
            return out
        if self.mu_sigma:
            sigma = NormalOutput.squareplus(out[:, :, 1]).clamp_min(torch.finfo(out.dtype).eps)
            return out[:, :, 0], sigma
        return out.squeeze(2)