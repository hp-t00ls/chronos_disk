import torch
import torch.nn as nn
from torch.nn.init import xavier_uniform_
from omegaconf import DictConfig
from DISK.models.transformer_utils import EncoderLayer, Normalization, LearnablePositionalEncoding, \
    FixedPositionalEncoding
from DISK.models.distribution_head import NormalOutput
from DISK.models.transformer_utils import ChronosRMSNorm, ChronosMHA, ChronosFeedForward
from einops import rearrange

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
        
        # DEBUG
        # #print(f"mask dtype:  {missing_mask.dtype}")
        # #print(f"mask shape:  {missing_mask.shape}")
        # #print(f"mask unique: {missing_mask.unique()}")
        # #print(f"mask min/max: {missing_mask.min()} / {missing_mask.max()}")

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

class PKEncoder(nn.Module):
    """
    W0 = Per-Keypoint Encoder
    shared small transformer applied independently to each keypoint trajectory
    no keypoint identity but purely motion pattern encoding
    input:  (B, T, 3) = one keypoint at a time
    output: (B, T, d_latent) = out_proj
    """
    def __init__(self,
                 input_size: int,
                 max_seq_len: int,
                 cfg: DictConfig,
                 device: str = 'cpu'):
        super(PKEncoder, self).__init__() # call parent constructor to initialize the nn.Module

        self.device = device 
        self.d_model    = cfg.network.pk_encoder.d_model 
        self.num_heads  = cfg.network.pk_encoder.num_heads 
        self.num_layers = cfg.network.pk_encoder.num_layers
        self.norm_first = cfg.network.norm_first 
        self.d_latent   = cfg.network.pk_encoder.d_latent
        self.max_seq_len = max_seq_len

        self.in_proj = nn.Linear(input_size, self.d_model)
        self.time_emb = nn.Embedding(num_embeddings=max_seq_len, embedding_dim=self.d_model)
        self.given_emb = nn.Embedding(num_embeddings=2, embedding_dim=self.d_model)
        self.register_buffer('time_pos', torch.arange(self.max_seq_len)) # get time embeddings for each time step

        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model=self.d_model, 
                                                          dim_ff=cfg.network.pk_encoder.dim_ff, 
                                                          num_heads=self.num_heads, 
                                                          activation=cfg.network.activation, 
                                                          attn_type=cfg.network.attn_type, 
                                                          norm_first=cfg.network.norm_first, 
                                                          norm=cfg.network.norm)  for _ in range(self.num_layers)]).to(device)
        if self.norm_first:
            self.final_norm = Normalization(method=cfg.network.norm, d_model=self.d_model).to(device)
        self.out_proj = nn.Linear(self.d_model, self.d_latent)

        self.to(device)
    
    def forward(self, x_k, mask_k):
        # x_k shape: (Batch, Time, 4) - 3 coordinates + 1 mask channel 
        # mask_k shape: (Batch, Time) indicating missing/given for that keypoint

        B, T, C = x_k.shape
        
        x = self.in_proj(x_k) # project input features into d_model
        t = self.time_emb(self.time_pos) # get time embeddings for each time step
        m = self.given_emb(mask_k) # get missing/given embedding for each time step
        x = x + t + m # add embeddings to input

        for layer in self.encoder_layers:
            x = layer(x)

        if self.norm_first: # apply final normalization if norm_first is True
            x = self.final_norm(x)

        latent = self.out_proj(x) # project to latent space of size d_latent
        # DEBUG: Identity function - return input to test W0 as pass-through
        #return x_k
        return latent
        
class PKEncoderStandalone(nn.Module):
    """
    Adapter to train PKEncoder independently using the standard training loop.
    It splits the (B, T, K, C) input, processes each keypoint, and projects 
    the d_latent output back to 3D/4D coordinates for the loss function.
    """
    def __init__(self, pk_encoder: PKEncoder, output_size: int):
        super(PKEncoderStandalone, self).__init__()
        self.pk_encoder = pk_encoder
        self.out_proj = nn.Linear(pk_encoder.d_latent, output_size)

    def forward(self, x, missing_mask, **kwargs):
        # x shape: (Batch, Time, Keypoints, Channels)
        B, T, K, C = x.shape
        
        # We need an output tensor of the exact same shape as the coordinate input
        out_dim = self.out_proj.out_features
        out = torch.zeros((B, T, K, out_dim), device=x.device, dtype=x.dtype)
        
        for k in range(K):
            x_k = x[:, :, k, :]           # (B, T, C)
            mask_k = missing_mask[:, :, k] # (B, T)
            
            # Get latents (B, T, d_latent)
            latent_k = self.pk_encoder(x_k, mask_k)
            
            # Project back to 3D space and store
            out[:, :, k, :] = self.out_proj(latent_k)
            
        return out

class HierarchicalDISK(nn.Module):
    """
    Full two-level architecture
    PKEncoder: per-keypoint motion encoding
    W1 = TransformerModel: full skeleton reasoning 
    takes the concatenated PKEncoder outputs for all keypoints and processes them together to capture inter-keypoint relationships
    """
    def __init__(self, pk_encoder: PKEncoder, transformer_model: TransformerModel, cfg: DictConfig):
        super(HierarchicalDISK, self).__init__()
        self.pk_encoder = pk_encoder
        self.transformer_model = transformer_model

        assert pk_encoder.d_latent == transformer_model.proj_input.input_size, (
            f"MISMATCH: d_latent={pk_encoder.d_latent} != input_size={transformer_model.proj_input.input_size}"
        )

    def forward(self, x, missing_mask, keypoint_ids=None, **kwargs):
        # x shape: (Batch, Time, Keypoints, Channels) where Channels = coords + 1 mask
        B, T, K, C = x.shape
        pk_latents = []
        for k in range(K):
            x_k = x[:, :, k, :] # (B, T, C) for keypoint k
            mask_k = missing_mask[:, :, k] # (B, T) for keypoint k
            latent_k = self.pk_encoder(x_k, mask_k) # (B, T, d_latent)
            pk_latents.append(latent_k)

        # concatenate latents from all keypoints along the feature dimension
        pk_latents_stacked = torch.stack(pk_latents, dim=2).contiguous()  # (B, T, K, d_latent)

        # pass through the full transformer model for skeleton-level reasoning
        output = self.transformer_model(pk_latents_stacked, missing_mask=missing_mask.view(B,T,K), keypoint_ids=keypoint_ids)
        
        return output
    
###### The following classes are for the Chronos2-style transformer, which uses RMSNorm and RoPE. ######
class TimeSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout, layer_norm_eps=1e-6, use_rope=False, rope_theta=10000):
        super().__init__()
        self.layer_norm = ChronosRMSNorm(d_model, eps=layer_norm_eps)
        self.self_attention = ChronosMHA(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_rope=use_rope,  
            rope_theta=rope_theta,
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
    def __init__(self, d_model, num_heads, dropout, layer_norm_eps=1e-6):
        super().__init__()
        self.layer_norm = ChronosRMSNorm(d_model, eps=layer_norm_eps)
        self.self_attention = ChronosMHA(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_rope=False,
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
        group_attn_mode: str = 'multivariate',
        n_keypoints: int = None,
        device: str = "cpu",
    ):
        super().__init__()
        self.norm_first = norm_first
        self.group_attn_mode = group_attn_mode
        self.n_keypoints = n_keypoints

        self.group_attn = GroupSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps,
        ).to(device)

        self.time_attn = TimeSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps,
            use_rope=use_rope,
            rope_theta=rope_theta,
        ).to(device)
             
        self.ffn = ChronosFeedForward(
            d_model=d_model,
            d_ff=dim_ff,
            activation=activation,
            dropout=dropout,
        ).to(device)

    def forward(self, x, T, group_ids, time_attention_mask=None, group_time_mask=None):
        BK, T_, D = x.shape

        # 1. TIME ATTENTION
        position_ids = torch.arange(T, dtype=torch.long, device=x.device).unsqueeze(0).expand(BK, T)
        x = self.time_attn(x, attention_mask=time_attention_mask, position_ids=position_ids)

        # 2. GROUP (SPATIAL) ATTENTION
        x = x.transpose(0, 1)  # (T, BK, D)

        if self.group_attn_mode in ('multivariate', 'univariate'):
            # Any keypoint count per sample: the block-diagonal mask over all BK rows. 'univariate'
            # takes the same path, as in Chronos-2: AlternSTTransformer.forward gives it identity
            # group_ids, so the mask lets every row attend to itself only.
            x = self.group_attn(x, attention_mask=group_time_mask)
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
class AlternSTTransformer(nn.Module):
    """
    Chronos2-style DISK encoder with 4-Channel Input (3D + Mask) and Absolute Time.
    freeze_time_attn: if True, all TimeSelfAttention parameters are frozen at init.

    Output head is a point projection (output_size per token) unless
    cfg.training.loss.type == 'quantile', matching Chronos-2's own move from a parametric
    distribution head to direct quantile regression: out_proj then projects to
    output_size * len(quantile_levels), and forward() reshapes the last axis into
    (n_quantiles, output_size) instead of collapsing straight to output_size.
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

        self.in_proj = nn.Linear(input_size, self.d_model).to(device)

        self.use_rope = getattr(cfg.network, "use_rope", False)

        # Only initialize absolute embeddings if RoPE is OFF
        if not self.use_rope:
            self.max_seq_len = max_seq_len
            self.time_emb = nn.Embedding(num_embeddings=max_seq_len, embedding_dim=self.d_model).to(device)
            self.register_buffer('time_pos', torch.arange(self.max_seq_len))

        self.group_attn_mode = resolve_group_attn_mode(cfg.network)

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
                group_attn_mode=self.group_attn_mode,
                n_keypoints=self.n_keypoints,
                device=device,
            )
            for _ in range(cfg.network.num_layers)
        ])

        if self.norm_first:
            self.final_norm = ChronosRMSNorm(
                self.d_model,
                eps=getattr(cfg.network, "layer_norm_eps", 1e-6)
            ).to(device)

        self.out_proj = nn.Linear(self.d_model, output_size * self.n_quantiles).to(device)
        self._init_weights()

    
    def _init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)

    @staticmethod
    def _expand_and_invert_time_attention_mask(attention_mask: torch.Tensor, floating_type: torch.dtype) -> torch.Tensor:
        # attention_mask: (N_tokens, T) binary, 1 = real frame, 0 = padding
        assert attention_mask.ndim == 2, "attention_mask must have shape (N_tokens, T)"
        attention_mask = attention_mask[:, None, None, :]          # (N_tokens, 1, 1, T)
        attention_mask = attention_mask.to(dtype=floating_type)
        attention_mask = (1.0 - attention_mask) * torch.finfo(floating_type).min
        return attention_mask

    @staticmethod
    def _construct_and_invert_group_time_mask(group_ids: torch.Tensor, attention_mask: torch.Tensor, floating_type: torch.dtype) -> torch.Tensor:
        # group_ids: (N_tokens,) ; attention_mask: (N_tokens, T) binary
        group_mask = group_ids[:, None] == group_ids[None, :]                 # (N_tokens, N_tokens)
        group_time_mask = torch.einsum("qb, bt -> qbt", group_mask.to(attention_mask.dtype), attention_mask)
        group_time_mask = rearrange(group_time_mask, "q b t -> t 1 q b")      # (T, 1, N_tokens, N_tokens)
        group_time_mask = (1.0 - group_time_mask) * torch.finfo(floating_type).min
        return group_time_mask

    def forward(self, x_tokens: torch.Tensor, missing_mask_tokens: torch.Tensor, group_ids: torch.Tensor,
                attention_mask: torch.Tensor = None, **kwargs):
        # x_tokens: (N_tokens, T, C)
        N_tokens, T, C = x_tokens.shape

        h = torch.nan_to_num(x_tokens, nan=0.0)
        h = self.in_proj(h)

        if not self.use_rope:
            assert T <= self.max_seq_len, f"T={T} exceeds max_seq_len={self.max_seq_len}"
            t_emb = self.time_emb(self.time_pos[:T]).unsqueeze(0)
            h = h + t_emb

        if attention_mask is None:
            attention_mask = torch.ones(N_tokens, T, device=x_tokens.device, dtype=h.dtype)

        extended_time_mask = self._expand_and_invert_time_attention_mask(attention_mask, h.dtype)

        if self.group_attn_mode == 'univariate':
            # Chronos-2's univariate mode: its default when no group_ids are given is
            # torch.arange(batch_size) (chronos2/model.py), i.e. every row is its own group, so the
            # mask below degenerates to the identity and a row attends to nothing but itself.
            group_ids = torch.arange(N_tokens, dtype=torch.long, device=x_tokens.device)

        # Only construct the heavy mask in the modes that read it -- 'fixed_k' never does (see
        # AlternSTBlock.forward)
        if self.group_attn_mode in ('multivariate', 'univariate'):
            group_time_mask = self._construct_and_invert_group_time_mask(group_ids, attention_mask, h.dtype)
        else:
            group_time_mask = None

        # Pass through the blocks EXACTLY ONCE
        for block in self.blocks:
            h = block(h, T=T, group_ids=group_ids,
                      time_attention_mask=extended_time_mask,
                      group_time_mask=group_time_mask)

        if self.norm_first:
            h = self.final_norm(h)

        out_tokens = self.out_proj(h)
        if self.quantile_levels is not None:
            # (N_tokens, T, output_size * n_quantiles) -> (N_tokens, T, n_quantiles, output_size)
            N_tokens, T_out, _ = out_tokens.shape
            out_tokens = out_tokens.view(N_tokens, T_out, self.n_quantiles, self.output_size)
        return out_tokens