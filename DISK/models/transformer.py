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
        return x_k
        #return latent
        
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
    def __init__(self, pk_encoder: PKEncoder, transformer_model: TransformerModel):
        super(HierarchicalDISK, self).__init__()
        self.pk_encoder = pk_encoder
        self.transformer_model = transformer_model

        #print(f"[HierarchicalDISK] W0 d_latent:       {pk_encoder.d_latent}")
        #print(f"[HierarchicalDISK] W1 input_size:      {transformer_model.proj_input.input_size}")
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
    def __init__(self, d_model, num_heads, dropout, layer_norm_eps=1e-6, rope_theta=10000):
        super().__init__()
        self.layer_norm = ChronosRMSNorm(d_model, eps=layer_norm_eps)
        self.self_attention = ChronosMHA(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            use_rope=True,
            rope_theta=rope_theta,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask, position_ids):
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
        rope_theta: float = 10000,
        device: str = "cpu",
    ):
        super().__init__()
        self.norm_first = norm_first

        self.time_attn = TimeSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps,
            rope_theta=rope_theta,
        ).to(device)

        self.group_attn = GroupSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps,
        ).to(device)

        self.ffn = ChronosFeedForward(
            d_model=d_model,
            d_ff=dim_ff,
            activation=activation,
            dropout=dropout,
        ).to(device)

        self.ff_dropout = nn.Dropout(dropout)

    @staticmethod
    def _build_time_attention_mask(T: int, K: int, device: torch.device, dtype: torch.dtype):
        S = T * K
        idx = torch.arange(S, device=device)
        k_of = idx % K
        allowed = (k_of[:, None] == k_of[None, :])
        mask = torch.zeros(S, S, device=device, dtype=dtype)
        mask = mask.masked_fill(~allowed, torch.finfo(dtype).min)
        return mask.unsqueeze(0).unsqueeze(0)

    @staticmethod
    def _build_group_time_mask(T: int, K: int, obs_mask: torch.Tensor, dtype: torch.dtype):
        B, S = obs_mask.shape
        device = obs_mask.device

        idx = torch.arange(S, device=device)
        t_of = idx // K

        same_time = (t_of[:, None] == t_of[None, :]).float()
        observed = (~obs_mask).float()

        # Fix: The missing token can now query the observed tokens
        mask = torch.einsum("ij,bj->bij", same_time, observed)
        
        # Ensure a token can always at least attend to itself
        mask[:, idx, idx] = 1.0

        mask = (1.0 - mask) * torch.finfo(dtype).min
        return mask.unsqueeze(1).to(dtype)

    def forward(self, x: torch.Tensor, T: int, K: int, obs_mask: torch.Tensor | None = None):
        B, S, D = x.shape
        assert S == T * K

        idx = torch.arange(S, device=x.device)
        t_of = idx // K
        k_of = idx % K
        position_ids = t_of.unsqueeze(0).repeat(B, 1)

        time_mask = self._build_time_attention_mask(T, K, x.device, x.dtype)
        group_time_mask = self._build_group_time_mask(T, K, obs_mask, x.dtype) if obs_mask is not None else None

        #print("[DEBUG][TIME] idx[:16]:", idx[:16].tolist())
        #print("[DEBUG][TIME] t_of[:16]:", t_of[:16].tolist())
        #print("[DEBUG][TIME] k_of[:16]:", k_of[:16].tolist())
        #print("[DEBUG][TIME] position_ids shape:", position_ids.shape)
        #print("[DEBUG][TIME] time_mask shape:", time_mask.shape, "dtype:", time_mask.dtype)
        #print("[DEBUG][TIME] time_mask sample row 0:", time_mask[0, 0, 0, :16].detach().cpu().tolist())

        # if group_time_mask is not None:
            #print("[DEBUG][GROUP] group_time_mask shape:", group_time_mask.shape, "dtype:", group_time_mask.dtype)
            #print("[DEBUG][GROUP] group_time_mask sample row 0:", group_time_mask[0, 0, 0, :16].detach().cpu().tolist())

        x = self.time_attn(x, attention_mask=time_mask, position_ids=position_ids)
        x = self.group_attn(x, attention_mask=group_time_mask)
        x = self.ffn(x)
        return x

class AlternSTTransformer(nn.Module):
    """
    Chronos2-style DISK encoder.

    Input:
        x: (B, T, K, C)
        missing_mask: (B, T, K), 1 = observed, 0 = missing

    Output:
        (B, T, K, output_size)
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

        self.in_proj = nn.Linear(input_size, self.d_model).to(device)

        self.given_emb = nn.Embedding(num_embeddings=2, embedding_dim=self.d_model).to(device)

        self.blocks = nn.ModuleList([
            AlternSTBlock(
                d_model=self.d_model,
                num_heads=cfg.network.num_heads,
                dim_ff=cfg.network.dim_ff,
                activation=cfg.network.activation,
                norm_first=cfg.network.norm_first,
                dropout=getattr(cfg.network, "dropout", 0.0),
                layer_norm_eps=getattr(cfg.network, "layer_norm_eps", 1e-6),
                rope_theta=getattr(cfg.network, "rope_theta", 10000),
                device=device,
            )
            for _ in range(cfg.network.num_layers)
        ])

        if self.norm_first:
            self.final_norm = ChronosRMSNorm(self.d_model, eps=getattr(cfg.network, "layer_norm_eps", 1e-6)).to(device)

        self.out_proj = nn.Linear(self.d_model, output_size).to(device)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                xavier_uniform_(p)

    def forward(self, x: torch.Tensor, missing_mask: torch.Tensor, **kwargs):
        """
        x: (B, T, K, C)
        missing_mask: (B, T, K), 1 = observed, 0 = missing
        """
        B, T, K, C = x.shape
        assert K == self.n_keypoints, f"Expected K={self.n_keypoints}, got K={K}"
        assert T <= self.max_seq_len, f"T={T} exceeds max_seq_len={self.max_seq_len}"

        x = torch.nan_to_num(x, nan=0.0)

        h = self.in_proj(x)                # (B, T, K, D)
        #print("[DEBUG] x:", x.shape, x.dtype)

        m_emb = self.given_emb(missing_mask.long())
        h = h + m_emb

        h = h.reshape(B, T * K, self.d_model)

        obs_mask = (missing_mask == 0).reshape(B, T * K)

        for block in self.blocks:
            h = block(h, T=T, K=K, obs_mask=obs_mask)

        if self.norm_first:
            h = self.final_norm(h)

        out = self.out_proj(h).reshape(B, T, K, -1)

        #print("[DEBUG] missing_mask:", missing_mask.shape, missing_mask.dtype, torch.unique(missing_mask))
        #print("[DEBUG] after in_proj:", h.shape)
        #print("[DEBUG] flattened h:", h.shape)
        #print("[DEBUG] obs_mask:", obs_mask.shape, obs_mask.dtype, torch.unique(obs_mask))

        return out