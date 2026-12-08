"""
Building blocks: Chronos-2's layers for chronos_disk (ChronosRMSNorm, ChronosRoPE, ChronosMHA,
ChronosFeedForward) and the original DISK transformer's layers (positional encodings, EncoderLayer).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import xavier_uniform_

from omegaconf import DictConfig
from einops import rearrange


def _get_attn_block(attn_type: str, d_model: int, num_heads: int):
    if attn_type == 'standard':
        return MultiHeadSelfAttention(d_model, num_heads)
    else:
        raise ValueError('Unknown attention type {}'.format(attn_type))


def _get_activation_fn(activation):
    if activation == "relu":
        return F.relu
    elif activation == "gelu":
        return F.gelu
    elif activation == "elu":
        return F.elu
    elif activation == "lrelu":
        return F.leaky_relu
    elif activation == "tanh":
        return F.tanh
    raise ValueError("Given activation ({}) not supported".format(activation))

class FixedPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000, device='cpu'):
        super(FixedPositionalEncoding, self).__init__()
        pos = torch.arange(max_len, dtype=torch.float32).reshape(-1, 1)
        pe = pos / torch.pow(10000, torch.arange(0, d_model, 2, dtype=torch.float32) / d_model)
        self.pe = torch.zeros((1, max_len, d_model)).to(device)
        self.pe[:, :, 0::2] = torch.sin(pe)
        self.pe[:, :, 1::2] = torch.cos(pe)

    def forward(self, x):
        return x + self.pe[:, :x.shape[1], :]


class LearnablePositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1024):
        super().__init__()
        self.positional_embedding = nn.Embedding(max_len, d_model)
        self.register_buffer('positions', torch.arange(max_len))

    def forward(self, x):
        return x + self.positional_embedding(self.positions)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, activation: str):
        super(FeedForward, self).__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.act = _get_activation_fn(activation)

    def forward(self, x):
        return self.linear2(self.act(self.linear1(x)))


class Normalization(nn.Module):
    def __init__(self, method, d_model):
        super().__init__()
        assert method in ["layer", "batch", "none"]
        if method == "layer":
            self.norm = nn.LayerNorm(d_model)
        elif method == "batch":
            self.norm = nn.BatchNorm1d(d_model)
        elif method == "none":
            self.norm = lambda x: x
        self.method = method

    def forward(self, x):
        # x.shape = [batch, seq, features]
        if self.method == "batch":
            return self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.norm(x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super(MultiHeadSelfAttention, self).__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        # Separate Q/K/V projections to use F.scaled_dot_product_attention, PyTorch's fused
        # attention — O(N) memory vs O(N²). In fp32 and/or with the float padding mask below it
        # runs the memory-efficient kernel, not FlashAttention (which needs fp16/bf16 and no
        # arbitrary float mask; checked with torch.nn.attention.sdpa_kernel on an RTX 5090).
        # Mathematically identical to nn.MultiheadAttention; avoids materialising
        # the full (B × H × S × S) attention weight matrix which OOMs at S=1680.
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, attn_mask=None, key_padding_mask=None):
        B, S, D = x.shape
        H, Hd = self.num_heads, self.head_dim

        Q = self.q_proj(x).view(B, S, H, Hd).transpose(1, 2)  # (B, H, S, Hd)
        K = self.k_proj(x).view(B, S, H, Hd).transpose(1, 2)
        V = self.v_proj(x).view(B, S, H, Hd).transpose(1, 2)

        # Convert key_padding_mask (B, S) bool → additive mask (B, 1, 1, S)
        # True = padding = should be ignored → -inf so softmax → 0
        sdpa_mask = None
        if key_padding_mask is not None:
            additive = torch.zeros(B, 1, 1, S, device=x.device, dtype=x.dtype)
            additive = additive.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), float('-inf'))
            sdpa_mask = additive
        if attn_mask is not None:
            sdpa_mask = sdpa_mask + attn_mask if sdpa_mask is not None else attn_mask

        # Fused kernel (memory-efficient on CUDA here: fp32 + float mask), never the S×S matrix in memory
        attn_out = F.scaled_dot_product_attention(Q, K, V, attn_mask=sdpa_mask,
                                                  dropout_p=0.0)  # (B, H, S, Hd)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(attn_out)

#############################################################################################################
### Each encoder layer contains:
# normalization layers (LayerNorm or BatchNorm)
# a self-attention block (MultiHeadSelfAttention)
# a feed-forward network (FeedForward)
#############################################################################################################

class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, dim_ff: int, num_heads: int,
                 activation: str = 'relu',
                 norm_first: bool = True,
                 norm: str = 'layer',
                 attn_type: str = 'standard'):
        super(EncoderLayer, self).__init__()
        self.d_model = d_model
        self.norm_first = norm_first

        self.norm1 = Normalization(method=norm, d_model=d_model)
        self.norm2 = Normalization(method=norm, d_model=d_model)
        self.self_attention = _get_attn_block(attn_type=attn_type, d_model=d_model, num_heads=num_heads)
        self.ffn = FeedForward(d_model, dim_ff, activation)

    def forward(self, x, key_padding_mask=None):
        if self.norm_first:
            x = x + self.self_attention(self.norm1(x), key_padding_mask=key_padding_mask)
            x = x + self.ffn(self.norm2(x))
        else:
            x = self.norm1(x + self.self_attention(x, key_padding_mask=key_padding_mask))
            x = self.norm2(x + self.ffn(x))

        return x


class CustomizedEncoderLayer(nn.Module):  # PreNorm
    def __init__(self, d_model: int, d_ff: int, num_heads: int, max_seq_len: int, n_keypoints: int, dropout: float,
                 activation: str = 'relu', norm: str = 'layer'):
        super(CustomizedEncoderLayer, self).__init__()
        self.norm1 = Normalization(method=norm, d_model=d_model)
        self.norm2 = Normalization(method=norm, d_model=d_model)
        self.norm3 = Normalization(method=norm, d_model=d_model)

        self.dropout = nn.Dropout(dropout)
        self.global_attention = nn.MultiheadAttention(d_model, num_heads, batch_first=True)

        self.d_model = d_model
        self.n_keypoints = n_keypoints
        self.max_seq_len = max_seq_len

        self.mha_t = nn.MultiheadAttention(d_model, num_heads, batch_first=True)  # for local attention

        self.ffn = FeedForward(d_model, d_ff, activation)

    def forward(self, x, key_padding_mask=None):
        # local attention (from "Long-Range Transformers for Dynamic Spatiotemporal Forecasting" paper)
        y = self.norm1(x)
        y = rearrange(y, "batch (len kp) dim -> (batch kp) len dim", kp=self.n_keypoints)
        attn_t, _ = self.mha_t(y, y, y, key_padding_mask)  # [kp * batch, len, d_model], weights have shape [kp * batch, len, len]
        attn_t = rearrange(attn_t, "(batch kp) len dim -> batch (len kp) dim", kp=self.n_keypoints)
        x = x + self.dropout(attn_t)

        y = self.norm2(x)
        attn_g, _ = self.global_attention(y, y, y)
        x = x + self.dropout(attn_g)

        x = x + self.dropout(self.ffn(self.norm3(x)))
        return x

class VanillaTransformer(nn.Module):  # is left here to compare with PyTorch implementation
    def __init__(self, input_size: int, output_size: int, max_seq_len: int, cfg: DictConfig, device: str = 'cpu'):
        super(VanillaTransformer, self).__init__()
        self.device = device
        self.d_model = cfg.network.d_model

        self.pos_encoder = FixedPositionalEncoding(d_model=self.d_model, device=device, max_len=max_seq_len).to(device)

        encoder_layer = nn.TransformerEncoderLayer(d_model=self.d_model,
                                                   nhead=cfg.network.num_heads,
                                                   dim_feedforward=cfg.network.dim_ff,
                                                   dropout=cfg.network.dropout,
                                                   activation=cfg.network.activation,
                                                   norm_first=cfg.network.norm_first,
                                                   batch_first=True
                                                   )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, cfg.network.num_layers).to(device)

        self.in_proj = nn.Linear(input_size, self.d_model, bias=True).to(device)
        self.out_linear = nn.Linear(self.d_model, output_size, bias=True).to(device)

        self.init_weights()

    def init_weights(self):
        for param in self.transformer_encoder.parameters():
            if param.dim() > 1:
                xavier_uniform_(param)

    def forward(self, input_tensor):
        out = self.in_proj(input_tensor)  # project first
        out = self.pos_encoder(out)        # then add positional encoding
        out = self.transformer_encoder(out)
        out = self.out_linear(out)
        return out

######## The following classes are for the Chronos2-style transformer, which uses RMSNorm and RoPE. ########
class ChronosRMSNorm(nn.Module):
    """
    Chronos2-style RMSNorm / LayerNorm variant.
    No mean subtraction, no bias.
    """
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states

class ChronosRoPE(nn.Module):
    """
    Rotary Position Embedding helper.
    """
    def __init__(self, dim: int, base: float = 10000):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

    @staticmethod
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    @staticmethod
    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q * cos) + (ChronosRoPE.rotate_half(q) * sin)
        k_embed = (k * cos) + (ChronosRoPE.rotate_half(k) * sin)
        return q_embed, k_embed

class ChronosMHA(nn.Module):
    """
    Chronos-style multi-head attention with optional RoPE.
    """
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        dropout: float = 0.0,
        use_rope: bool = True,
        rope_theta: float = 10000,
        qk_norm: bool = False,
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.use_rope = use_rope

        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)

        if use_rope:
            self.rope = ChronosRoPE(dim=self.head_dim, base=rope_theta)
        # network.qk_norm: an RMSNorm over each head's queries and keys (QK-norm, e.g. Dehghani et al. 2023,
        # Wortsman et al. 2023). The scores are not scaled by 1/sqrt(head_dim) (scale=1.0, as Chronos-2/T5), so
        # without it the query and key weights can grow until the softmax saturates -- what made the first
        # block's time attention diverge in long runs with normalizecube_stat=body. Off: the Chronos-2 attention.
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = ChronosRMSNorm(self.head_dim)
            self.k_norm = ChronosRMSNorm(self.head_dim)

    def _shape(self, x):
        return rearrange(x, "b s (h d) -> b h s d", h=self.num_heads, d=self.head_dim)

    def _unshape(self, x):
        return rearrange(x, "b h s d -> b s (h d)")

    def forward(self, hidden_states, mask, position_ids=None, output_attentions: bool = False):
        if self.use_rope:
            assert position_ids is not None, "position_ids must be provided when use_rope=True"

        q = self._shape(self.q(hidden_states))
        k = self._shape(self.k(hidden_states))
        v = self._shape(self.v(hidden_states))
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)

        if self.use_rope:
            cos, sin = self.rope(v, position_ids)
            q, k = ChronosRoPE.apply_rotary_pos_emb(q, k, cos, sin)

        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
            scale=1.0,
        )

        out = self._unshape(attn)
        return self.o(out)
    
class ChronosFeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, activation: str, dropout: float = 0.0):
        super().__init__()
        self.norm = ChronosRMSNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff, bias=False)
        self.linear2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.act = _get_activation_fn(activation)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.linear1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return residual + x