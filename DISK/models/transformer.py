import torch
import torch.nn as nn
from torch.nn.init import xavier_uniform_
from omegaconf import DictConfig
from DISK.models.transformer_utils import EncoderLayer, Normalization, LearnablePositionalEncoding, \
    FixedPositionalEncoding
from DISK.models.distribution_head import NormalOutput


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
        # x_k shape: (Batch, Time, 3) for one keypoint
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
    def __init__(self, pk_encoder: PKEncoder, transformer_model: TransformerModel):
        super(HierarchicalDISK, self).__init__()
        self.pk_encoder = pk_encoder
        self.transformer_model = transformer_model

    def forward(self, x, missing_mask, keypoint_ids=None, **kwargs):
        # x shape: (Batch, Time, Keypoints, Channels)
        B, T, K, C = x.shape # get dimensions, with x being the input tensor of shape (Batch, Time, Keypoints, Channels)
        pk_latents = []
        for k in range(K):
            x_k = x[:, :, k, :] # (B, T, C) for keypoint k
            mask_k = missing_mask[:, :, k] # (B, T) for keypoint k
            latent_k = self.pk_encoder(x_k, mask_k) # (B, T, d_latent)
            pk_latents.append(latent_k)

        # concatenate latents from all keypoints along the feature dimension
        pk_latents_stacked = torch.stack(pk_latents, dim=2)  # (B, T, K, d_latent)

        # pass through the full transformer model for skeleton-level reasoning
        # input is (B, T, K, d_latent) and we will treat (T, K) as the sequence dimension for the transformer
        # d_latent is the feature dimension for each token, and we have T*K tokens per batch element
        output = self.transformer_model(pk_latents_stacked, missing_mask=missing_mask.view(B,T,K), keypoint_ids=keypoint_ids)
        return output