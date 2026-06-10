
from functools import partial

import torch
import numpy as np
import torch.nn as nn
import pandas as pd
from utils import MaskEmbed, get_1d_sincos_pos_embed, ActiveEmbed, CombinedEmbed
eps = 1e-6

from typing import Any, Callable, Dict, Optional, Set, Tuple, Type, Union, List

from torch.jit import Final

from timm.layers import Mlp, DropPath, use_fused_attn


class LayerScale(nn.Module):
    def __init__(
            self,
            dim: int,
            init_values: float = 1e-5,
            inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Attention(nn.Module):
    fused_attn: Final[bool]

    def __init__(
            self,
            dim: int,
            num_heads: int = 8,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            attn_drop: float = 0.,
            proj_drop: float = 0.,
            norm_layer: nn.Module = nn.LayerNorm,
    ) -> None:
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.fused_attn = use_fused_attn()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.q_norm(q), self.k_norm(k)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        if attn_mask is not None:
            if attn_mask.dim() == 3:  # [B, N, N]
                attn_mask = attn_mask.unsqueeze(1)  # [B, 1, N, N]
                attn = attn + attn_mask
            else:
                attn_mask = attn_mask.unsqueeze(1).unsqueeze(2)
                attn = attn.masked_fill(attn_mask == 0, float('-inf'))

        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
            self,
            dim: int,
            num_heads: int,
            mlp_ratio: float = 4.,
            qkv_bias: bool = False,
            qk_norm: bool = False,
            proj_drop: float = 0.,
            attn_drop: float = 0.,
            init_values: Optional[float] = None,
            drop_path: float = 0.,
            act_layer: nn.Module = nn.GELU,
            norm_layer: nn.Module = nn.LayerNorm,
            mlp_layer: nn.Module = Mlp,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_norm=qk_norm,
            attn_drop=attn_drop,
            proj_drop=proj_drop,
            norm_layer=norm_layer,
        )
        self.ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        self.norm2 = norm_layer(dim)
        self.mlp = mlp_layer(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=proj_drop,
        )
        self.ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x), attn_mask=attn_mask)))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


class MaskedAutoencoder(nn.Module):
    """Masked Autoencoder with Transformer backbone."""

    def __init__(self, rec_len=728, embed_dim=64, depth=4, num_heads=4,
                 decoder_embed_dim=64, decoder_depth=2, decoder_num_heads=4,
                 mlp_ratio=4., norm_layer=nn.LayerNorm, norm_field_loss=False, encode_func='linear',
                 use_proportional_masking=True, proportional_a=-0.05, proportional_b=0.5,
                 target_ratio=0.25):
        super().__init__()

        # Encoder
        if encode_func == 'active':
            self.mask_embed = ActiveEmbed(rec_len, embed_dim)
        else:
            self.mask_embed = CombinedEmbed(embed_dim=embed_dim, norm_layer=norm_layer)

        self.rec_len = rec_len
        self.effective_len = rec_len // 2 + (rec_len % 2)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pad_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.effective_len + 1, embed_dim), requires_grad=False)

        self.use_proportional_masking = use_proportional_masking
        self.proportional_a = proportional_a
        self.proportional_b = proportional_b
        self.target_ratio = target_ratio

        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)

        # Decoder
        self.decoder_embed = nn.Linear(embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, self.effective_len + 1, decoder_embed_dim), requires_grad=False)

        self.decoder_blocks = nn.ModuleList([
            Block(decoder_embed_dim, decoder_num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for i in range(decoder_depth)])

        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, 2, bias=True)  # predict [value, time]

        # Position-based attention mask
        self.position_attn_mask = torch.ones(self.effective_len, self.effective_len)

        vital_positions = get_vital_positions()

        if vital_positions:
            first_4_vaso_positions = []
            for vaso_idx in range(1, 5):
                if f"vaso_{vaso_idx}" in vital_positions:
                    first_4_vaso_positions.extend(vital_positions[f"vaso_{vaso_idx}"])

            last_vaso_positions = vital_positions.get("vaso_5", [])

            for pos_i in first_4_vaso_positions:
                for pos_j in last_vaso_positions:
                    if pos_i < self.effective_len and pos_j < self.effective_len:
                        self.position_attn_mask[pos_i, pos_j] = 0

        self.norm_field_loss = norm_field_loss
        self.initialize_weights()

    def initialize_weights(self):
        pos_embed = get_1d_sincos_pos_embed(self.pos_embed.shape[-1], self.effective_len, cls_token=True)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        decoder_pos_embed = get_1d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], self.effective_len, cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

        if hasattr(self.mask_embed, 'val_proj') and hasattr(self.mask_embed, 'time_proj'):
            val_weights = self.mask_embed.val_proj.weight.data
            torch.nn.init.xavier_uniform_(val_weights.view([val_weights.shape[0], -1]))

            time_weights = self.mask_embed.time_proj.weight.data
            torch.nn.init.xavier_uniform_(time_weights.view([time_weights.shape[0], -1]))
        elif hasattr(self.mask_embed, 'proj'):
            w = self.mask_embed.proj.weight.data
            torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))

        torch.nn.init.normal_(self.cls_token, std=.02)
        torch.nn.init.normal_(self.mask_token, std=.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def random_masking(self, x, m, mask_ratio, exclude_columns=[]):
        """
        Chunk-wise proportional masking.
        x: [N, L, D]
        m: [N, L], mask for combined value-time pairs
        """
        N, L, D = x.shape

        chunk_starts = torch.tensor([0, 50, 194, 314], device=x.device, dtype=torch.long)
        chunk_ends = torch.tensor([50, 194, 314, 364], device=x.device, dtype=torch.long)

        chunk_ends = torch.clamp(chunk_ends, max=L)
        valid_chunks = chunk_starts < L

        if self.use_proportional_masking and self.training:
            chunk_weights_list = []
            chunk_slices = []

            for i in range(len(chunk_starts)):
                if not valid_chunks[i]:
                    continue

                start_pos = chunk_starts[i].item()
                end_pos = chunk_ends[i].item()

                m_chunk = m[:, start_pos:end_pos]  # [N, chunk_length]
                chunk_slices.append((start_pos, end_pos, m_chunk))

                obs_freq_chunk = m_chunk.float().mean(dim=0)  # [chunk_length]

                logits_chunk = torch.log((1 - (obs_freq_chunk) + 1e-20) / (obs_freq_chunk + 1e-20))
                proportional_weights = self.proportional_a * logits_chunk + self.proportional_b

                chunk_weights = (obs_freq_chunk > 0.9999).float() * 0.0 + \
                                (obs_freq_chunk <= 0.9999).float() * proportional_weights
                chunk_weights_list.append(chunk_weights)

            mask_binary = torch.zeros_like(m, dtype=torch.bool)

            for chunk_idx, (chunk_weights, (start_pos, end_pos, m_chunk)) in enumerate(zip(chunk_weights_list, chunk_slices)):
                observed_mask = m_chunk > eps  # [N, chunk_length]

                weights_expanded = chunk_weights.unsqueeze(0).expand(N, -1)  # [N, chunk_length]

                masking_probs = weights_expanded * observed_mask.float()  # [N, chunk_length]

                random_draws = torch.rand(N, m_chunk.shape[1], device=x.device)

                mask_decisions = (random_draws < masking_probs) & observed_mask

                mask_binary[:, start_pos:end_pos] = mask_decisions

            noise = torch.rand(N, L, device=x.device)
            noise[m < eps] = 1
            noise[mask_binary] = 1

            effective_lengths = (m > eps).sum(dim=1).float()  # [N]
            actual_masked = mask_binary.sum(dim=1).float()    # [N]
            len_keep = (effective_lengths - actual_masked).long()

        elif not torch.is_tensor(mask_ratio):
            if self.training:
                effective_lengths = (m > eps).sum(dim=1).float()
                len_keep = torch.ceil(effective_lengths * (1 - mask_ratio)).long()
            else:
                len_keep = torch.ceil(torch.sum(m, dim=1)).long()

            noise = torch.rand(N, L, device=x.device)
            noise[m < eps] = 1

        else:
            mask_ratio = mask_ratio.to(x.device)
            if self.training:
                effective_lengths = (m > eps).sum(dim=1).float()
                avg_mask_ratio = (mask_ratio * m.float()).sum(dim=1) / (m.float().sum(dim=1) + eps)
                len_keep = torch.ceil(effective_lengths * (1 - avg_mask_ratio)).long()
            else:
                len_keep = torch.ceil(torch.sum(m, dim=1)).long()

            noise = torch.rand(N, L, device=x.device)
            noise[m < eps] = 1
            position_thresholds = mask_ratio.unsqueeze(0).expand(N, -1)
            mask_decisions = (noise < position_thresholds).float()
            noise = torch.where(m < eps, torch.ones_like(noise),
                                torch.where(mask_decisions > 0, torch.ones_like(noise), noise))

        if exclude_columns is not None and len(exclude_columns) > 0:
            noise[:, exclude_columns] = 0

        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep_list = [ids_shuffle[i, :len_keep[i]] for i in range(N)]
        max_len_keep = len_keep.max().item()
        ids_keep_padded = [torch.cat([ids_keep_list[i], torch.full((max_len_keep - len_keep[i],), L, device=x.device)], dim=0) for i in range(N)]
        ids_keep = torch.stack(ids_keep_padded, dim=0)

        x_padded = torch.cat([x, torch.zeros((N, 1, D), device=x.device)], dim=1)
        x_masked = torch.gather(x_padded, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones([N, L], device=x.device)
        for i in range(N):
            mask[i, :len_keep[i]] = 0

        mask = torch.gather(mask, dim=1, index=ids_restore)
        nask = torch.ones([N, L], device=x.device) - mask

        if self.training:
            mask[m < eps] = 0

        token_attn_mask = torch.zeros(N, max_len_keep, device=x.device)
        for i in range(N):
            token_attn_mask[i, :len_keep[i]] = 1

        if hasattr(self, 'position_attn_mask') and self.position_attn_mask is not None:
            base_pos_mask = self.position_attn_mask.to(x.device)
        else:
            base_pos_mask = torch.ones(L, L, device=x.device)

        batch_pos_masks = []

        for i in range(N):
            kept_indices = ids_keep[i, :len_keep[i]]
            sample_pos_mask = base_pos_mask.index_select(0, kept_indices).index_select(1, kept_indices)

            if sample_pos_mask.shape[0] < max_len_keep:
                pad_rows = torch.zeros(max_len_keep - sample_pos_mask.shape[0], sample_pos_mask.shape[1], device=x.device)
                sample_pos_mask = torch.cat([sample_pos_mask, pad_rows], dim=0)

            if sample_pos_mask.shape[1] < max_len_keep:
                pad_cols = torch.zeros(sample_pos_mask.shape[0], max_len_keep - sample_pos_mask.shape[1], device=x.device)
                sample_pos_mask = torch.cat([sample_pos_mask, pad_cols], dim=1)

            batch_pos_masks.append(sample_pos_mask)

        position_attn_mask = torch.stack(batch_pos_masks, dim=0)

        return x_masked, mask, nask, ids_restore, position_attn_mask, ids_shuffle

    def forward_encoder(self, x, m, mask_ratio=0.25, exclude_columns=[], vital_positions=None):
        x = self.mask_embed(x)

        x = x + self.pos_embed[:, 1:, :]

        m_reshaped = m.view(m.shape[0], -1, 2)  # [B, L/2, 2]
        m_combined = torch.min(m_reshaped, dim=2)[0]  # [B, L/2]

        x, mask, nask, ids_restore, position_attn_mask, ids_shuffle = self.random_masking(
            x, m_combined, mask_ratio, exclude_columns
        )

        cls_token = self.cls_token + self.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        B, seq_length, _ = x.shape
        data_length = seq_length - 1
        pos_mask_size = position_attn_mask.shape[-1]

        full_attn_mask = torch.zeros(B, seq_length, seq_length, device=x.device)

        full_attn_mask[:, 0, :] = 1
        full_attn_mask[:, :, 0] = 1

        if pos_mask_size == data_length:
            full_attn_mask[:, 1:, 1:] = position_attn_mask
        elif pos_mask_size < data_length:
            full_attn_mask[:, 1:pos_mask_size+1, 1:pos_mask_size+1] = position_attn_mask
            full_attn_mask[:, pos_mask_size+1:, pos_mask_size+1:] = 1
        elif pos_mask_size > data_length:
            full_attn_mask[:, 1:, 1:] = position_attn_mask[:, :data_length, :data_length]
        else:
            full_attn_mask[:, 1:, 1:] = 1

        attention_weights_mask = torch.where(
            full_attn_mask == 0,
            torch.tensor(float('-inf'), device=x.device),
            torch.tensor(0.0, device=x.device)
        )

        for blk in self.blocks:
            x = blk(x, attn_mask=attention_weights_mask)

        x = self.norm(x)

        return x, mask, nask, ids_restore, attention_weights_mask, ids_shuffle

    def forward_decoder(self, x, ids_restore):

        x = self.decoder_embed(x)

        mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], 1)

        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))  # unshuffle

        x = torch.cat([x[:, :1, :], x_], dim=1)  # append cls token

        x = x + self.decoder_pos_embed

        decoder_attn_mask = None
        if hasattr(self, 'position_attn_mask') and self.position_attn_mask is not None:
            B, seq_len, _ = x.shape

            decoder_attn_mask = torch.zeros(B, seq_len, seq_len, device=x.device)

            base_mask = self.position_attn_mask.to(x.device)  # [effective_len, effective_len]

            decoder_attn_mask[:, 1:, 1:] = torch.where(
                base_mask == 0,
                torch.tensor(float('-inf'), device=x.device),
                torch.tensor(0.0, device=x.device)
            )

            # CLS token attends to all and all attend to CLS
            # (already handled since decoder_attn_mask initialized with zeros)

        for blk in self.decoder_blocks:
            x = blk(x, attn_mask=decoder_attn_mask)

        x = self.decoder_norm(x)

        x = torch.tanh(self.decoder_pred(x)) / 2 + 0.5

        x = x[:, 1:, :]  # remove cls token

        return x

    def forward_loss(self, data, pred, mask, nask, time_weight=1.0):
        B, _, L = data.shape
        data_reshaped = data.squeeze(1).view(B, -1, 2)  # [B, L/2, 2]

        if self.norm_field_loss:
            for i in range(2):
                mean = data_reshaped[:, :, i].mean(dim=1, keepdim=True)
                var = data_reshaped[:, :, i].var(dim=1, keepdim=True)
                data_reshaped[:, :, i] = (data_reshaped[:, :, i] - mean) / (var + eps) ** .5

        value_loss = ((pred[:, :, 0] - data_reshaped[:, :, 0]) ** 2)
        time_loss = ((pred[:, :, 1] - data_reshaped[:, :, 1]) ** 2)

        combined_loss = value_loss

        final_loss = (combined_loss * mask).sum() / (mask.sum() + eps) + \
                     (combined_loss * nask).sum() / (nask.sum() + eps)

        return final_loss

    def forward(self, data, miss_idx, mask_ratio=0.5, exclude_columns=[], vital_positions=None):
        latent, mask, nask, ids_restore, _, ids_shuffle = self.forward_encoder(data, miss_idx, mask_ratio, exclude_columns, vital_positions)
        pred = self.forward_decoder(latent, ids_restore)  # [B, L/2, 2]
        loss = self.forward_loss(data, pred, mask, nask)
        return loss, pred, mask, nask

    def extract_latent_embeddings(self, data, miss_idx, mask_ratio=0.0, exclude_columns=[]):
        """Extract encoder embeddings."""
        latent, mask, nask, ids_restore, attn_mask = self.forward_encoder(data, miss_idx, mask_ratio, exclude_columns)
        return latent

    def extract_embeddings(self, data, miss_idx, mask_ratio=0.0, exclude_columns=[]):
        """Extract encoder embeddings with missing positions set to NaN."""
        latent, mask, nask, ids_restore, attn_mask, ids_shuffle = self.forward_encoder(data, miss_idx, mask_ratio, exclude_columns)

        mask_embed = torch.zeros(1, 1, latent.shape[-1], device=latent.device)
        mask_tokens = mask_embed.repeat(latent.shape[0], ids_restore.shape[1] + 1 - latent.shape[1], 1)

        x_ = torch.cat([latent[:, 1:, :], mask_tokens], dim=1)  # no cls token
        x = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, latent.shape[2]))  # unshuffle

        if isinstance(miss_idx, torch.Tensor):
            miss_idx = miss_idx.bool()
        else:
            miss_idx = torch.tensor(miss_idx, dtype=torch.bool)

        if hasattr(self, 'effective_len') and self.effective_len * 2 == miss_idx.shape[1]:
            batch_size = miss_idx.shape[0]
            miss_idx_reshaped = torch.zeros((batch_size, self.effective_len), dtype=torch.bool, device=miss_idx.device)

            for i in range(self.effective_len):
                val_idx = i * 2
                time_idx = i * 2 + 1
                miss_idx_reshaped[:, i] = miss_idx[:, val_idx] & miss_idx[:, time_idx]

            miss_idx = miss_idx_reshaped

        x_nan = x.clone()
        x_nan[~miss_idx] = float('nan')

        return x_nan, latent[:, 0, :]

    def extract_cls_token(self, data, miss_idx, mask_ratio=0.0, exclude_columns=[]):
        """
        Extract the CLS token embedding.

        Args:
            data: Input data tensor [B, 1, L]
            miss_idx: Missing value indicators [B, L]
            mask_ratio: Masking ratio (default 0.0 for inference)
            exclude_columns: Columns to exclude from masking

        Returns:
            cls_embeddings: CLS token embeddings [B, embed_dim]
        """
        latent, _, _, _, _, _ = self.forward_encoder(
            data, miss_idx, mask_ratio, exclude_columns
        )
        return latent[:, 0, :]  # [batch_size, embed_dim]


def mae_base(**kwargs):
    model = MaskedAutoencoder(
        embed_dim=16, depth=4, num_heads=4,
        decoder_embed_dim=16, decoder_depth=4, decoder_num_heads=4,
        mlp_ratio=2., norm_layer=partial(nn.LayerNorm, eps=eps), **kwargs)
    return model


def mae_medium(**kwargs):
    model = MaskedAutoencoder(
        embed_dim=32, depth=4, num_heads=4,
        decoder_embed_dim=32, decoder_depth=4, decoder_num_heads=4,
        mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=eps), **kwargs)
    return model


def mae_large(**kwargs):
    model = MaskedAutoencoder(
        embed_dim=64, depth=8, num_heads=8,
        decoder_embed_dim=64, decoder_depth=4, decoder_num_heads=4,
        mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=eps), **kwargs)
    return model


def get_vital_positions():
    """
    Get positions of vitals and vasopressors in the embedded sequence.
    Returns a dictionary mapping each vital/vaso to its positions.
    """
    positions = {}

    lab_start = 0
    lab_end = 50
    vital_number = 6
    vaso_number = 5

    vital_start = lab_end
    for vital_idx in range(vital_number):
        vital_positions = []
        for hour in range(24):
            pos = vital_start + vital_idx * 24 + hour
            vital_positions.append(pos)
        positions[f"vital_{vital_idx+1}"] = vital_positions

    vaso_start = vital_start + vital_number * 24
    for vaso_idx in range(vaso_number):
        vaso_positions = []
        for hour in range(24):
            pos = vaso_start + vaso_idx * 24 + hour
            vaso_positions.append(pos)
        positions[f"vaso_{vaso_idx+1}"] = vaso_positions

    return positions


if __name__ == '__main__':

    model = MaskedAutoencoder(
        rec_len=4, embed_dim=8, depth=1, num_heads=1,
        decoder_embed_dim=8, decoder_depth=1, decoder_num_heads=1,
        mlp_ratio=4., norm_layer=partial(nn.LayerNorm, eps=eps)
    )

    X = pd.DataFrame([[np.nan, 0.5, np.nan, 0.8]])
    X = torch.tensor(X.values, dtype=torch.float32)
    M = 1 - (1 * (np.isnan(X)))
    X = torch.nan_to_num(X)
    X = X.unsqueeze(dim=1)
    print(model.forward(X, M, 0.75))
