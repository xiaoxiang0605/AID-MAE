# ============================================================================
# AID-MAE - where each design choice is implemented
# We note that this py.file is intended for reviewer aid.
# Snippets are verbatim from the submitted MAE.py / Imputer.py / utils.py.
# ============================================================================

# ----------------------------------------------------------------------------
# Scaffold follows ReMasker. This drop is our adaptation for real missingness

# The loss has two terms over OBSERVED entries only: kept tokens (nask) and
# augmented-masked tokens (mask). Intrinsically missing entries are zeroed out
# of both, so the model is never asked to reconstruct values no one measured.

# MAE.py:329-337 and MAE.py:472
# ----------------------------------------------------------------------------
mask = torch.ones([N, L], device=x.device)
for i in range(N):
    mask[i, :len_keep[i]] = 0
mask = torch.gather(mask, dim=1, index=ids_restore)
nask = torch.ones([N, L], device=x.device) - mask
if self.training:
    mask[m < eps] = 0                                  # drop intrinsic missing

final_loss = (combined_loss * mask).sum() / (mask.sum() + eps) \
           + (combined_loss * nask).sum() / (nask.sum() + eps)


# ----------------------------------------------------------------------------
# (i) Adaptive token dropout — pad to batch maximum, not minimum.
# Each row keeps its own observed-and-unmasked length, then rows are padded up
# to the batch max so dense high-acuity patients are not cropped to the
# sparsest row. ReMasker/PMAE crop to the batch minimum.
# MAE.py:285-324
# ----------------------------------------------------------------------------
effective_lengths = (m > eps).sum(dim=1).float()
actual_masked = mask_binary.sum(dim=1).float()
len_keep = (effective_lengths - actual_masked).long()              
ids_keep_list = [ids_shuffle[i, :len_keep[i]] for i in range(N)]
max_len_keep = len_keep.max().item()
ids_keep_padded = [torch.cat([ids_keep_list[i],
                   torch.full((max_len_keep - len_keep[i],), L, device=x.device)],
                   dim=0) for i in range(N)]
ids_keep = torch.stack(ids_keep_padded, dim=0)


# ----------------------------------------------------------------------------
# (ii) Flexible feature sets — attention mask over padding.
# CLS attends everywhere; blocked/pad positions get -inf. Absent features are
# simply not fed, so records of different lengths/feature sets pass through
# unchanged (vs DuETT carrying explicit missing tokens). MAE.py:388-405
# ----------------------------------------------------------------------------
full_attn_mask = torch.zeros(B, seq_length, seq_length, device=x.device)
full_attn_mask[:, 0, :] = 1                            # CLS attends to all
full_attn_mask[:, :, 0] = 1                            # all attend to CLS
full_attn_mask[:, 1:, 1:] = position_attn_mask         # data-to-data
# ... (size-check branches omitted) ...
attention_weights_mask = torch.where(full_attn_mask == 0,
                                      float('-inf'), 0.0)


# ----------------------------------------------------------------------------
# # (iii) Proportional masking mechanism — w = a*logit(p_miss) + b
# (inverse-propensity schedule. The a!=0 reweighting is ablated in Table 5).
# Per feature, per batch: obs_freq = 1 - p_miss, so log((1-obs_freq)/obs_freq)
# is logit(p_miss). `a` sets reweighting direction; a=0 gives flat-rate masking.
# Our Demonstrated config uses a=0 , b=0.25. ReMasker masks at random. MAE.py:257-263
# ----------------------------------------------------------------------------
obs_freq_chunk = m_chunk.float().mean(dim=0)
logits_chunk = torch.log((1 - obs_freq_chunk + 1e-20) / (obs_freq_chunk + 1e-20))
proportional_weights = self.proportional_a * logits_chunk + self.proportional_b
chunk_weights = (obs_freq_chunk > 0.9999).float() * 0.0 \
              + (obs_freq_chunk <= 0.9999).float() * proportional_weights

# ----------------------------------------------------------------------------
# (iv) Learnable elapsed-time token — value + time embedding.
# Value and elapsed-time are each projected and summed into one token; a
# position counts as observed only if BOTH are present. ReMasker's MaskEmbed
# (utils.py:50) is value-only. utils.py:34-37 and MAE.py:373-374
# ----------------------------------------------------------------------------
val_embed = self.val_proj(vals)
time_embed = self.time_proj(times)
x = val_embed + time_embed                             # combined token

m_reshaped = m.view(m.shape[0], -1, 2)
m_combined = torch.min(m_reshaped, dim=2)[0]           # both value and time


# ----------------------------------------------------------------------------
# Where results come from
#   pretraining        run_mae_Disp_25_00125.py -> Imputer.py:171  (fit)
#   single-value recon Imputer.py:307  (transform)            [Table 9, Fig 6]
#   linear probing     Imputer.py:408  (extract_cls_token)    [Fig 2/5, Tab 4]
#   feature UMAP       Imputer.py:366 (extract_embeddings)    [Fig 3]
#   masking ablation   MAE.py:257-263 swept via run config    [Table 5]
#   fine-tuning  classification head (repo README; released camera-ready)  [Tab 2/7/8]
# ----------------------------------------------------------------------------