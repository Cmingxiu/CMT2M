import torch
import torch.nn as nn
import numpy as np
# from networks.layers import *
import torch.nn.functional as F
import clip
from einops import rearrange, repeat
import math
from random import random
from tqdm.auto import tqdm
from typing import Callable, Optional, List, Dict
from copy import deepcopy
from functools import partial
from models.mask_transformer.tools import *
from torch.distributions.categorical import Categorical

class InputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        # [bs, ntokens, input_feats]
        x = x.permute((1, 0, 2)) # [seqen, bs, input_feats]
        # print(x.shape)
        x = self.poseEmbedding(x)  # [seqlen, bs, d]
        return x

class PositionalEncoding(nn.Module):
    #Borrow from MDM, the same as above, but add dropout, exponential may improve precision
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1) #[max_len, 1, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x):
        # not used in the final model
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)

class OutputProcess_Bert(nn.Module):
    def __init__(self, out_feats, latent_dim):
        super().__init__()
        self.dense = nn.Linear(latent_dim, latent_dim)
        self.transform_act_fn = F.gelu
        self.LayerNorm = nn.LayerNorm(latent_dim, eps=1e-12)
        self.poseFinal = nn.Linear(latent_dim, out_feats) #Bias!

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        output = self.poseFinal(hidden_states)  # [seqlen, bs, out_feats]
        output = output.permute(1, 2, 0)  # [bs, c, seqlen]
        return output

class OutputProcess(nn.Module):
    def __init__(self, out_feats, latent_dim):
        super().__init__()
        self.dense = nn.Linear(latent_dim, latent_dim)
        self.transform_act_fn = F.gelu
        self.LayerNorm = nn.LayerNorm(latent_dim, eps=1e-12)
        self.poseFinal = nn.Linear(latent_dim, out_feats) #Bias!

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        output = self.poseFinal(hidden_states)  # [seqlen, bs, out_feats]
        output = output.permute(1, 2, 0)  # [bs, e, seqlen]
        return output
    


# =========================
# Haar DWT / iDWT helpers
# =========================

def _pad_to_even_L(x: torch.Tensor, mask: torch.Tensor | None):
    """
    Ensure sequence length L is even by padding 1 token at end if needed.
    x:    [L, B, D]
    mask: [B, L]  True=PAD
    """
    L, B, D = x.shape
    if (L % 2) == 0:
        return x, mask, 0

    # replicate last token to keep continuity
    x_pad = torch.cat([x, x[-1:, ...]], dim=0)  # [L+1, B, D]

    if mask is not None:
        pad_col = torch.ones((mask.size(0), 1), device=mask.device, dtype=mask.dtype)  # True=PAD
        mask_pad = torch.cat([mask, pad_col], dim=1)  # [B, L+1]
    else:
        mask_pad = None

    return x_pad, mask_pad, 1


def downsample_padmask_by2(mask: torch.Tensor | None):
    """
    For DWT low/high at length L/2, each token depends on (2i, 2i+1).
    Conservative rule: if either is PAD, the downsampled token is PAD.
    mask: [B, L] -> [B, L/2]
    """
    if mask is None:
        return None
    m0 = mask[:, 0::2]
    m1 = mask[:, 1::2]
    return (m0 | m1)


def haar_dwt_1d(x: torch.Tensor):
    """
    Single-level Haar DWT along length dimension.
    x: [L, B, D] with even L
    return low, high: [L/2, B, D]
    """
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    even = x[0::2, ...]
    odd  = x[1::2, ...]
    low  = (even + odd) * inv_sqrt2
    high = (even - odd) * inv_sqrt2
    return low, high


def haar_idwt_1d(low: torch.Tensor, high: torch.Tensor):
    """
    Single-level Haar iDWT.
    low/high: [L/2, B, D]
    return:   [L, B, D]
    """
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    even = (low + high) * inv_sqrt2
    odd  = (low - high) * inv_sqrt2

    L2, B, D = low.shape
    out = torch.empty((L2 * 2, B, D), device=low.device, dtype=low.dtype)
    out[0::2, ...] = even
    out[1::2, ...] = odd
    return out


# ======================================
# Multi-level DWT Attention (learnable)
# ======================================

class MultiLevelDWTAttention(nn.Module):
    """
    Multi-level Haar DWT attention branch.
    - Decompose x by Haar DWT for `levels` times on low band.
    - At each level: apply separate MHA on low/high bands.
    - Reconstruct back to original length via iDWT (reverse order).
    Input/Output: x [L, B, D]
    """
    def __init__(self, dim: int, num_heads: int, levels: int = 2,
                 attn_dropout: float = 0.0, proj_dropout: float = 0.0):
        super().__init__()
        assert levels >= 1
        self.dim = dim
        self.levels = levels
        self.attn_high = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads, dropout=attn_dropout, batch_first=False)
            for _ in range(levels)
        ])

        self.drop = nn.Dropout(proj_dropout)

        self.low_fuse_gates = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.Sigmoid())
            for _ in range(max(levels - 1, 0))
        ])

    def _run_attn(self, attn: nn.MultiheadAttention, x: torch.Tensor, kpm: torch.Tensor | None):
        y, _ = attn(x, x, x, key_padding_mask=kpm)
        return self.drop(y)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None):
        # store per-level: pads, lows, highs
        pads = []
        lows = []
        highs = []
        masks = []

        cur = x
        cur_mask = key_padding_mask  # [B, L], True=PAD

        # ---- decomposition + attention per band ----
        for lv in range(self.levels):
            cur, cur_mask, pad = _pad_to_even_L(cur, cur_mask)
            pads.append(pad)

            low, high = haar_dwt_1d(cur)          # [L/2, B, D]
            m_next = downsample_padmask_by2(cur_mask)  # [B, L/2]

            # low_a  = self._run_attn(self.attn_low[lv],  low,  m_next)
            low_a  = low  # no attention on low band
            high_a = self._run_attn(self.attn_high[lv], high, m_next)

            lows.append(low_a)
            highs.append(high_a)
            masks.append(m_next)

            cur = low_a
            cur_mask = m_next

        # ---- reconstruction (reverse) ----
        rec_low = lows[-1]  # deepest low

        for lv in reversed(range(self.levels)):
            rec = haar_idwt_1d(rec_low, highs[lv])  # length doubles
            if pads[lv] == 1:
                rec = rec[:-1, ...]                 # remove padding at this level

            if lv == 0:
                return rec  # back to original scale

            # fuse with stored low at previous level (lv-1)
            low_prev = lows[lv - 1]
            g = self.low_fuse_gates[lv - 1](low_prev)
            rec_low = g * low_prev + rec


# =========================
# DiTBlock (full code)
# =========================

class DiTBlock(nn.Module):
    """
    DiT-style Block with:
      - adaLN-style motion->(scale,shift) to modulate cond, then fuse into tokens
      - Full-token attention branch
      - Multi-level DWT attention branch (levels configurable)
      - Fuse(full, dwt_recon) -> residual
      - MLP with optional adaLN fusion

    x:    [L, B, D]
    cond: [B, D]
    key_padding_mask: [B, L]  True=PAD
    """
    def __init__(self,
                 dim: int,
                 num_heads: int,
                 mlp_ratio: float = 4.0,
                 dropout: float = 0.0,
                 attn_dropout: float = 0.0,
                 use_adaLN: bool = True,
                 dwt_levels: int = 2):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.use_adaLN = use_adaLN
        self.dwt_levels = dwt_levels

        # ---- Attention part ----
        self.norm1 = nn.LayerNorm(dim)

        # Full-token attention
        self.attn_full = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=attn_dropout,
            batch_first=False,
        )

        # DWT multi-level attention branch
        self.attn_dwt = MultiLevelDWTAttention(
            dim=dim,
            num_heads=num_heads,
            levels=dwt_levels,
            attn_dropout=attn_dropout,
            proj_dropout=dropout,
        )

        self.dropout1 = nn.Dropout(dropout)

        self.attn_fuse_gate = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.Sigmoid()
        )

        # ---- MLP part ----
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )

        if self.use_adaLN:
            self.motion_gate_attn = nn.Sequential(
                nn.Linear(dim, dim * 2),
            )
            self.motion_gate_mlp = nn.Sequential(
                nn.Linear(dim, dim * 2),
            )

    def fuse_motion_cond(self, x_norm: torch.Tensor, cond: torch.Tensor | None, which: str):
        """
        x_norm: [L, B, D]
        cond:   [B, D]
        return: [L, B, D]
        """
        if cond is None:
            return x_norm

        if which == "attn":
            gate = self.motion_gate_attn(x_norm)  # [L,B,2D]
        elif which == "mlp":
            gate = self.motion_gate_mlp(x_norm)   # [L,B,2D]
        else:
            raise ValueError(f"Unknown which={which}")

        scale, shift = gate.chunk(2, dim=-1)      # [L,B,D], [L,B,D]
        cond_mod = cond * (1.0 + scale) + shift   # broadcast cond [B,D] over [L,B,D]
        return x_norm + cond_mod

    def forward(self,
                x: torch.Tensor,
                key_padding_mask: torch.Tensor | None = None,
                cond: torch.Tensor | None = None):
        """
        x: [L,B,D]
        key_padding_mask: [B,L] True=PAD
        cond: [B,D]
        """
        # ---- Attention block ----
        x_norm = self.norm1(x)
        x_attn_in = self.fuse_motion_cond(x_norm, cond, which="attn") if self.use_adaLN else x_norm

        # Full-token attention
        attn_full, _ = self.attn_full(
            x_attn_in, x_attn_in, x_attn_in,
            key_padding_mask=key_padding_mask
        )
        attn_full = self.dropout1(attn_full)

        # DWT multi-level attention (back to L)
        attn_dwt = self.attn_dwt(
            x_attn_in,
            key_padding_mask=key_padding_mask
        )
        attn_dwt = self.dropout1(attn_dwt)

        # Fuse branches
        g = self.attn_fuse_gate(attn_full)     # [L,B,D]
        attn_fused = attn_full +  g* attn_dwt  # alternative: g*attn_full + (1-g)*attn_dwt

        # Residual
        x = x + attn_fused

        # ---- MLP block ----
        x_norm2 = self.norm2(x)
        x_mlp_in = self.fuse_motion_cond(x_norm2, cond, which="mlp") if self.use_adaLN else x_norm2
        x = x + self.mlp(x_mlp_in)

        return x

    
    
class DiTEncoder(nn.Module):
    """
    DiT Encoder: 多个 DiTBlock + 最后一个 LayerNorm
    forward(x, src_key_padding_mask, cond)
    """
    def __init__(self, dim, depth, num_heads, mlp_ratio=4.0,
                 dropout=0.0, attn_dropout=0.0, use_adaLN=True):
        super().__init__()
        self.blocks = nn.ModuleList([
            DiTBlock(
                dim=dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                attn_dropout=attn_dropout,
                use_adaLN=True,  # 仅第一层使用 adaLN
            )
            for i in range(depth)
        ])

    def forward(self, x, src_key_padding_mask=None, cond=None):
        # x: [L, B, D]; cond: [B, D]
        for blk in self.blocks:
            x = blk(x, key_padding_mask=src_key_padding_mask, cond=cond)
        return x
    

class MaskTransformer(nn.Module):
    def __init__(self, code_dim, cond_mode, latent_dim=256, ff_size=1024, num_layers=8,
                 num_heads=4, dropout=0.1, clip_dim=512, cond_drop_prob=0.1,
                 clip_version=None,codebook=None, opt=None, **kargs):
        super(MaskTransformer, self).__init__()
        print(f'latent_dim: {latent_dim}, ff_size: {ff_size}, nlayers: {num_layers}, nheads: {num_heads}, dropout: {dropout}')

        self.code_dim = code_dim
        self.latent_dim = latent_dim
        self.clip_dim = clip_dim
        self.dropout = dropout
        self.opt = opt

        self.cond_mode = cond_mode
        self.cond_drop_prob = cond_drop_prob

        if self.cond_mode == 'action':
            assert 'num_actions' in kargs
        self.num_actions = kargs.get('num_actions', 1)

        '''
        Preparing Networks
        '''
        self.input_process = InputProcess(self.code_dim, self.latent_dim)
        self.position_enc = PositionalEncoding(self.latent_dim, self.dropout)
        mlp_ratio = ff_size / latent_dim
        self.seqTransEncoder = DiTEncoder(
            dim=self.latent_dim,
            depth=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=dropout,
            use_adaLN=True,   # 开启 cond 调制
        )

        

        self.enc_action = partial(F.one_hot, num_classes=self.num_actions)

        # if self.cond_mode != 'no_cond':
        if self.cond_mode == 'text':
            self.cond_emb = nn.Linear(self.clip_dim, self.latent_dim)
        elif self.cond_mode == 'action':
            self.cond_emb = nn.Linear(self.num_actions, self.latent_dim)
        elif self.cond_mode == 'uncond':
            self.cond_emb = nn.Identity()
        else:
            raise KeyError("Unsupported condition mode!!!")


        _num_tokens = opt.num_tokens + 2  # two dummy tokens, one for masking, one for padding
        self.mask_id = opt.num_tokens
        self.pad_id = opt.num_tokens + 1

        self.output_process = OutputProcess_Bert(out_feats=opt.num_tokens, latent_dim=latent_dim)

        self.token_emb= nn.Embedding(_num_tokens, self.code_dim)

        self.apply(self.__init_weights)

        self.register_buffer(
            "codebook",
            torch.zeros(_num_tokens, code_dim),  # 会被后面覆盖
            persistent=True
        )
        if codebook is not None:
            self.load_codebook(codebook)

        '''
        Preparing frozen weights
        '''

        if self.cond_mode == 'text':
            print('Loading CLIP...')
            self.clip_version = clip_version
            self.clip_model = self.load_and_freeze_clip(clip_version)

        self.noise_schedule = cosine_schedule

    def load_codebook(self, codebook: torch.Tensor):
        """
        codebook: (num_codes, code_dim)，一般 = (opt.num_tokens, code_dim)
        将其拷贝到 self.codebook buffer 中，并在末尾补上 [MASK]/[PAD] 两个 0 向量。
        """
        assert codebook.dim() == 2
        c, d = codebook.shape
        assert d == self.code_dim, f"code_dim mismatch: {d} vs {self.code_dim}"
        assert c == self.opt.num_tokens, f"expect {self.opt.num_tokens} codes, got {c}"

        device = self.codebook.device
        codebook = codebook.to(device=device, dtype=self.codebook.dtype)

        pad_tokens = torch.zeros(2, d, device=device, dtype=self.codebook.dtype)
        full_codebook = torch.cat([codebook, pad_tokens], dim=0)  # (num_tokens+2, d)

        with torch.no_grad():
            self.codebook.data.copy_(full_codebook)

        print("Codebook buffer initialized (frozen).")

    def __init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def parameters_wo_clip(self):
        return [p for name, p in self.named_parameters() if not name.startswith('clip_model.')]

    def load_and_freeze_clip(self, clip_version):
        clip_model, clip_preprocess = clip.load(clip_version, device='cpu',
                                                jit=False)  # Must set jit=False for training
        # Added support for cpu
        if str(self.opt.device) != "cpu":
            clip.model.convert_weights(
                clip_model)  # Actually this line is unnecessary since clip by default already on float16
            # Date 0707: It's necessary, only unecessary when load directly to gpu. Disable if need to run on cpu

        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model

    def encode_text(self, raw_text):
        device = next(self.parameters()).device
        text = clip.tokenize(raw_text, truncate=True).to(device)
        feat_clip_text = self.clip_model.encode_text(text).float()
        return feat_clip_text

    def mask_cond(self, cond, force_mask=False):
        bs, d =  cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_drop_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_drop_prob).view(bs, 1)
            return cond * (1. - mask)
        else:
            return cond

    def trans_forward(self, motion_ids, cond, padding_mask, force_mask=False):
        """
        :param motion_ids: (b, seqlen)
        :param padding_mask: (b, seqlen), pad=True
        :param cond: (b, embed_dim) for text / action / uncond
        """
        # 1) 先做 dropout / masking
        cond = self.mask_cond(cond, force_mask=force_mask)    # (b, d_cond)

        # 2) token embedding
        x = F.embedding(motion_ids, self.codebook)         # (b, seqlen, code_dim)
        x = self.input_process(x)              # (seqlen, b, latent_dim)

        # 3) cond 映射到 latent_dim，并既用作 token、又用作 LN 调制
        cond_emb = self.cond_emb(cond)         # (b, latent_dim)
        cond_token = cond_emb.unsqueeze(0)     # (1, b, latent_dim)

        # 4) pos encoding
        x = self.position_enc(x)               # (seqlen, b, latent_dim)

        # 5) 把 cond token 拼到最前面
        xseq = torch.cat([cond_token, x], dim=0)  # (seqlen+1, b, latent_dim)

        # 6) padding mask 同样在前面加一个 False 给 cond token
        padding_mask = torch.cat(
            [torch.zeros_like(padding_mask[:, 0:1]), padding_mask],
            dim=1
        )                                       # (b, seqlen+1)

        # 7) DiTEncoder：把 cond_emb 传进去做 adaLN 调制
        #    输出仍是 [L, B, D]，我们丢掉索引 0 的 cond token
        output = self.seqTransEncoder(
            xseq,
            src_key_padding_mask=padding_mask,
            cond=cond_emb,                      # (b, latent_dim)
        )[1:]                                   # (seqlen, b, latent_dim)


        logits = self.output_process(output)    # (b, ntoken, seqlen)
        return logits



    def forward(self, ids, y, m_lens):
        '''
        :param ids: (b, n)
        :param y: raw text for cond_mode=text, (b, ) for cond_mode=action
        :m_lens: (b,)
        :return:
        '''

        bs, ntokens = ids.shape
        device = ids.device

        # Positions that are PADDED are ALL FALSE
        non_pad_mask = lengths_to_mask(m_lens, ntokens) #(b, n)
        ids = torch.where(non_pad_mask, ids, self.pad_id)

        force_mask = False
        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(y)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(y).to(device).float()
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(bs, self.latent_dim).float().to(device)
            force_mask = True
        else:
            raise NotImplementedError("Unsupported condition mode!!!")


        '''
        Prepare mask
        '''
        rand_time = uniform((bs,), device=device)
        rand_mask_probs = self.noise_schedule(rand_time)
        num_token_masked = (ntokens * rand_mask_probs).round().clamp(min=1)

        batch_randperm = torch.rand((bs, ntokens), device=device).argsort(dim=-1)
        # Positions to be MASKED are ALL TRUE
        mask = batch_randperm < num_token_masked.unsqueeze(-1)

        # Positions to be MASKED must also be NON-PADDED
        mask &= non_pad_mask

        # Note this is our training target, not input
        labels = torch.where(mask, ids, self.mask_id)

        x_ids = ids.clone()

        # Further Apply Bert Masking Scheme
        # Step 1: 10% replace with an incorrect token
        mask_rid = get_mask_subset_prob(mask, 0.1)
        rand_id = torch.randint_like(x_ids, high=self.opt.num_tokens)
        x_ids = torch.where(mask_rid, rand_id, x_ids)
        # Step 2: 90% x 10% replace with correct token, and 90% x 88% replace with mask token
        mask_mid = get_mask_subset_prob(mask & ~mask_rid, 0.88)

        # mask_mid = mask

        x_ids = torch.where(mask_mid, self.mask_id, x_ids)

        logits = self.trans_forward(x_ids, cond_vector, ~non_pad_mask, force_mask)
        ce_loss, pred_id, acc = cal_performance(logits, labels, ignore_index=self.mask_id)

        return ce_loss, pred_id, acc

    def forward_with_cond_scale(self,
                                motion_ids,
                                cond_vector,
                                padding_mask,
                                cond_scale=3,
                                force_mask=False):
        # bs = motion_ids.shape[0]
        # if cond_scale == 1:
        if force_mask:
            return self.trans_forward(motion_ids, cond_vector, padding_mask, force_mask=True)

        logits = self.trans_forward(motion_ids, cond_vector, padding_mask)
        if cond_scale == 1:
            return logits

        aux_logits = self.trans_forward(motion_ids, cond_vector, padding_mask, force_mask=True)

        scaled_logits = aux_logits + (logits - aux_logits) * cond_scale
        return scaled_logits

    @torch.no_grad()
    @eval_decorator
    def generate(self,
                 conds,
                 m_lens,
                 timesteps: int,
                 cond_scale: int,
                 temperature=1,
                 topk_filter_thres=0.9,
                 gsample=False,
                 force_mask=False
                 ):
        # print(self.opt.num_quantizers)
        # assert len(timesteps) >= len(cond_scales) == self.opt.num_quantizers

        device = next(self.parameters()).device
        seq_len = max(m_lens)
        batch_size = len(m_lens)

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(batch_size, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        padding_mask = ~lengths_to_mask(m_lens, seq_len)
        # print(padding_mask.shape, )

        # Start from all tokens being masked
        ids = torch.where(padding_mask, self.pad_id, self.mask_id)
        scores = torch.where(padding_mask, 1e5, 0.)
        starting_temperature = temperature

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            # 0 < timestep < 1
            rand_mask_prob = self.noise_schedule(timestep)  # Tensor

            '''
            Maskout, and cope with variable length
            '''
            # fix: the ratio regarding lengths, instead of seq_len
            num_token_masked = torch.round(rand_mask_prob * m_lens).clamp(min=1)  # (b, )

            # select num_token_masked tokens with lowest scores to be masked
            sorted_indices = scores.argsort(
                dim=1)  # (b, k), sorted_indices[i, j] = the index of j-th lowest element in scores on dim=1
            ranks = sorted_indices.argsort(dim=1)  # (b, k), rank[i, j] = the rank (0: lowest) of scores[i, j] on dim=1
            is_mask = (ranks < num_token_masked.unsqueeze(-1))
            ids = torch.where(is_mask, self.mask_id, ids)

            '''
            Preparing input
            '''
            # (b, num_token, seqlen)
            logits = self.forward_with_cond_scale(ids, cond_vector=cond_vector,
                                                  padding_mask=padding_mask,
                                                  cond_scale=cond_scale,
                                                  force_mask=force_mask)

            logits = logits.permute(0, 2, 1)  # (b, seqlen, ntoken)
            # print(logits.shape, self.opt.num_tokens)
            # clean low prob token
            filtered_logits = top_k(logits, topk_filter_thres, dim=-1)

            '''
            Update ids
            '''
            # if force_mask:
            temperature = starting_temperature
            # else:
            # temperature = starting_temperature * (steps_until_x0 / timesteps)
            # temperature = max(temperature, 1e-4)
            # print(filtered_logits.shape)
            # temperature is annealed, gradually reducing temperature as well as randomness
            if gsample:  # use gumbel_softmax sampling
                # print("1111")
                pred_ids = gumbel_sample(filtered_logits, temperature=temperature, dim=-1)  # (b, seqlen)
            else:  # use multinomial sampling
                # print("2222")
                probs = F.softmax(filtered_logits / temperature, dim=-1)  # (b, seqlen, ntoken)
                # print(temperature, starting_temperature, steps_until_x0, timesteps)
                # print(probs / temperature)
                pred_ids = Categorical(probs).sample()  # (b, seqlen)

            # print(pred_ids.max(), pred_ids.min())
            # if pred_ids.
            ids = torch.where(is_mask, pred_ids, ids)

            '''
            Updating scores
            '''
            probs_without_temperature = logits.softmax(dim=-1)  # (b, seqlen, ntoken)
            scores = probs_without_temperature.gather(2, pred_ids.unsqueeze(dim=-1))  # (b, seqlen, 1)
            scores = scores.squeeze(-1)  # (b, seqlen)

            # We do not want to re-mask the previously kept tokens, or pad tokens
            scores = scores.masked_fill(~is_mask, 1e5)

        ids = torch.where(padding_mask, -1, ids)
        # print("Final", ids.max(), ids.min())
        return ids


    @torch.no_grad()
    @eval_decorator
    def edit(self,
             conds,
             tokens,
             m_lens,
             timesteps: int,
             cond_scale: int,
             temperature=1,
             topk_filter_thres=0.9,
             gsample=False,
             force_mask=False,
             edit_mask=None,
             padding_mask=None,
             ):

        assert edit_mask.shape == tokens.shape if edit_mask is not None else True
        device = next(self.parameters()).device
        seq_len = tokens.shape[1]

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(1, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        if padding_mask == None:
            padding_mask = ~lengths_to_mask(m_lens, seq_len)

        # Start from all tokens being masked
        if edit_mask == None:
            mask_free = True
            ids = torch.where(padding_mask, self.pad_id, tokens)
            edit_mask = torch.ones_like(padding_mask)
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            scores = torch.where(edit_mask, 0., 1e5)
        else:
            mask_free = False
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            ids = torch.where(edit_mask, self.mask_id, tokens)
            scores = torch.where(edit_mask, 0., 1e5)
        starting_temperature = temperature

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            # 0 < timestep < 1
            rand_mask_prob = 0.16 if mask_free else self.noise_schedule(timestep)  # Tensor

            '''
            Maskout, and cope with variable length
            '''
            # fix: the ratio regarding lengths, instead of seq_len
            num_token_masked = torch.round(rand_mask_prob * edit_len).clamp(min=1)  # (b, )

            # select num_token_masked tokens with lowest scores to be masked
            sorted_indices = scores.argsort(
                dim=1)  # (b, k), sorted_indices[i, j] = the index of j-th lowest element in scores on dim=1
            ranks = sorted_indices.argsort(dim=1)  # (b, k), rank[i, j] = the rank (0: lowest) of scores[i, j] on dim=1
            is_mask = (ranks < num_token_masked.unsqueeze(-1))
            # is_mask = (torch.rand_like(scores) < 0.8) * ~padding_mask if mask_free else is_mask
            ids = torch.where(is_mask, self.mask_id, ids)

            '''
            Preparing input
            '''
            # (b, num_token, seqlen)
            logits = self.forward_with_cond_scale(ids, cond_vector=cond_vector,
                                                  padding_mask=padding_mask,
                                                  cond_scale=cond_scale,
                                                  force_mask=force_mask)

            logits = logits.permute(0, 2, 1)  # (b, seqlen, ntoken)
            # print(logits.shape, self.opt.num_tokens)
            # clean low prob token
            filtered_logits = top_k(logits, topk_filter_thres, dim=-1)

            '''
            Update ids
            '''
            # if force_mask:
            temperature = starting_temperature
            # else:
            # temperature = starting_temperature * (steps_until_x0 / timesteps)
            # temperature = max(temperature, 1e-4)
            # print(filtered_logits.shape)
            # temperature is annealed, gradually reducing temperature as well as randomness
            if gsample:  # use gumbel_softmax sampling
                # print("1111")
                pred_ids = gumbel_sample(filtered_logits, temperature=temperature, dim=-1)  # (b, seqlen)
            else:  # use multinomial sampling
                # print("2222")
                probs = F.softmax(filtered_logits / temperature, dim=-1)  # (b, seqlen, ntoken)
                # print(temperature, starting_temperature, steps_until_x0, timesteps)
                # print(probs / temperature)
                pred_ids = Categorical(probs).sample()  # (b, seqlen)

            # print(pred_ids.max(), pred_ids.min())
            # if pred_ids.
            ids = torch.where(is_mask, pred_ids, ids)

            '''
            Updating scores
            '''
            probs_without_temperature = logits.softmax(dim=-1)  # (b, seqlen, ntoken)
            scores = probs_without_temperature.gather(2, pred_ids.unsqueeze(dim=-1))  # (b, seqlen, 1)
            scores = scores.squeeze(-1)  # (b, seqlen)

            # We do not want to re-mask the previously kept tokens, or pad tokens
            scores = scores.masked_fill(~edit_mask, 1e5) if mask_free else scores.masked_fill(~is_mask, 1e5)

        ids = torch.where(padding_mask, -1, ids)
        # print("Final", ids.max(), ids.min())
        return ids

    @torch.no_grad()
    @eval_decorator
    def edit_beta(self,
                  conds,
                  conds_og,
                  tokens,
                  m_lens,
                  cond_scale: int,
                  force_mask=False,
                  ):

        device = next(self.parameters()).device
        seq_len = tokens.shape[1]

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
                if conds_og is not None:
                    cond_vector_og = self.encode_text(conds_og)
                else:
                    cond_vector_og = None
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
            if conds_og is not None:
                cond_vector_og = self.enc_action(conds_og).to(device)
            else:
                cond_vector_og = None
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        padding_mask = ~lengths_to_mask(m_lens, seq_len)

        # Start from all tokens being masked
        ids = torch.where(padding_mask, self.pad_id, tokens)  # Do not mask anything

        '''
        Preparing input
        '''
        # (b, num_token, seqlen)
        logits = self.forward_with_cond_scale(ids,
                                              cond_vector=cond_vector,
                                              cond_vector_neg=cond_vector_og,
                                              padding_mask=padding_mask,
                                              cond_scale=cond_scale,
                                              force_mask=force_mask)

        logits = logits.permute(0, 2, 1)  # (b, seqlen, ntoken)

        '''
        Updating scores
        '''
        probs_without_temperature = logits.softmax(dim=-1)  # (b, seqlen, ntoken)
        tokens[tokens == -1] = 0  # just to get through an error when index = -1 using gather
        og_tokens_scores = probs_without_temperature.gather(2, tokens.unsqueeze(dim=-1))  # (b, seqlen, 1)
        og_tokens_scores = og_tokens_scores.squeeze(-1)  # (b, seqlen)

        return og_tokens_scores


class ResidualTransformer(nn.Module):

    def __init__(self, code_dim, cond_mode, latent_dim=256, ff_size=1024, num_layers=8, cond_drop_prob=0.1,
                 num_heads=4, dropout=0.1, clip_dim=512, shared_codebook=False, share_weight=False,
                 clip_version=None, opt=None, **kargs):
        super(ResidualTransformer, self).__init__()
        print(f'latent_dim: {latent_dim}, ff_size: {ff_size}, nlayers: {num_layers}, nheads: {num_heads}, dropout: {dropout}')


        self.code_dim = code_dim
        self.latent_dim = latent_dim
        self.clip_dim = clip_dim
        self.dropout = dropout
        self.opt = opt

        self.cond_mode = cond_mode
        # self.cond_drop_prob = cond_drop_prob

        if self.cond_mode == 'action':
            assert 'num_actions' in kargs
        self.num_actions = kargs.get('num_actions', 1)
        self.cond_drop_prob = cond_drop_prob

        '''
        Preparing Networks
        '''
        self.input_process = InputProcess(self.code_dim, self.latent_dim)
        self.position_enc = PositionalEncoding(self.latent_dim, self.dropout)

        mlp_ratio = ff_size / latent_dim
        self.seqTransEncoder = DiTEncoder(
            dim=self.latent_dim,
            depth=num_layers,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            attn_dropout=dropout,
            use_adaLN=True,   # 关键：使用 cond 做 adaLN 调制
        )

        self.encode_quant = partial(F.one_hot, num_classes=self.opt.num_quantizers)
        self.enc_action = partial(F.one_hot, num_classes=self.num_actions)

        self.quant_emb = nn.Linear(self.opt.num_quantizers, self.latent_dim)
        # if self.cond_mode != 'no_cond':
        if self.cond_mode == 'text':
            self.cond_emb = nn.Linear(self.clip_dim, self.latent_dim)
        elif self.cond_mode == 'action':
            self.cond_emb = nn.Linear(self.num_actions, self.latent_dim)
        else:
            raise KeyError("Unsupported condition mode!!!")


        _num_tokens = opt.num_tokens + 1  # one dummy tokens for padding
        self.pad_id = opt.num_tokens

        # self.output_process = OutputProcess_Bert(out_feats=opt.num_tokens, latent_dim=latent_dim)
        self.output_process = OutputProcess(out_feats=code_dim, latent_dim=latent_dim)

        if shared_codebook:
            token_embed = nn.Parameter(torch.normal(mean=0, std=0.02, size=(_num_tokens, code_dim)))
            self.token_embed_weight = token_embed.expand(opt.num_quantizers-1, _num_tokens, code_dim)
            if share_weight:
                self.output_proj_weight = self.token_embed_weight
                self.output_proj_bias = None
            else:
                output_proj = nn.Parameter(torch.normal(mean=0, std=0.02, size=(_num_tokens, code_dim)))
                output_bias = nn.Parameter(torch.zeros(size=(_num_tokens,)))
                # self.output_proj_bias = 0
                self.output_proj_weight = output_proj.expand(opt.num_quantizers-1, _num_tokens, code_dim)
                self.output_proj_bias = output_bias.expand(opt.num_quantizers-1, _num_tokens)

        else:
            if share_weight:
                self.embed_proj_shared_weight = nn.Parameter(torch.normal(mean=0, std=0.02, size=(opt.num_quantizers - 2, _num_tokens, code_dim)))
                self.token_embed_weight_ = nn.Parameter(torch.normal(mean=0, std=0.02, size=(1, _num_tokens, code_dim)))
                self.output_proj_weight_ = nn.Parameter(torch.normal(mean=0, std=0.02, size=(1, _num_tokens, code_dim)))
                self.output_proj_bias = None
                self.registered = False
            else:
                output_proj_weight = torch.normal(mean=0, std=0.02,
                                                  size=(opt.num_quantizers - 1, _num_tokens, code_dim))

                self.output_proj_weight = nn.Parameter(output_proj_weight)
                self.output_proj_bias = nn.Parameter(torch.zeros(size=(opt.num_quantizers, _num_tokens)))
                token_embed_weight = torch.normal(mean=0, std=0.02,
                                                  size=(opt.num_quantizers - 1, _num_tokens, code_dim))
                self.token_embed_weight = nn.Parameter(token_embed_weight)

        self.apply(self.__init_weights)
        self.shared_codebook = shared_codebook
        self.share_weight = share_weight

        self.register_buffer(
            "vq_codebooks",
            torch.zeros(self.opt.num_quantizers, self.opt.num_tokens + 1, self.code_dim),
            persistent=True,
        )
        self.use_vq_codebooks = False

        if self.cond_mode == 'text':
            print('Loading CLIP...')
            self.clip_version = clip_version
            self.clip_model = self.load_and_freeze_clip(clip_version)

    # def

    def mask_cond(self, cond, force_mask=False):
        bs, d =  cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_drop_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, device=cond.device) * self.cond_drop_prob).view(bs, 1)
            return cond * (1. - mask)
        else:
            return cond

    def __init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def parameters_wo_clip(self):
        return [p for name, p in self.named_parameters() if not name.startswith('clip_model.')]

    def load_and_freeze_clip(self, clip_version):
        clip_model, clip_preprocess = clip.load(clip_version, device='cpu',
                                                jit=False)  # Must set jit=False for training
        # Added support for cpu
        if str(self.opt.device) != "cpu":
            clip.model.convert_weights(
                clip_model)  # Actually this line is unnecessary since clip by default already on float16
            # Date 0707: It's necessary, only unecessary when load directly to gpu. Disable if need to run on cpu

        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model

    def encode_text(self, raw_text):
        device = next(self.parameters()).device
        text = clip.tokenize(raw_text, truncate=True).to(device)
        feat_clip_text = self.clip_model.encode_text(text).float()
        return feat_clip_text
    

    def load_vq_codebooks(self, codebooks):
        """
        codebooks:
            - Tensor: (num_q, num_tokens, code_dim)
            - 或 list/tuple，长度 = num_q，每个元素 (num_tokens, code_dim)

        num_q        = self.opt.num_quantizers
        num_tokens   = self.opt.num_tokens
        code_dim     = self.code_dim
        """
        if isinstance(codebooks, (list, tuple)):
            codebooks = torch.stack(codebooks, dim=0)  # (num_q, num_tokens, code_dim)

        assert codebooks.dim() == 3
        num_q, num_tokens, code_dim = codebooks.shape
        assert num_q == self.opt.num_quantizers
        assert num_tokens == self.opt.num_tokens
        assert code_dim == self.code_dim

        device = self.vq_codebooks.device
        dtype  = self.vq_codebooks.dtype
        codebooks = codebooks.to(device=device, dtype=dtype)

        # 在最后一行补一个 pad 行，对应 self.pad_id = opt.num_tokens
        pad_row = torch.zeros(num_q, 1, code_dim, device=device, dtype=dtype)
        full_codebooks = torch.cat([codebooks, pad_row], dim=1)  # (num_q, num_tokens+1, code_dim)

        with torch.no_grad():
            self.vq_codebooks.data.copy_(full_codebooks)

        self.use_vq_codebooks = True
        print("Loaded VQ codebooks (0..L-1), will use sum of 0..n-1 for residual prediction.")



    def q_schedule(self, bs, low, high):
        noise = uniform((bs,), device=self.opt.device)
        schedule = 1 - cosine_schedule(noise)
        return torch.round(schedule * (high - low)) + low

    def process_embed_proj_weight(self):
        if self.share_weight and (not self.shared_codebook):
            # if not self.registered:
            self.output_proj_weight = torch.cat([self.embed_proj_shared_weight, self.output_proj_weight_], dim=0)
            self.token_embed_weight = torch.cat([self.token_embed_weight_, self.embed_proj_shared_weight], dim=0)
                # self.registered = True

    def output_project(self, logits, qids):
        '''
        :logits: (bs, code_dim, seqlen)
        :qids: (bs)

        :return:
            -logits (bs, ntoken, seqlen)
        '''
        # (num_qlayers-1, num_token, code_dim) -> (bs, ntoken, code_dim)
        output_proj_weight = self.output_proj_weight[qids]
        # (num_qlayers, ntoken) -> (bs, ntoken)
        output_proj_bias = None if self.output_proj_bias is None else self.output_proj_bias[qids]

        output = torch.einsum('bnc, bcs->bns', output_proj_weight, logits)
        if output_proj_bias is not None:
            output = output + output_proj_bias.unsqueeze(-1)
        return output



    def trans_forward(self, motion_codes, qids, cond, padding_mask, force_mask=False):
        '''
        :param motion_codes: (b, seqlen, d)
        :padding_mask: (b, seqlen), all pad positions are TRUE else FALSE
        :param qids: (b), quantizer layer ids
        :param cond: (b, embed_dim) for text, (b, num_actions) for action
        :return:
            -logits: (b, num_token, seqlen)
        '''
        # print(self.use_vq_codebooks)
        cond = self.mask_cond(cond, force_mask=force_mask)

        # (b, seqlen, d) -> (seqlen, b, latent_dim)
        x = self.input_process(motion_codes)

        # (b, num_quantizer)
        q_onehot = self.encode_quant(qids).float().to(x.device)

        q_emb = self.quant_emb(q_onehot).unsqueeze(0)  # (1, b, latent_dim)
        cond = self.cond_emb(cond).unsqueeze(0)  # (1, b, latent_dim)

        x = self.position_enc(x)
        xseq = torch.cat([cond, q_emb, x], dim=0)  # (seqlen+2, b, latent_dim)

        padding_mask = torch.cat([torch.zeros_like(padding_mask[:, 0:2]), padding_mask], dim=1)  # (b, seqlen+2)
        output = self.seqTransEncoder(xseq, src_key_padding_mask=padding_mask, cond=cond)[2:]  # (seqlen, b, e)


        logits = self.output_process(output)
        return logits

    def forward_with_cond_scale(self,
                                motion_codes,
                                q_id,
                                cond_vector,
                                padding_mask,
                                cond_scale=3,
                                force_mask=False):
        bs = motion_codes.shape[0]
        # if cond_scale == 1:
        qids = torch.full((bs,), q_id, dtype=torch.long, device=motion_codes.device)
        if force_mask:
            logits = self.trans_forward(motion_codes, qids, cond_vector, padding_mask, force_mask=True)
            logits = self.output_project(logits, qids-1)
            return logits

        logits = self.trans_forward(motion_codes, qids, cond_vector, padding_mask)
        logits = self.output_project(logits, qids-1)
        if cond_scale == 1:
            return logits

        aux_logits = self.trans_forward(motion_codes, qids, cond_vector, padding_mask, force_mask=True)
        aux_logits = self.output_project(aux_logits, qids-1)

        scaled_logits = aux_logits + (logits - aux_logits) * cond_scale
        return scaled_logits

    def forward(self, all_indices, y, m_lens):
        bs, ntokens, num_quant_layers = all_indices.shape
        device = all_indices.device
        num_quant_layers = self.opt.num_quantizers

        non_pad_mask = lengths_to_mask(m_lens, ntokens)  # (b, n)
        q_non_pad_mask = repeat(non_pad_mask, 'b n -> b n q', q=num_quant_layers)
        all_indices = torch.where(q_non_pad_mask, all_indices, self.pad_id) #(b, n, q)

        # 随机采样要训练的量化层 n ∈ [1, num_quant_layers-1]
        active_q_layers = q_schedule(bs, low=1, high=num_quant_layers, device=device)  # 每个样本一个 n

        force_mask = False
        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(y)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(y).to(device).float()
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(bs, self.latent_dim).float().to(device)
            force_mask = True
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        # === 关键改动：用 VQ codebook 累加前 0..n-1 层的特征 ===
        if self.use_vq_codebooks:
            codes_per_layer = []
            for l in range(num_quant_layers):
                # 对第 l 层：拿 idx = all_indices[..., l]，用第 l 层 codebook 做 embedding
                idx_l = all_indices[:, :, l]                         # (b, n)
                emb_l = F.embedding(idx_l, self.vq_codebooks[l])     # (b, n, code_dim)
                codes_per_layer.append(emb_l)

            # (b, n, d, q)
            codes = torch.stack(codes_per_layer, dim=-1)
            # 在量化层维度上做前缀和：cum[l] = sum_{k=0..l} c_k
            cumsum_codes = torch.cumsum(codes, dim=-1)  # (b, n, d, q)

            # active_q_layers ∈ [1, q-1]，预测第 n 层 idx 时，要用 sum_{k=0..n-1} c_k
            # 即取 cumsum_codes[..., n-1]
            idx = (active_q_layers - 1).view(bs, 1, 1, 1) \
                                    .expand(-1, ntokens, self.code_dim, 1)  # (b, n, d, 1)
            history_sum = torch.gather(cumsum_codes, dim=3, index=idx).squeeze(-1)  # (b, n, code_dim)

        else:
            # 保留你之前的旧逻辑，兼容没加载 VQ codebook 的情况
            token_embed = repeat(self.token_embed_weight, 'q c d-> b c d q', b=bs)
            gather_indices = repeat(all_indices[..., :-1], 'b n q -> b n d q', d=token_embed.shape[2])
            all_codes = token_embed.gather(1, gather_indices)  # (b, n, d, q-1)
            cumsum_codes = torch.cumsum(all_codes, dim=-1)     # (b, n, d, q-1)

            active_indices = all_indices[torch.arange(bs), :, active_q_layers]  # (b, n)
            history_sum = cumsum_codes[torch.arange(bs), :, :, active_q_layers - 1]

        # 训练目标：第 n 层的 idx
        active_indices = all_indices[torch.arange(bs), :, active_q_layers]  # (b, n)

        logits = self.trans_forward(history_sum, active_q_layers, cond_vector, ~non_pad_mask, force_mask)
        logits = self.output_project(logits, active_q_layers-1)
        ce_loss, pred_id, acc = cal_performance(logits, active_indices, ignore_index=self.pad_id)

        return ce_loss, pred_id, acc

        
    @torch.no_grad()
    @eval_decorator
    def generate(self,
                 motion_ids,
                 conds,
                 m_lens,
                 temperature=1,
                 topk_filter_thres=0.9,
                 cond_scale=2,
                 num_res_layers=-1, # If it's -1, use all.
                 ):

        self.process_embed_proj_weight()

        device = next(self.parameters()).device
        seq_len = motion_ids.shape[1]
        batch_size = len(conds)

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(batch_size, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        padding_mask = ~lengths_to_mask(m_lens, seq_len)
        motion_ids = torch.where(padding_mask, self.pad_id, motion_ids)
        all_indices = [motion_ids]

        history_sum = None
        num_quant_layers = self.opt.num_quantizers if num_res_layers==-1 else num_res_layers+1

        for i in range(1, num_quant_layers):
            if self.use_vq_codebooks:
                if i == 1:
                    # 第 1 层：history_sum = c0[z0]
                    history_sum = F.embedding(motion_ids, self.vq_codebooks[0])  # (b, n, d)
                else:
                    # 第 i 层：在上一层的基础上加 c_{i-1}[z_{i-1}]
                    # 上一层刚预测的 idx 存在 motion_ids 里
                    emb_prev = F.embedding(motion_ids, self.vq_codebooks[i-1])
                    history_sum = history_sum + emb_prev
            else:
                # 原来的 token_embed_weight 逻辑
                token_embed = self.token_embed_weight[i-1]
                token_embed = repeat(token_embed, 'c d -> b c d', b=batch_size)
                gathered_ids = repeat(motion_ids, 'b n -> b n d', d=token_embed.shape[-1])
                history_sum = history_sum + token_embed.gather(1, gathered_ids) if history_sum is not None \
                            else token_embed.gather(1, gathered_ids)

            logits = self.forward_with_cond_scale(history_sum, i, cond_vector, padding_mask, cond_scale=cond_scale)
            logits = logits.permute(0, 2, 1)
            filtered_logits = top_k(logits, topk_filter_thres, dim=-1)
            pred_ids = gumbel_sample(filtered_logits, temperature=temperature, dim=-1)  # (b, seqlen)

            ids = torch.where(padding_mask, self.pad_id, pred_ids)
            motion_ids = ids
            all_indices.append(ids)

        all_indices = torch.stack(all_indices, dim=-1)
        # padding_mask = repeat(padding_mask, 'b n -> b n q', q=all_indices.shape[-1])
        # all_indices = torch.where(padding_mask, -1, all_indices)
        all_indices = torch.where(all_indices==self.pad_id, -1, all_indices)
        # all_indices = all_indices.masked_fill()
        return all_indices
    @torch.no_grad()
    @eval_decorator
    def edit(self,
            motion_ids,
            conds,
            m_lens,
            temperature=1,
            topk_filter_thres=0.9,
            cond_scale=2
            ):

        # print(self.opt.num_quantizers)
        # assert len(timesteps) >= len(cond_scales) == self.opt.num_quantizers
        self.process_embed_proj_weight()

        device = next(self.parameters()).device
        seq_len = motion_ids.shape[1]
        batch_size = len(conds)

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(batch_size, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        # token_embed = repeat(self.token_embed_weight, 'c d -> b c d', b=batch_size)
        # gathered_ids = repeat(motion_ids, 'b n -> b n d', d=token_embed.shape[-1])
        # history_sum = token_embed.gather(1, gathered_ids)

        # print(pa, seq_len)
        padding_mask = ~lengths_to_mask(m_lens, seq_len)
        # print(padding_mask.shape, motion_ids.shape)
        motion_ids = torch.where(padding_mask, self.pad_id, motion_ids)
        all_indices = [motion_ids]
        history_sum = 0

        for i in range(1, self.opt.num_quantizers):
            # print(f"--> Working on {i}-th quantizer")
            # Start from all tokens being masked
            # qids = torch.full((batch_size,), i, dtype=torch.long, device=motion_ids.device)
            token_embed = self.token_embed_weight[i-1]
            token_embed = repeat(token_embed, 'c d -> b c d', b=batch_size)
            gathered_ids = repeat(motion_ids, 'b n -> b n d', d=token_embed.shape[-1])
            history_sum += token_embed.gather(1, gathered_ids)

            logits = self.forward_with_cond_scale(history_sum, i, cond_vector, padding_mask, cond_scale=cond_scale)
            # logits = self.trans_forward(history_sum, qids, cond_vector, padding_mask)

            logits = logits.permute(0, 2, 1)  # (b, seqlen, ntoken)
            # clean low prob token
            filtered_logits = top_k(logits, topk_filter_thres, dim=-1)

            pred_ids = gumbel_sample(filtered_logits, temperature=temperature, dim=-1)  # (b, seqlen)

            # probs = F.softmax(filtered_logits, dim=-1)  # (b, seqlen, ntoken)
            # # print(temperature, starting_temperature, steps_until_x0, timesteps)
            # # print(probs / temperature)
            # pred_ids = Categorical(probs / temperature).sample()  # (b, seqlen)

            ids = torch.where(padding_mask, self.pad_id, pred_ids)

            motion_ids = ids
            all_indices.append(ids)

        all_indices = torch.stack(all_indices, dim=-1)
        # padding_mask = repeat(padding_mask, 'b n -> b n q', q=all_indices.shape[-1])
        # all_indices = torch.where(padding_mask, -1, all_indices)
        all_indices = torch.where(all_indices==self.pad_id, -1, all_indices)
        # all_indices = all_indices.masked_fill()
        return all_indices
