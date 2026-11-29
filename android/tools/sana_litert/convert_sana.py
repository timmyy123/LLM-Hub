"""SANA-Video to LiteRT (.tflite) chunks for AOT compilation on Snapdragon, MediaTek and Google Tensor NPUs.

Models:
  2b  Efficient-Large-Model/SANA-Video_2B_720p_diffusers (diffusers SanaVideoTransformer3DModel, LTX-2 VAE)
  5b  Efficient-Large-Model/SANA-Video_2.0_5B_720p_4step (NVlabs/Sana SanaVideo2_5B, LTX-2.3 VAE)

Static shapes (batch 1): latent tokens T = (W/32)*(H/32)*((F-1)/8+1), 300 caption tokens. The host computes the
timestep sinusoid (256 features), the RoPE cos/sin tables and the caption mask bias, and runs the Gemma-2 2B text
encoder; the graphs take projected latent tokens [1, T, 128] (channel-last, frame-major) and return the velocity
in the same layout.

2b: 4 chunks of 5 blocks. Chunk 0 also runs the patch, timestep and caption projections; chunk 3 the output head.
  chunk0(latent, t_freq, caption, mask, cos, sin) -> x, tmod, emb, context
  chunkN(x, tmod, context, mask, cos, sin) -> x
  chunk3(x, tmod, emb, context, mask, cos, sin) -> out
5b: 8 chunks of 4 layers. Attention Residuals aggregate the outputs of every 8-layer block, so the chunks pass the
  completed block outputs ("values") and the running partial block along:
  chunk0(latent, t_freq, caption, mask, cos_lin, sin_lin, cos_sm, sin_sm) -> x, y, t, t0, partial
  chunkC(values_0..values_{C//2}, [partial if C odd], y, t0, mask, cos_lin, sin_lin, cos_sm, sin_sm) -> partial
  chunk7(values_0..values_3, partial, y, t, t0, mask, cos_lin, sin_lin, cos_sm, sin_sm) -> out
  After an odd chunk the host appends its partial to values.

fp16 safety on NPUs: every RMSNorm/LayerNorm divides each row by its max |x| before squaring (scale-invariant), and
the linear attentions divide keys by T before summing over tokens (both attentions normalize the result, so the
output is unchanged).

Usage: convert_sana.py --model 2b|5b --root MODEL_DIR [--vae-root DIR] --out DIR [--parts chunk0,...,vae]
           [--width 512 --height 320 --frames 25] [--quant fp16|int8w] [--sana-code PATH]
"""
import argparse
import importlib
import logging
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT_TOKENS = 300
FLOOR = 1e-4  # smallest row max used as a divisor (float16 normal range starts at 6.1e-5)


def safe_rms(x, dim=-1, eps=1e-6):
    peak = x.abs().amax(dim, keepdim=True).clamp_min(FLOOR)
    xs = x / peak
    return xs * torch.rsqrt((xs * xs).mean(dim, keepdim=True) + eps)


def safe_layer_norm_forward(self, x):
    out = safe_rms(x - x.mean(-1, keepdim=True), -1, self.eps)
    if self.weight is not None:
        out = out * self.weight
    if self.bias is not None:
        out = out + self.bias
    return out


def patch_layer_norms(model):
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            module.forward = types.MethodType(safe_layer_norm_forward, module)


def rope(x, cos, sin):
    """Interleaved-pair rotation over the last dim; cos/sin broadcast to x[..., D/2]."""
    pairs = x.unflatten(-1, (-1, 2))
    x1, x2 = pairs[..., 0], pairs[..., 1]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def attention(q, k, v, bias=None):
    """q/k/v [B, H, N, D]; explicit softmax attention (no SDPA in the exported graph)."""
    scores = torch.matmul(q, k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if bias is not None:
        scores = scores + bias
    return torch.matmul(torch.softmax(scores, dim=-1), v)


def shape_info(width, height, frames):
    lf, lh, lw = (frames - 1) // 8 + 1, height // 32, width // 32
    return lf, lh, lw, lf * lh * lw


# ----------------------------------------------------------------------------------------------- 2B (diffusers)

def rope_3d(x, cos, sin):
    """rope() on one batch item, x [N, H, D], cos/sin [N, 1, D/2]: at most 4D and same-rank broadcasts. MediaTek's
    compiler plugin leaves 5D concats and mixed-rank broadcasts on the CPU, which splits a chunk into many partitions."""
    n, h, d = x.shape
    pairs = x.reshape(n, h, d // 2, 2)
    x1, x2 = pairs[..., 0], pairs[..., 1]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).reshape(n, h, d)


def linear_attn_2d(attn, x, cos, sin, inv_tokens):
    """SanaLinearAttnProcessor3_0 with real RoPE and keys divided by the token count, on one batch item: x [N, C],
    cos/sin [N, 1, D/2] -> [N, C]. Per head in 3D (see rope_3d); same values as the batched form."""
    n = x.shape[0]
    q = attn.norm_q(attn.to_q(x)).reshape(n, attn.heads, -1)  # [N, H, D]
    k = attn.norm_k(attn.to_k(x)).reshape(n, attn.heads, -1)
    v = attn.to_v(x).reshape(n, attn.heads, -1)
    q = F.relu(q)
    k = F.relu(k) * inv_tokens
    q_rot, k_rot = rope_3d(q, cos, sin), rope_3d(k, cos, sin)
    # H, D, N
    q, k, v = q.permute(1, 2, 0), k.permute(1, 2, 0), v.permute(1, 2, 0)
    q_rot, k_rot = q_rot.permute(1, 2, 0), k_rot.permute(1, 2, 0)
    z = 1.0 / (torch.matmul(k.sum(dim=-1, keepdim=True).transpose(-2, -1), q) + 1e-4)  # [H, 1, N]
    out = torch.matmul(torch.matmul(v, k_rot.transpose(-1, -2)), q_rot) * z  # [H, D, N]
    return attn.to_out[1](attn.to_out[0](out.reshape(-1, n).transpose(0, 1)))


def cross_attn_2d(attn, x, ctx, mask, res=1.0):
    """Cross-attention on one batch item: x [N, C], ctx [L, C], mask bias reshaped to [1, 1, L] -> [N, C]. x may be
    the residual times res (see block_2d): the query bias is scaled to match, and norm_q removes the common factor."""
    bias_q = None if attn.to_q.bias is None else attn.to_q.bias * res
    q = attn.norm_q(F.linear(x, attn.to_q.weight, bias_q)).reshape(x.shape[0], attn.heads, -1).transpose(0, 1)  # [H, N, D]
    k = attn.norm_k(attn.to_k(ctx)).reshape(ctx.shape[0], attn.heads, -1).transpose(0, 1)
    v = attn.to_v(ctx).reshape(ctx.shape[0], attn.heads, -1).transpose(0, 1)
    bias = None if mask is None else mask.reshape(1, 1, -1)
    out = attention(q, k, v, bias).transpose(0, 1).reshape(x.shape[0], -1)
    return attn.to_out[1](attn.to_out[0](out)) / attn.rescale_output_factor


def block_2d(block, x, ctx, mask, tmod, fhw, cos, sin, inv_tokens, res=1.0):
    """SanaVideoTransformerBlock.forward on one batch item in 2D: x [N, C], ctx [L, C], tmod [1, 1, 6C], cos/sin
    [N, 1, D/2]. Gates and shifts are [1, C], so every broadcast is same-rank and one-way: MediaTek's compiler plugin
    leaves mixed-rank or two-way broadcasts on the CPU, splitting the chunk into many partitions that fail to load.
    x may be the residual times res: every norm is scale-invariant, so only the added branches are scaled by res."""
    mods = block.scale_shift_table + tmod.reshape(6, -1)  # [6, C]
    shift_msa, scale_msa, gate_msa = mods[0:1], mods[1:2], mods[2:3]
    shift_mlp, scale_mlp, gate_mlp = mods[3:4], mods[4:5], mods[5:6]
    norm = block.norm1(x) * (1 + scale_msa) + shift_msa
    x = x + gate_msa * linear_attn_2d(block.attn1, norm, cos, sin, inv_tokens) * res
    x = x + cross_attn_2d(block.attn2, x, ctx, mask, res) * res
    norm = block.norm2(x) * (1 + scale_mlp) + shift_mlp
    ff = block.ff(norm.reshape(1, *fhw, -1)).reshape(x.shape[0], -1)
    return x + gate_mlp * ff * res


def load_2b(root, tokens):
    from diffusers import SanaVideoTransformer3DModel
    from diffusers.models.normalization import RMSNorm

    def rms_forward(self, x):
        out = safe_rms(x, -1, self.eps)
        if self.weight is not None:
            out = out * self.weight
        if getattr(self, "bias", None) is not None:
            out = out + self.bias
        return out

    RMSNorm.forward = rms_forward
    model = SanaVideoTransformer3DModel.from_pretrained(os.path.join(root, "transformer"), torch_dtype=torch.float32).eval()
    assert tuple(model.config.patch_size) == (1, 1, 1), model.config.patch_size
    patch_layer_norms(model)
    return model  # blocks run through block_2d


LAST_CHUNK_RESIDUAL = 0.125  # power of two: exact in float32


class Sana2BChunk(nn.Module):
    def __init__(self, model, start, end, first, last, fhw):
        super().__init__()
        self.model = model
        self.blocks = model.transformer_blocks[start:end]
        self.first, self.last, self.fhw = first, last, fhw
        self.inv_tokens = 1.0 / (fhw[0] * fhw[1] * fhw[2])
        if first:
            conv = model.patch_embedding
            self.patch = nn.Linear(conv.in_channels, conv.out_channels)
            self.patch.weight.data = conv.weight.data.flatten(1).clone()
            self.patch.bias.data = conv.bias.data.clone()

    def run_blocks(self, x, tmod, context, mask, cos, sin, res=1.0):
        n = cos.shape[0]
        cos, sin = cos.reshape(n, 1, -1), sin.reshape(n, 1, -1)
        x, ctx = x.reshape(n, -1) * res, context.reshape(context.shape[-2], -1)
        for block in self.blocks:
            x = block_2d(block, x, ctx, mask, tmod, self.fhw, cos, sin, self.inv_tokens, res)
        return x.reshape(1, n, -1)

    def forward(self, *args):
        m = self.model
        if self.first:
            latent, t_freq, caption, mask, cos, sin = args
            x = self.patch(latent)
            emb = m.time_embed.emb.timestep_embedder(t_freq)
            tmod = m.time_embed.linear(F.silu(emb)).view(1, 1, -1)
            emb = emb.view(1, 1, -1)
            context = m.caption_norm(m.caption_projection(caption))
            x = self.run_blocks(x, tmod, context, mask, cos, sin, res=LAST_CHUNK_RESIDUAL) * (1.0 / LAST_CHUNK_RESIDUAL)
            return x, tmod, emb, context
        if self.last:
            x, tmod, emb, context, mask, cos, sin = args
            # The residual passes float16's 65504 in the last blocks (~68000), which MediaTek's NPU turns into NaN.
            # Carried /8 here; norm_out is scale-invariant, so the output is the same.
            x = self.run_blocks(x, tmod, context, mask, cos, sin, res=LAST_CHUNK_RESIDUAL)
            return m.proj_out(m.norm_out(x, emb, m.scale_shift_table))
        x, tmod, context, mask, cos, sin = args
        # At 832x480 the residual reaches ~45000 between chunks and can pass float16's 65504 inside one: every chunk
        # carries it /8 inside and gives it back at its output.
        return self.run_blocks(x, tmod, context, mask, cos, sin, res=LAST_CHUNK_RESIDUAL) * (1.0 / LAST_CHUNK_RESIDUAL)


def sample_2b(model, index, count, tokens):
    dim = model.config.num_attention_heads * model.config.attention_head_dim
    half = model.config.attention_head_dim // 2
    r = lambda *s: torch.randn(*s) * 0.1
    shared = [torch.zeros(1, 1, 1, TEXT_TOKENS), r(tokens, half), r(tokens, half)]
    if index == 0:
        return tuple([r(1, tokens, model.config.in_channels), r(1, 256), r(1, TEXT_TOKENS, model.config.caption_channels)] + shared)
    if index == count - 1:
        return tuple([r(1, tokens, dim), r(1, 1, 6 * dim), r(1, 1, dim), r(1, TEXT_TOKENS, dim)] + shared)
    return tuple([r(1, tokens, dim), r(1, 1, 6 * dim), r(1, TEXT_TOKENS, dim)] + shared)


# ----------------------------------------------------------------------------------------------- 5B (NVlabs/Sana)

def import_sana_video2(code_root):
    """Imports diffusion.model.nets.sana_video2 without the repo's package __init__ files (mmcv, fla, datasets)."""
    sys.path.insert(0, code_root)
    for name, path in [("diffusion", "diffusion"), ("diffusion.model", "diffusion/model"),
                       ("diffusion.model.nets", "diffusion/model/nets"), ("diffusion.utils", "diffusion/utils")]:
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [os.path.join(code_root, path)]
            sys.modules[name] = package

    class Registry:
        def register_module(self, *a, **_):
            return a[0] if a and callable(a[0]) else (lambda f: f)

    builder = types.ModuleType("diffusion.model.builder")
    builder.MODELS = Registry()
    sys.modules["diffusion.model.builder"] = builder
    dist = types.ModuleType("diffusion.utils.dist_utils")
    dist.get_rank = lambda: 0
    sys.modules["diffusion.utils.dist_utils"] = dist
    logger = types.ModuleType("diffusion.utils.logger")
    logger.get_root_logger = lambda *a, **k: logging.getLogger("sana")
    sys.modules["diffusion.utils.logger"] = logger
    sv2 = importlib.import_module("diffusion.model.nets.sana_video2")
    blocks = importlib.import_module("diffusion.model.nets.sana_video2_blocks")
    sana_blocks = importlib.import_module("diffusion.model.nets.sana_blocks")
    norms = importlib.import_module("diffusion.model.norms")
    return sv2, blocks, sana_blocks, norms


def patch_5b(sv2, blocks, sana_blocks, norms, tokens):
    def rms_forward(self, x):
        shape = [1] * x.dim()
        shape[self.norm_dim] = -1
        return self.weight.view(*shape) * safe_rms(x, self.norm_dim, self.eps)

    norms.RMSNorm.forward = rms_forward
    sv2.DepthRMSNorm.forward = lambda self, x: safe_rms(x, -1, self.eps)

    def rope_channel_first(hidden, freqs):  # (B, H, D, T)
        cos, sin = freqs
        return rope(hidden.permute(0, 1, 3, 2), cos, sin).permute(0, 1, 3, 2)

    def rope_token_first(hidden, freqs):  # (B, T, H, D)
        cos, sin = freqs
        return rope(hidden.transpose(1, 2), cos, sin).transpose(1, 2)

    blocks._apply_rope_channel_first = rope_channel_first
    blocks._apply_rope_token_first = rope_token_first
    inv_tokens = 1.0 / tokens

    def linear_forward(self, x, rotary_emb=None, **_):
        batch, n, channels = x.shape
        q, k, v = self.qkv(x).reshape(batch, n, 3, channels).unbind(2)
        q = self.q_norm(q).transpose(-1, -2).reshape(batch, self.heads, self.dim, n)
        k = self.k_norm(k).transpose(-1, -2).reshape(batch, self.heads, self.dim, n)
        v = v.transpose(-1, -2).reshape(batch, self.heads, self.dim, n)
        q = rope_channel_first(q, rotary_emb)
        k = rope_channel_first(k, rotary_emb)
        beta = torch.sigmoid(self.beta_proj(x)).transpose(1, 2).unsqueeze(2)
        k_gated = k * (beta * inv_tokens)
        out = torch.matmul(torch.matmul(v, k_gated.transpose(-1, -2)), q)
        out = self.o_norm(out)
        out = out.reshape(batch, channels, n).permute(0, 2, 1)
        return self.proj(out * torch.sigmoid(self.output_gate(x)))

    def softmax_forward(self, x, rotary_emb=None, **_):
        batch, n, channels = x.shape
        q, k, v = self.qkv(x).reshape(batch, n, 3, channels).unbind(2)
        q = self.q_norm(q).reshape(batch, n, self.heads, self.dim).transpose(1, 2)
        k = self.k_norm(k).reshape(batch, n, self.heads, self.dim).transpose(1, 2)
        v = v.reshape(batch, n, self.heads, self.dim).transpose(1, 2)
        cos, sin = rotary_emb
        out = attention(rope(q, cos, sin), rope(k, cos, sin), v).transpose(1, 2).reshape(batch, n, channels)
        return self.proj(out * torch.sigmoid(self.output_gate(x)))

    def cross_forward(self, x, cond, mask=None):
        batch, n, channels = x.shape
        q = self.q_norm(self.q_linear(x)).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_linear(cond).view(batch, -1, 2, channels).unbind(2)
        k = self.k_norm(k).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        out = attention(q, k, v, mask).transpose(1, 2).reshape(batch, n, channels)
        return self.proj(out)

    def attend(self, projection, block_representations, partial_block=None):
        sources = block_representations + ([partial_block] if partial_block is not None else [])
        if len(sources) == 1:
            return sources[0]
        values = torch.stack(sources, dim=0)  # n, b, t, d
        logits = (self.key_norm(values) * projection.weight.view(1, 1, 1, -1)).sum(-1, keepdim=True)
        weights = torch.softmax(logits, dim=0)
        return (weights * values).sum(0)

    blocks.GatedLinearAttention.forward = linear_forward
    blocks.GatedSoftmaxAttention.forward = softmax_forward
    sana_blocks.MultiHeadCrossAttention.forward = cross_forward
    sv2.BlockAttentionResidual.attend = attend


def load_5b(root, code_root, tokens):
    sv2, blocks, sana_blocks, norms = import_sana_video2(code_root)
    patch_5b(sv2, blocks, sana_blocks, norms, tokens)
    with torch.device("meta"):
        model = sv2.SanaVideo2_5B(
            in_channels=128, caption_channels=2304, model_max_length=TEXT_TOKENS, linear_head_dim=128,
            softmax_head_dim=256, softmax_ratio=0.25, mlp_ratio=4.0, qk_norm=True, cross_norm=True,
            attn_res_block_size=8, y_norm=True, y_norm_scale_factor=0.01, use_pe=True, pos_embed_type="wan_rope")
    path = os.path.join(root, "checkpoints", "SANA_Video_2.0_5B_720p_4step.pth")
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    state = state.get("state_dict_ema", state)
    state = {(k[len("model."):] if k.startswith("model.") else k): v.float() if v.dtype == torch.bfloat16 else v
             for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if not k.startswith(("rope_", "pos_embed"))]
    assert not missing, f"missing weights: {missing[:10]}"
    print("5b loaded; unexpected keys:", unexpected[:5], flush=True)
    model.eval()
    patch_layer_norms(model)
    return model


class Sana5BChunk(nn.Module):
    LAYERS = 4

    def __init__(self, model, index, count):
        super().__init__()
        self.model, self.index, self.count = model, index, count
        self.start = index * self.LAYERS
        self.blocks = model.blocks[self.start:self.start + self.LAYERS]
        self.kinds = model.block_attention_types[self.start:self.start + self.LAYERS]
        if index == 0:
            conv = model.x_embedder.proj
            self.patch = nn.Linear(conv.in_channels, conv.out_channels)
            self.patch.weight.data = conv.weight.data.flatten(1).float().clone()
            self.patch.bias.data = conv.bias.data.float().clone()

    def layers(self, values, partial, y, t0, mask, rope_lin, rope_sm):
        res = self.model.attn_res
        for block, kind in zip(self.blocks, self.kinds):
            rotary = rope_sm if kind == "softmax" else rope_lin
            hidden = res.attend(res.attn_proj, values, partial)
            delta = block.forward_attn_sublayer(hidden, y, t0, mask=mask, rotary_emb=rotary)
            partial = delta if partial is None else partial + delta
            hidden = res.attend(res.mlp_proj, values, partial)
            partial = partial + block.forward_mlp_sublayer(hidden, t0)
        return partial

    def forward(self, *args):
        m = self.model
        tables = lambda c, s: (c.view(1, 1, c.shape[0], -1), s.view(1, 1, s.shape[0], -1))
        if self.index == 0:
            latent, t_freq, caption, mask, cos_l, sin_l, cos_s, sin_s = args
            x = self.patch(latent)
            t = m.t_embedder.mlp(t_freq)
            t0 = m.t_block(t)
            y = m.attention_y_norm(m.y_embedder.y_proj(caption))
            partial = self.layers([x], None, y, t0, mask, tables(cos_l, sin_l), tables(cos_s, sin_s))
            return x, y, t, t0, partial
        completed = self.index // 2 + 1
        values = list(args[:completed])
        rest = list(args[completed:])
        partial = rest.pop(0) if self.index % 2 else None
        if self.index == self.count - 1:
            y, t, t0, mask, cos_l, sin_l, cos_s, sin_s = rest
        else:
            y, t0, mask, cos_l, sin_l, cos_s, sin_s = rest
        partial = self.layers(values, partial, y, t0, mask, tables(cos_l, sin_l), tables(cos_s, sin_s))
        if self.index == self.count - 1:
            final = m.attn_res.attend(m.attn_res.final_proj, values + [partial])
            return m.final_layer(final, t)
        return partial


def sample_5b(model, index, count, tokens):
    dim = model.hidden_size
    r = lambda *s: torch.randn(*s) * 0.1
    rope_tables = [r(tokens, 64), r(tokens, 64), r(tokens, 128), r(tokens, 128)]
    mask = torch.zeros(1, 1, 1, TEXT_TOKENS)
    if index == 0:
        return tuple([r(1, tokens, 128), r(1, 256), r(1, TEXT_TOKENS, 2304), mask] + rope_tables)
    values = [r(1, tokens, dim) for _ in range(index // 2 + 1)]
    partial = [r(1, tokens, dim)] if index % 2 else []
    if index == count - 1:
        return tuple(values + partial + [r(1, TEXT_TOKENS, dim), r(1, dim), r(1, 6 * dim), mask] + rope_tables)
    return tuple(values + partial + [r(1, TEXT_TOKENS, dim), r(1, 6 * dim), mask] + rope_tables)


# ----------------------------------------------------------------------------------------------- LTX-2 VAE decoder
#
# MediaTek's NPU (MDLA/EDPA) only accepts tensors of rank <= 4 and Google Tensor's compiler fails on the 5-D VAE, so
# the decoder runs with frames as the batch dimension: every activation is [frames, channels, height, width]. A
# Conv3d with kt temporal taps becomes kt Conv2d over neighbouring frames (edge-replicated in time), summed, and the
# space/time upsampling uses rank-4 reshapes only. Input z: [latent_frames, 128, H/32, W/32] (frame-major, already
# un-normalized); output video: [frames, 3, H, W] in [-1, 1].

class FramesConv3d(nn.Module):
    """nn.Conv3d on [F, C, H, W] (stride 1 and no padding in time): one Conv2d per temporal tap."""

    def __init__(self, conv, causal):
        super().__init__()
        kt = conv.kernel_size[0]
        assert conv.stride[0] == 1 and conv.dilation[0] == 1 and conv.padding[0] == 0, conv
        self.before, self.after = (kt - 1, 0) if causal else ((kt - 1) // 2, (kt - 1) // 2)
        # Reflect padding is done by hand: litert lowers it to GATHER_ND/SELECT, which the Dimensity 9400/9300 NPUs
        # (and others) reject. Zero padding stays inside the convolution.
        self.reflect = conv.padding_mode == "reflect"
        self.pad = conv.padding[1:]
        self.taps = nn.ModuleList()
        for dt in range(kt):
            tap = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size[1:], stride=conv.stride[1:],
                            padding=(0, 0) if self.reflect else conv.padding[1:], dilation=conv.dilation[1:],
                            groups=conv.groups, bias=conv.bias is not None and dt == 0)
            tap.weight.data = conv.weight.data[:, :, dt].clone()
            if tap.bias is not None:
                tap.bias.data = conv.bias.data.clone()
            self.taps.append(tap)

    @staticmethod
    def reflect_pad(x, dim, p):
        """Reflect padding of p along dim (excluding the edge, like torch's 'reflect') with slices and a concat."""
        if p == 0:
            return x
        size = x.shape[dim]
        before = [x.narrow(dim, i, 1) for i in range(p, 0, -1)]
        after = [x.narrow(dim, size - 1 - i, 1) for i in range(1, p + 1)]
        return torch.cat(before + [x] + after, dim=dim)

    def forward(self, x):
        frames = x.shape[0]
        if self.reflect:
            x = self.reflect_pad(self.reflect_pad(x, 2, self.pad[0]), 3, self.pad[1])
        parts = [x[:1]] * self.before + [x] + [x[-1:]] * self.after
        padded = torch.cat(parts, dim=0) if len(parts) > 1 else x
        out = None
        for dt, tap in enumerate(self.taps):
            y = tap(padded[dt:dt + frames])
            out = y if out is None else out + y
        return out


def pixel_shuffle4(x, r, width_first=False):
    """[N, c*r*r, H, W] -> [N, c, H*r, W*r] with rank-4 ops only. Channel = c*r*r + i*r + j; i is the row offset
    and j the column offset, or the other way round with width_first (LTX's unpatchify order)."""
    n, channels, h, w = x.shape
    c = channels // (r * r)
    if width_first:
        x = x.reshape(n * c, r, r, h * w).permute(0, 2, 1, 3).reshape(n, channels, h, w)
    x = x.reshape(n * c * r, r, h, w).permute(0, 2, 3, 1).reshape(n * c * r, h, w * r)  # columns interleaved
    x = x.reshape(n * c, r, h, w * r).permute(0, 2, 1, 3)  # [n*c, h, r, w*r]
    return x.reshape(n, c, h * r, w * r)


def depth_to_space_frames(x, st, sh, sw):
    """[F, c*st*sh*sw, H, W] -> [F*st, c, H*sh, W*sw]; channel = c*st*sh*sw + pt*sh*sw + ph*sw + pw."""
    f, channels, h, w = x.shape
    c = channels // (st * sh * sw)
    if st > 1:
        x = x.reshape(f, c, st, sh * sw * h * w).permute(0, 2, 1, 3).reshape(f * st, c * sh * sw, h, w)
    if sh > 1 or sw > 1:
        assert sh == sw, (sh, sw)
        x = pixel_shuffle4(x, sh)
    return x


def convert_conv3d_modules(module, causal):
    """Replaces every nn.Conv3d below `module` with FramesConv3d."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv3d):
            setattr(module, name, FramesConv3d(child, causal))
        else:
            convert_conv3d_modules(child, causal)


def export_vae(vae_root, width, height, frames, path, quant):
    import diffusers.models.autoencoders.autoencoder_kl_ltx2 as ltx2
    from diffusers import AutoencoderKLLTX2Video

    vae = AutoencoderKLLTX2Video.from_pretrained(os.path.join(vae_root, "vae"), torch_dtype=torch.float32).eval()
    decoder = vae.decoder
    assert not decoder.is_causal, "the decoder is exported non-causal"
    lf, lh, lw, _ = shape_info(width, height, frames)
    z5 = torch.randn(1, 128, lf, lh, lw)
    reference = None
    if os.environ.get("SANA_VAE_CHECK"):  # diffusers' own decode, before any patching
        with torch.no_grad():
            reference = decoder(z5, None, causal=False)

    def causal_conv_forward(self, hidden_states, causal=True):
        return self.conv(hidden_states)  # FramesConv3d (non-causal, built below) pads in time itself

    def upsampler_forward(self, hidden_states, causal=True):
        st, sh, sw = self.stride
        if self.residual:
            residual = depth_to_space_frames(hidden_states, st, sh, sw)
            repeats = (st * sh * sw) // self.upscale_factor
            if repeats > 1:
                residual = torch.cat([residual] * repeats, dim=1)
            residual = residual[st - 1:]
        hidden_states = depth_to_space_frames(self.conv(hidden_states, causal=causal), st, sh, sw)[st - 1:]
        if self.residual:
            hidden_states = hidden_states + residual
        return hidden_states

    def decoder_forward(self, hidden_states, temb=None, causal=None):
        hidden_states = self.conv_in(hidden_states, causal=False)
        hidden_states = self.mid_block(hidden_states, temb, causal=False)
        for up_block in self.up_blocks:
            hidden_states = up_block(hidden_states, temb, causal=False)
        hidden_states = self.norm_out(hidden_states)
        assert self.time_embedder is None, "timestep-conditioned decoders are not exported"
        hidden_states = self.conv_out(self.conv_act(hidden_states), causal=False)
        assert self.patch_size_t == 1
        return pixel_shuffle4(hidden_states, self.patch_size, width_first=True)

    ltx2.LTX2VideoCausalConv3d.forward = causal_conv_forward
    ltx2.LTX2VideoUpsampler3d.forward = upsampler_forward
    ltx2.LTX2VideoDecoder3d.forward = decoder_forward
    ltx2.PerChannelRMSNorm.forward = lambda self, x, channel_dim=None: safe_rms(x, self.channel_dim, self.eps)

    patch_layer_norms(decoder)
    convert_conv3d_modules(decoder, causal=False)
    print("vae decoder params", sum(p.numel() for p in decoder.parameters()) / 1e9, "B", flush=True)

    class Decode(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = decoder

        def forward(self, z):
            return self.decoder(z, None, causal=False)

    z4 = z5[0].permute(1, 0, 2, 3).contiguous()
    if reference is not None:  # SANA_VAE_CHECK=1: rank-4 rewrite against diffusers' own decode
        with torch.no_grad():
            out = Decode()(z4)
        print("rank-4 vs diffusers max abs diff", (out - reference[0].permute(1, 0, 2, 3)).abs().max().item(), flush=True)
    export("decode", Decode(), (z4,), path, quant)


# ----------------------------------------------------------------------------------------------- export

def quant_config(kind):
    from litert_torch.generative.quantize import quant_recipes
    return {"fp16": quant_recipes.full_fp16_recipe, "int8w": quant_recipes.full_weight_only_recipe}[kind]()


class Rank4Outputs(torch.nn.Module):
    """Adds a leading dimension to every output, making SANA's rank-3 chunk outputs 4D. MediaTek's Neuron runtime
    rejects them otherwise ("NeuronCompilation_getOutputPaddedDimensions supports only 4D tensors"). Same values, so
    hosts can read them flat either way."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, *args):
        out = self.inner(*args)
        return tuple(o.unsqueeze(0) for o in out) if isinstance(out, tuple) else out.unsqueeze(0)


def export(name, model, sample, path, quant):
    import litert_torch
    print(f"converting {name} -> {path}", flush=True)
    with torch.inference_mode():
        litert_torch.signature(name, model.eval(), sample).convert(quant_config=quant_config(quant)).export(path)
    print(f"DONE {name} {os.path.getsize(path)} bytes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["2b", "5b"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--vae-root", help="folder holding vae/ (defaults to --root)")
    ap.add_argument("--sana-code", default=os.path.expanduser("~/sana/Sana"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--quant", default="fp16", choices=["fp16", "int8w"])
    ap.add_argument("--rank4-outputs", action="store_true", help="4D chunk outputs (needed for MediaTek)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    lf, lh, lw, tokens = shape_info(args.width, args.height, args.frames)
    count = 4 if args.model == "2b" else 8
    parts = args.parts.split(",") if args.parts else [f"chunk{i}" for i in range(count)] + ["vae"]
    tag = f"{args.width}x{args.height}x{args.frames}_{args.quant}"
    prefix = f"sana{args.model}"

    chunk_parts = [p for p in parts if p.startswith("chunk")]
    if chunk_parts:
        if args.model == "2b":
            model = load_2b(args.root, tokens)
            per = len(model.transformer_blocks) // count
        else:
            model = load_5b(args.root, args.sana_code, tokens)
        for part in chunk_parts:
            i = int(part[len("chunk"):])
            if args.model == "2b":
                chunk = Sana2BChunk(model, i * per, (i + 1) * per, i == 0, i == count - 1, (lf, lh, lw))
                sample = sample_2b(model, i, count, tokens)
            else:
                chunk = Sana5BChunk(model, i, count)
                sample = sample_5b(model, i, count, tokens)
            if args.rank4_outputs:
                chunk = Rank4Outputs(chunk)
            export(f"{prefix}_chunk{i}", chunk, sample, os.path.join(args.out, f"{prefix}_chunk{i}_{tag}.tflite"), args.quant)
            del chunk
        del model
    if "vae" in parts:
        export_vae(args.vae_root or args.root, args.width, args.height, args.frames,
                   os.path.join(args.out, f"{prefix}_vae_{tag}.tflite"), args.quant)


if __name__ == "__main__":
    main()
