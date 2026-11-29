"""LTX-Video 2B 0.9.8 distilled to LiteRT (.tflite) for AOT compilation on MediaTek and Google Tensor NPUs.

Reuses the static-shape transformer rewrite from ../ltxv_qnn (ltxv_model.py: 4 chunks, host-side timestep and
RoPE tables) and the rank-5 VAE decoder rewrite (export_vae_onnx.py). Same inputs and outputs as the QNN
graphs, so the host-side loop in stable-diffusion.cpp stays the same.

FP16-safe norms: RMSNorm and LayerNorm square their input, and the transformer's residual stream exceeds
sqrt(65504) = 256, so a plain mean(x^2) overflows on float16 NPUs (Parakeet's LayerNorms had the same
problem). Each row is first divided by its own max |x|, which keeps mean(x^2) in [1/D, 1] and leaves the
result unchanged (norms are scale-invariant; only eps moves).

Usage: convert_litert.py --ckpt ltxv-2b-0.9.8-distilled.safetensors --out DIR
           [--parts chunk0,chunk1,chunk2,chunk3,vae] [--width 512 --height 320 --frames 25] [--quant fp16|int8w]
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ltxv_qnn"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import ltxv_model  # noqa: E402
from ltxv_model import Chunk, config_from_state_dict  # noqa: E402

CHUNKS = [(0, 7), (7, 14), (14, 21), (21, 28)]
TEXT_TOKENS = 128
FLOOR = 1e-4  # smallest row max used as the divisor (float16 normal range starts at 6.1e-5)


def safe_rms_norm(x, eps=1e-6):
    peak = x.abs().amax(-1, keepdim=True).clamp_min(FLOOR)
    xs = x / peak
    return xs * torch.rsqrt((xs * xs).mean(-1, keepdim=True) + eps)


def safe_layer_norm(x, eps=1e-6):
    centered = x - x.mean(-1, keepdim=True)
    return safe_rms_norm(centered, eps)


def head_forward(self, x, emb):
    # Row by row: [N, D] + [D]. One [1, 2, D] + [N, 1, D] add broadcasts both ways, which the MediaTek compiler
    # plugin leaves on the CPU, splitting chunk3 into two NPU partitions that fail to load.
    shift = emb + self.scale_shift_table[0]
    scale = emb + self.scale_shift_table[1]
    return self.proj_out(safe_layer_norm(x) * (1 + scale) + shift)


QK_SHRINK = 0.125  # q and k are each multiplied by this before q.k^T
LOGIT_FLOOR = -7000.0  # in shrunk units (x8 / sqrt(d)-scaled: far below anything softmax can still see)


def attention_forward(self, x, context=None, cos=None, sin=None, mask=None):
    """ltxv_model.Attention.forward with the softmax logits kept inside float16. Block 26's cross-attention q/k reach
    ~1200 (its norm weights are 26.9), so q.k^T reaches 1.4e6 and even the 1/sqrt(d)-scaled logits (~1.7e5) do not
    fit float16: MediaTek's NPU turns the whole chunk into NaN. Softmax only sees logits minus their row max, so this
    takes the scores from q/8 and k/8 (<= ~2.2e4), adds the mask in those units, subtracts the row max, floors what
    softmax would zero anyway, and only then scales to real logits. Same values in float32."""
    context = x if context is None else context
    q = self.q_norm(self.to_q(x))
    k = self.k_norm(self.to_k(context))
    v = self.to_v(context)
    if cos is not None:
        q = ltxv_model.apply_rope(q, cos, sin)
        k = ltxv_model.apply_rope(k, cos, sin)
    tq, tk = q.shape[0], k.shape[0]
    q = (q * QK_SHRINK).reshape(tq, self.heads, self.head_dim).transpose(0, 1)
    k = (k * QK_SHRINK).reshape(tk, self.heads, self.head_dim).transpose(0, 1)
    v = v.reshape(tk, self.heads, self.head_dim).transpose(0, 1)
    to_logits = (1.0 / math.sqrt(self.head_dim)) / (QK_SHRINK * QK_SHRINK)  # shrunk units -> real logits
    scores = torch.matmul(q, k.transpose(1, 2))
    if mask is not None:
        scores = scores + mask * (1.0 / to_logits)
    scores = (scores - scores.amax(-1, keepdim=True)).clamp_min(LOGIT_FLOOR) * to_logits
    out = torch.matmul(torch.softmax(scores, dim=-1), v).transpose(0, 1).reshape(tq, -1)
    return self.to_out[0](out)


# Block.forward and RMSNormW.forward look rms_norm up in the module's globals at call time.
ltxv_model.Attention.forward = attention_forward
ltxv_model.rms_norm = safe_rms_norm
ltxv_model.Head.forward = head_forward


class BatchOutputs(torch.nn.Module):
    """Adds a leading batch dimension to every output. MediaTek's Neuron runtime (SDK 8.2.26) reports an output buffer
    size multiplied by the first dimension for rank-2 outputs ([640, 2048] -> 3.36 GB), so LiteRT cannot allocate it;
    rank-3 outputs report the right size. Same values, so hosts can read them flat either way."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, *args):
        out = self.inner(*args)
        return tuple(o.unsqueeze(0) for o in out) if isinstance(out, tuple) else out.unsqueeze(0)


class Chunk0(torch.nn.Module):
    def __init__(self, chunk):
        super().__init__()
        self.chunk = chunk

    def forward(self, latent, t_freq, caption, mask, cos, sin):
        return self.chunk(latent, t_freq, caption, mask, cos, sin)


class ChunkMid(torch.nn.Module):
    def __init__(self, chunk):
        super().__init__()
        self.chunk = chunk

    def forward(self, x, tmod, context, mask, cos, sin):
        return self.chunk(x, tmod, context, mask, cos, sin)


class ChunkLast(torch.nn.Module):
    def __init__(self, chunk):
        super().__init__()
        self.chunk = chunk

    def forward(self, x, tmod, emb, context, mask, cos, sin):
        return self.chunk(x, tmod, emb, context, mask, cos, sin)


def chunk_inputs(index, tokens, cfg):
    dim = cfg["dim"]
    shared = [(1, TEXT_TOKENS), (tokens, dim // 2), (tokens, dim // 2)]  # mask, cos, sin
    if index == 0:
        shapes = [(tokens, cfg["in_channels"]), (tokens, 256), (TEXT_TOKENS, cfg["caption_channels"])] + shared
    elif index == len(CHUNKS) - 1:
        shapes = [(tokens, dim), (tokens, 6 * dim), (tokens, dim), (TEXT_TOKENS, dim)] + shared
    else:
        shapes = [(tokens, dim), (tokens, 6 * dim), (TEXT_TOKENS, dim)] + shared
    return tuple(torch.randn(*s) * 0.1 for s in shapes)


def quant_config(kind):
    from litert_torch.generative.quantize import quant_recipes
    if kind == "fp16":
        return quant_recipes.full_fp16_recipe()
    if kind == "int8w":
        return quant_recipes.full_weight_only_recipe()
    raise ValueError(kind)


def export(name, model, sample, path, quant):
    import litert_torch
    print(f"converting {name} -> {path}", flush=True)
    with torch.inference_mode():
        litert_torch.signature(name, model.eval(), sample).convert(quant_config=quant_config(quant)).export(path)
    print(f"DONE {name} {os.path.getsize(path)} bytes", flush=True)


def export_vae(ckpt, width, height, frames, path, quant):
    """VAE decoder with frames as the batch dimension (rank <= 4 everywhere: MediaTek's NPU rejects rank-5 tensors
    and Google Tensor's compiler fails on them). Inputs: z [latent_frames, 128, H/32, W/32] (frame-major, already
    un-normalized and noised on the host), temb [1] (0.05). Output: video [frames, 3, H, W] in [-1, 1]."""
    # diffusers 0.35's torchao integration fails to import next to litert_torch's torchao (NameError: logger).
    import diffusers.utils.import_utils as diffusers_imports
    diffusers_imports._torchao_available = False
    import export_vae_onnx as ev  # patches torch.Tensor.movedim on import
    from diffusers import AutoencoderKLLTXVideo
    import diffusers.models.autoencoders.autoencoder_kl_ltx as ltx
    from diffusers.models.normalization import RMSNorm
    sys.path.insert(0, os.path.join(HERE, "..", "sana_litert"))
    from convert_sana import FramesConv3d, convert_conv3d_modules, depth_to_space_frames, pixel_shuffle4

    def channel_mods(temb, table):
        """temb [1, k*C, 1, 1] + table [k, C] -> k tensors [1, C, 1, 1]."""
        k, c = table.shape
        mods = temb.reshape(k, c) + table
        return [mods[i].reshape(1, c, 1, 1) for i in range(k)]

    def embed(time_embedder, temb):
        out = time_embedder(timestep=temb.flatten(), resolution=None, aspect_ratio=None, batch_size=1,
                            hidden_dtype=torch.float32)
        return out.reshape(1, -1, 1, 1)

    def causal_conv_forward(self, hidden_states):
        return self.conv(hidden_states)  # FramesConv3d pads in time itself

    def resnet_forward(self, inputs, temb=None, generator=None):
        assert self.per_channel_scale1 is None and self.per_channel_scale2 is None, "noise injection is not exported"
        hidden_states = self.norm1(inputs.movedim(1, -1)).movedim(-1, 1)
        if self.scale_shift_table is not None:
            shift_1, scale_1, shift_2, scale_2 = channel_mods(temb, self.scale_shift_table)
            hidden_states = hidden_states * (1 + scale_1) + shift_1
        hidden_states = self.conv1(self.nonlinearity(hidden_states))
        hidden_states = self.norm2(hidden_states.movedim(1, -1)).movedim(-1, 1)
        if self.scale_shift_table is not None:
            hidden_states = hidden_states * (1 + scale_2) + shift_2
        hidden_states = self.conv2(self.dropout(self.nonlinearity(hidden_states)))
        if self.norm3 is not None:
            inputs = self.norm3(inputs.movedim(1, -1)).movedim(-1, 1)
        if self.conv_shortcut is not None:
            inputs = self.conv_shortcut(inputs)
        return hidden_states + inputs

    def upsampler_forward(self, hidden_states):
        st, sh, sw = self.stride
        if self.residual:
            residual = depth_to_space_frames(hidden_states, st, sh, sw)
            repeats = (st * sh * sw) // self.upscale_factor
            if repeats > 1:
                residual = torch.cat([residual] * repeats, dim=1)
            residual = residual[st - 1:]
        hidden_states = depth_to_space_frames(self.conv(hidden_states), st, sh, sw)[st - 1:]
        if self.residual:
            hidden_states = hidden_states + residual
        return hidden_states

    def mid_forward(self, hidden_states, temb=None, generator=None):
        if self.time_embedder is not None:
            temb = embed(self.time_embedder, temb)
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb, generator)
        return hidden_states

    def up_forward(self, hidden_states, temb=None, generator=None):
        if self.conv_in is not None:
            hidden_states = self.conv_in(hidden_states, temb, generator)
        if self.time_embedder is not None:
            temb = embed(self.time_embedder, temb)
        if self.upsamplers is not None:
            for upsampler in self.upsamplers:
                hidden_states = upsampler(hidden_states)
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states, temb, generator)
        return hidden_states

    def decoder_forward(self, hidden_states, temb=None):
        hidden_states = self.conv_in(hidden_states)
        if self.timestep_scale_multiplier is not None:
            temb = temb * self.timestep_scale_multiplier
        hidden_states = self.mid_block(hidden_states, temb)
        for up_block in self.up_blocks:
            hidden_states = up_block(hidden_states, temb)
        hidden_states = self.norm_out(hidden_states.movedim(1, -1)).movedim(-1, 1)
        if self.time_embedder is not None:
            shift, scale = channel_mods(embed(self.time_embedder, temb), self.scale_shift_table)
            hidden_states = hidden_states * (1 + scale) + shift
        hidden_states = self.conv_out(self.conv_act(hidden_states))
        assert self.patch_size_t == 1
        return pixel_shuffle4(hidden_states, self.patch_size, width_first=True)

    vae = AutoencoderKLLTXVideo.from_single_file(ckpt, torch_dtype=torch.float32).eval()
    for module in vae.decoder.modules():
        if isinstance(module, ltx.LTXVideoCausalConv3d):
            module.conv = FramesConv3d(module.conv, causal=module.is_causal)
    convert_conv3d_modules(vae.decoder, causal=False)  # any plain Conv3d left (1x1x1 shortcuts)
    ltx.LTXVideoCausalConv3d.forward = causal_conv_forward
    ltx.LTXVideoResnetBlock3d.forward = resnet_forward
    ltx.LTXVideoUpsampler3d.forward = upsampler_forward
    ltx.LTXVideoMidBlock3d.forward = mid_forward
    ltx.LTXVideoUpBlock3d.forward = up_forward
    type(vae.decoder).forward = decoder_forward

    def rms_forward(self, hidden_states):
        out = safe_rms_norm(hidden_states, self.eps)
        if self.weight is not None:
            out = out * self.weight
        return out

    RMSNorm.forward = rms_forward
    t = (frames - 1) // 8 + 1
    sample = (torch.randn(t, 128, height // 32, width // 32), torch.tensor([0.05]))
    export("decode", ev.DecoderWrapper(vae), sample, path, quant)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="chunk0,chunk1,chunk2,chunk3,vae")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--frames", type=int, default=25)
    ap.add_argument("--quant", default="fp16", choices=["fp16", "int8w"])
    ap.add_argument("--batch-outputs", action="store_true", help="rank-3 chunk outputs (needed for MediaTek)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    parts = args.parts.split(",")
    tokens = (args.width // 32) * (args.height // 32) * ((args.frames - 1) // 8 + 1)
    shape = f"{args.width}x{args.height}x{args.frames}"

    chunk_parts = [p for p in parts if p.startswith("chunk")]
    if chunk_parts:
        from safetensors.torch import load_file
        sd = load_file(args.ckpt)
        cfg = config_from_state_dict(sd)
        for part in chunk_parts:
            i = int(part[len("chunk"):])
            start, end = CHUNKS[i]
            chunk = Chunk(cfg, start, end, with_prelude=(i == 0), with_head=(i == len(CHUNKS) - 1))
            chunk.load_from(sd)
            wrapper = Chunk0(chunk) if i == 0 else ChunkLast(chunk) if i == len(CHUNKS) - 1 else ChunkMid(chunk)
            if args.batch_outputs:
                wrapper = BatchOutputs(wrapper)
            export(f"ltxv_chunk{i}", wrapper, chunk_inputs(i, tokens, cfg),
                   os.path.join(args.out, f"ltxv_chunk{i}_{shape}_{args.quant}.tflite"), args.quant)
            del chunk, wrapper
        del sd
    if "vae" in parts:
        export_vae(args.ckpt, args.width, args.height, args.frames,
                   os.path.join(args.out, f"ltxv_vae_{shape}_{args.quant}.tflite"), args.quant)


if __name__ == "__main__":
    main()
