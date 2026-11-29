"""Probe inputs and Hugging Face layout for SANA-Video LiteRT NPU builds (VideoLiteRtNpuProbeDeviceTest).

Usage: package_probe.py --model 2b|5b --work ~/sana --text-root SANA-Video_2B_720p_diffusers --out DIR
           [--width 512 --height 320 --frames 25]

Chunk 0 gets real inputs for two samples (timesteps 999 and 500): seeded Gaussian latent tokens, the timestep sinusoid,
a Gemma-2 2B prompt embedding with its mask bias, and the RoPE cos/sin tables. Every later chunk is wired to earlier
chunks' NPU outputs ({"from": part, "output": N}), so the probe runs a denoising step the way the app will. The VAE
decoder gets two seeded Gaussian latents.

Writes OUT/<W>x<H>x<F>/: manifest.json, source/<part>.tflite (uncompiled fp16), inputs/..., <SOC>/<part>.tflite, from
WORK/tflite/sana<model>_<part>_<shape>_fp16.tflite and WORK/npu/<SOC>/<tag>/<SOC>/*.tflite (hard links).
"""
import argparse
import hashlib
import json
import math
import os
import pathlib
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from convert_sana import TEXT_TOKENS, import_sana_video2, shape_info  # noqa: E402

PROMPT = ("A red fox trots through fresh snow in a quiet pine forest at sunrise, breath steaming, "
          "soft golden light between the trees, the camera tracks alongside at ground level.")
TIMESTEPS = {"s0": 999.0, "s1": 500.0}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def place(src, out, rel):
    dest = out / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    os.link(src, dest)
    return {"path": rel, "sha256": sha256(dest), "bytes": dest.stat().st_size}


def write(array, out, rel):
    dest = out / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(array, dtype=np.float32).tofile(dest)
    return {"path": rel, "sha256": sha256(dest), "bytes": dest.stat().st_size}


def t_freq(t, dim=256):
    """cos then sin of t * 10000^(-i/half): diffusers Timesteps(flip_sin_to_cos=True, shift 0) and Sana's TimestepEmbedder."""
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float64) / half)
    args = t * freqs
    return np.concatenate([np.cos(args), np.sin(args)])[None].astype(np.float32)


def prompt_embedding(text_root):
    from transformers import AutoTokenizer, Gemma2Model
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(text_root, "tokenizer"))
    encoder = Gemma2Model.from_pretrained(os.path.join(text_root, "text_encoder"), torch_dtype=torch.float32).eval()
    tokens = tokenizer(PROMPT, max_length=TEXT_TOKENS, padding="max_length", truncation=True, add_special_tokens=True,
                       return_tensors="pt")
    with torch.no_grad():
        hidden = encoder(tokens.input_ids, attention_mask=tokens.attention_mask).last_hidden_state
    mask = tokens.attention_mask.float()
    bias = ((1.0 - mask) * -10000.0).view(1, 1, 1, TEXT_TOKENS)
    print("prompt tokens", int(mask.sum()), "embedding", tuple(hidden.shape), flush=True)
    return hidden.numpy(), bias.numpy()


def rope_2b(lf, lh, lw):
    from diffusers.models.transformers.transformer_sana_video import WanRotaryPosEmbed
    cos, sin = WanRotaryPosEmbed(112, (1, 1, 1), 1024)(torch.zeros(1, 128, lf, lh, lw))
    return [cos[0, :, 0, 0::2].float().numpy(), sin[0, :, 0, 1::2].float().numpy()]


def rope_5b(lf, lh, lw, code_root):
    _, _, sana_blocks, _ = import_sana_video2(code_root)
    tables = []
    for head_dim in (128, 256):
        freqs = sana_blocks.WanRotaryPosEmbed(attention_head_dim=head_dim, patch_size=(1, 1, 1), max_seq_len=1024)(
            (lf, lh, lw), torch.device("cpu"))[0, 0]
        tables += [freqs.real.float().numpy(), freqs.imag.float().numpy()]
    return tables


def wiring(model, index, count):
    """Input entries for chunk `index` (>0): references to earlier chunk outputs, then the shared files."""
    ref = lambda part, n: {"from": part, "output": n}
    if model == "2b":
        prev = ref(f"chunk{index - 1}", 0)
        head = [prev, ref("chunk0", 1)] + ([ref("chunk0", 2)] if index == count - 1 else []) + [ref("chunk0", 3)]
        return head, ["mask", "cos", "sin"]
    # 5b: values = x (chunk0 output 0), then the partial each odd chunk finished; partial from the previous chunk if odd.
    values = [ref("chunk0", 0)] + [ref(f"chunk{c}", 4 if c == 0 else 0) for c in range(1, index) if c % 2 == 1]
    partial = [ref(f"chunk{index - 1}", 4 if index == 1 else 0)] if index % 2 else []
    tail = [ref("chunk0", 1)] + ([ref("chunk0", 2)] if index == count - 1 else []) + [ref("chunk0", 3)]
    return values + partial + tail, ["mask", "cos_lin", "sin_lin", "cos_sm", "sin_sm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["2b", "5b"])
    ap.add_argument("--work", default=os.path.expanduser("~/sana"))
    ap.add_argument("--text-root", required=True)
    ap.add_argument("--sana-code", default=os.path.expanduser("~/sana/Sana"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--frames", type=int, default=25)
    args = ap.parse_args()

    work = pathlib.Path(args.work)
    shape = f"{args.width}x{args.height}x{args.frames}"
    out = pathlib.Path(args.out) / shape
    out.mkdir(parents=True, exist_ok=True)
    lf, lh, lw, tokens = shape_info(args.width, args.height, args.frames)
    count = 4 if args.model == "2b" else 8
    prefix = f"sana{args.model}"

    caption, mask = prompt_embedding(args.text_root)
    shared = {"mask": write(mask, out, "inputs/shared/mask.raw")}
    names = ["cos", "sin"] if args.model == "2b" else ["cos_lin", "sin_lin", "cos_sm", "sin_sm"]
    tables = rope_2b(lf, lh, lw) if args.model == "2b" else rope_5b(lf, lh, lw, args.sana_code)
    for name, table in zip(names, tables):
        shared[name] = write(table, out, f"inputs/shared/{name}.raw")
    shared["caption"] = write(caption, out, "inputs/shared/caption.raw")

    parts = {}
    for i in list(range(count)) + ["vae"]:
        name = "vae" if i == "vae" else f"chunk{i}"
        tag = f"{prefix}_{name}_{shape}_fp16"
        source = work / "tflite" / f"{tag}.tflite"
        if not source.exists():
            print("skip", name, "(not converted)")
            continue
        spec = {"signature": "decode" if name == "vae" else f"{prefix}_{name}",
                "source": place(source, out, f"source/{name}.tflite"), "samples": {}, "builds": {}}
        for s, (sample, timestep) in enumerate(TIMESTEPS.items()):
            if name == "vae":
                z = np.random.default_rng(300 + s).standard_normal((1, 128, lf, lh, lw))
                spec["samples"][sample] = [write(z, out, f"inputs/vae/{sample}/z.raw")]
            elif i == 0:
                latent = np.random.default_rng(100 + s).standard_normal((1, tokens, 128))
                spec["samples"][sample] = [write(latent, out, f"inputs/chunk0/{sample}/latent.raw"),
                                           write(t_freq(timestep), out, f"inputs/chunk0/{sample}/t_freq.raw"),
                                           shared["caption"]] + [shared[n] for n in ["mask"] + names]
            else:
                refs, files = wiring(args.model, i, count)
                spec["samples"][sample] = refs + [shared[n] for n in files]
        for soc_dir in sorted((work / "npu").iterdir()):
            built = [b for b in sorted((soc_dir / tag).rglob("*.tflite")) if b.stat().st_size > 0]  # failed compiles leave 0-byte files
            if built:
                spec["builds"][soc_dir.name] = place(built[0], out, f"{soc_dir.name}/{name}.tflite")
        parts[name] = spec
        print(name, "builds:", ", ".join(spec["builds"]) or "none", flush=True)
    (out / "manifest.json").write_text(json.dumps({"model": prefix, "shape": shape, "parts": parts}, indent=1))
    print("PACKAGE_DONE")


if __name__ == "__main__":
    main()
