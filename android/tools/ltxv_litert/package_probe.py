"""Lays out LiteRT NPU builds, their uncompiled sources and real inputs for VideoLiteRtNpuProbeDeviceTest.

Usage: package_probe.py WORK_DIR CALIB_DIT_DIR CALIB_VAE_DIR OUT_DIR [SHAPE]

Each clip shape (default 512x320x25; 512x320x97 is the 4-second option) gets its own OUT_DIR/<SHAPE>/ folder, so
several shapes live side by side in one repo. WORK_DIR holds tflite/<part>_<SHAPE>_fp16.tflite (convert_litert.py) and npu/<SOC>/<part tag>/<SOC>/*.tflite
(compile_npu.py). CALIB_DIT_DIR is ../ltxv_qnn/make_dit_calib.py's output (chunkN/p<prompt>_s<step>/<input>.raw),
CALIB_VAE_DIR make_vae_calib.py's (z_0_0.raw, temb.raw). OUT_DIR gets hard links and manifest.json:

  <SHAPE>/manifest.json
  <SHAPE>/source/<part>.tflite            uncompiled fp16 model (the probe's CPU reference)
  <SHAPE>/inputs/<part>/<sample>/*.raw    float32 inputs in signature order (args_0, args_1, ...)
  <SHAPE>/<SOC>/<part>.tflite             AOT-compiled build
"""
import hashlib
import json
import os
import pathlib
import sys

import numpy as np

CHUNK_INPUTS = {
    0: ["latent", "t_freq", "caption", "mask", "cos", "sin"],
    1: ["x", "tmod", "context", "mask", "cos", "sin"],
    2: ["x", "tmod", "context", "mask", "cos", "sin"],
    3: ["x", "tmod", "emb", "context", "mask", "cos", "sin"],
}
SAMPLES = {"s0": "p0_s0", "s7": "p0_s7"}  # first prompt, first and last denoising step
CAPTURED_SHAPE = "512x320x25"  # the shape make_dit_calib.py captured real chunk inputs for
SYNTHETIC_SIGMAS = {"s0": 1.0, "s7": 0.5}


def synthetic(out, shape, calib_dit, calib_vae):
    """Inputs for shapes without captured activations (e.g. the 97-frame 4 s option): chunk 0 gets seeded noise, the
    timestep sinusoid, RoPE tables for this grid and the captured T5 caption/mask (shape-independent); chunks 1-3
    are wired to earlier chunks' NPU outputs; the VAE gets seeded noise. Returns {part: {sample: [entries]}}."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ltxv_qnn"))
    import torch
    from ltxv_model import rope_tables, timestep_freq

    w, h, f = (int(v) for v in shape.split("x"))
    lf, lh, lw = (f - 1) // 8 + 1, h // 32, w // 32
    tokens = lf * lh * lw

    def write(array, rel):
        dest = out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(array, dtype=np.float32).tofile(dest)
        return {"path": rel, "sha256": sha256(dest), "bytes": dest.stat().st_size}

    cos, sin = rope_tables(lw, lh, lf, 2048, 24.0)
    shared = {"caption": place(calib_dit / "chunk0" / "p0_s0" / "caption.raw", out, "inputs/shared/caption.raw"),
              "mask": place(calib_dit / "chunk0" / "p0_s0" / "mask.raw", out, "inputs/shared/mask.raw"),
              "cos": write(cos.numpy(), "inputs/shared/cos.raw"), "sin": write(sin.numpy(), "inputs/shared/sin.raw")}
    ref = lambda part, n: {"from": part, "output": n}
    samples = {name: {} for name in ["chunk0", "chunk1", "chunk2", "chunk3", "vae"]}
    for s, (sample, sigma) in enumerate(SYNTHETIC_SIGMAS.items()):
        latent = np.random.default_rng(100 + s).standard_normal((tokens, 128))
        t_freq = timestep_freq(torch.full((tokens,), sigma)).numpy()
        samples["chunk0"][sample] = [write(latent, f"inputs/chunk0/{sample}/latent.raw"),
                                     write(t_freq, f"inputs/chunk0/{sample}/t_freq.raw"),
                                     shared["caption"], shared["mask"], shared["cos"], shared["sin"]]
        tail = [shared["mask"], shared["cos"], shared["sin"]]
        samples["chunk1"][sample] = [ref("chunk0", 0), ref("chunk0", 1), ref("chunk0", 3)] + tail
        samples["chunk2"][sample] = [ref("chunk1", 0), ref("chunk0", 1), ref("chunk0", 3)] + tail
        samples["chunk3"][sample] = [ref("chunk2", 0), ref("chunk0", 1), ref("chunk0", 2), ref("chunk0", 3)] + tail
        z = np.random.default_rng(300 + s).standard_normal((lf, 128, lh, lw))
        samples["vae"][sample] = [write(z, f"inputs/vae/{sample}/z.raw"),
                                  place(calib_vae / "temb.raw", out, f"inputs/vae/{sample}/temb.raw")]
    return samples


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


def main():
    work, calib_dit, calib_vae, root = (pathlib.Path(a) for a in sys.argv[1:5])
    shape = sys.argv[5] if len(sys.argv) > 5 else "512x320x25"
    out = root / shape
    out.mkdir(parents=True, exist_ok=True)
    parts = {}
    generated = synthetic(out, shape, calib_dit, calib_vae) if shape != CAPTURED_SHAPE else None
    for name in ["chunk0", "chunk1", "chunk2", "chunk3", "vae"]:
        tag = f"ltxv_{name}_{shape}_fp16"
        source = work / "tflite" / f"{tag}.tflite"
        if not source.exists():
            print("skip", name, "(not converted)")
            continue
        spec = {"signature": f"ltxv_{name}" if name != "vae" else "decode",
                "source": place(source, out, f"source/ltxv_{name}.tflite"), "samples": {}, "builds": {}}
        if generated is not None:
            spec["samples"] = generated[name]
        elif name == "vae":
            # The decoder takes frames as the batch dimension: z [latent_frames, 128, H/32, W/32].
            w, h, f = (int(v) for v in shape.split("x"))
            z = np.fromfile(calib_vae / "z_0_0.raw", dtype=np.float32).reshape(128, (f - 1) // 8 + 1, h // 32, w // 32)
            zpath = out / "inputs/vae/z0/z.raw"
            zpath.parent.mkdir(parents=True, exist_ok=True)
            np.ascontiguousarray(z.transpose(1, 0, 2, 3)).tofile(zpath)
            spec["samples"]["z0"] = [{"path": "inputs/vae/z0/z.raw", "sha256": sha256(zpath), "bytes": zpath.stat().st_size},
                                     place(calib_vae / "temb.raw", out, "inputs/vae/z0/temb.raw")]
        else:
            index = int(name[-1])
            for sample, folder in SAMPLES.items():
                spec["samples"][sample] = [place(calib_dit / f"chunk{index}" / folder / f"{i}.raw", out,
                                                 f"inputs/{name}/{sample}/{i}.raw") for i in CHUNK_INPUTS[index]]
        for soc_dir in sorted((work / "npu").iterdir()):
            # npu_r3/ holds MediaTek chunk builds with rank-3 outputs (Neuron runtime output-size bug on rank 2).
            candidates = [work / "npu_r3" / soc_dir.name / tag, soc_dir / tag]
            built = next((found for found in ([b for b in sorted(c.rglob("*.tflite")) if b.stat().st_size > 0]
                                              for c in candidates if c.is_dir()) if found), [])  # 0-byte = failed compile
            if built:
                spec["builds"][soc_dir.name] = place(built[0], out, f"{soc_dir.name}/ltxv_{name}.tflite")
        parts[name] = spec
        print(name, "builds:", ", ".join(spec["builds"]) or "none", flush=True)
    (out / "manifest.json").write_text(json.dumps({"shape": shape, "parts": parts}, indent=1))
    print("PACKAGE_DONE")


if __name__ == "__main__":
    main()
