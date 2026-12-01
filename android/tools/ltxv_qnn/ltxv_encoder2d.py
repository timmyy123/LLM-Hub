"""LTX-Video VAE encoder for a single image as a rank-4 2D network, for NPU compilers.

With one frame, LTX's causal 3D convolutions see that frame in every temporal tap (the causal padding repeats the
first frame), so each is a 2D convolution with the kernel summed over time; temporal downsamplers stack identical
copies, so their space-to-depth repeats channels. The result equals the diffusers encoder on [1, 3, 1, H, W].

  python ltxv_encoder2d.py --ckpt ltxv-2b-0.9.8-distilled.safetensors --width 512 --height 320 [--onnx out.onnx]
Input image [1, 3, H, W] in [-1, 1]; output latent mean [1, 128, H/32, W/32] (before per-channel normalization).
"""
import argparse
import torch
import torch.nn.functional as F
import diffusers.models.autoencoders.autoencoder_kl_ltx as ltx
from diffusers import AutoencoderKLLTXVideo


def conv2d_of(conv3d: torch.nn.Conv3d, x):
    """A Conv3d applied to T identical frames (causal padding, temporal padding 0) as a Conv2d on one frame."""
    # The kernel summed over time, stored on the module (prepare()) so exports hold it as a plain weight.
    w = conv3d.w2d if hasattr(conv3d, "w2d") else conv3d.weight.sum(dim=2)
    _, ph, pw = conv3d.padding
    _, sh, sw = conv3d.stride
    _, dh, dw = conv3d.dilation
    if ph or pw:
        # Explicit padding: the HTP-compiled convolutions got the top and bottom border rows wrong with their
        # built-in zero padding (top/bottom 64 px of a 512x320 frame, left/right fine), so pad as its own op.
        mode = "constant" if conv3d.padding_mode == "zeros" else conv3d.padding_mode
        x = F.pad(x, (pw, pw, ph, ph), mode=mode)
        ph = pw = 0
    return F.conv2d(x, w, conv3d.bias, stride=(sh, sw), padding=(ph, pw), dilation=(dh, dw))


def causal_conv_forward(self, x):
    return conv2d_of(self.conv, x)


def space_to_depth(x, st, r, swap=False):
    """[1, C, H, W] of st identical frames -> [1, C*st*r*r, H/r, W/r], channel = (c*st + t)*r*r + k with k the pixel
    (k // r, k % r) of each r x r block, or (k % r, k // r) when swap (diffusers' patchify order). Strided slices
    stacked at rank 5: exact on every NPU (no pixel-shuffle reshapes of rank 6+, no depthwise one-hot convolutions)."""
    if st == 1 and r == 1:
        return x
    _, c, h, w = x.shape
    parts = []
    for _t in range(st):
        for k in range(r * r):
            a, b = (k % r, k // r) if swap else (k // r, k % r)
            parts.append(x[:, :, a::r, b::r])
    return torch.stack(parts, dim=2).reshape(1, c * st * r * r, h // r, w // r)


def downsampler_forward(self, x):
    st, sh, sw = self.stride
    assert sh == sw
    residual = space_to_depth(x, st, sh)
    _, c, h, w = residual.shape
    residual = residual.reshape(1, c // self.group_size, self.group_size, h * w).mean(dim=2).reshape(1, c // self.group_size, h, w)
    return space_to_depth(self.conv(x), st, sh) + residual


def encoder_forward(self, x):
    p = self.patch_size
    assert self.patch_size_t == 1
    # diffusers patchifies to channel = c*p*p + (w offset)*p + (h offset).
    x = space_to_depth(x, 1, p, swap=True)
    x = self.conv_in(x)
    for block in self.down_blocks:
        x = block(x)
    x = self.mid_block(x)
    x = self.norm_out(x.movedim(1, -1)).movedim(-1, 1)
    x = self.conv_act(x)
    x = self.conv_out(x)
    return x[:, : x.shape[1] - 1]  # the latent mean (the last channel is the shared log-variance)


class Encoder2D(torch.nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, image):
        return self.encoder(image)


def build(ckpt):
    vae = AutoencoderKLLTXVideo.from_single_file(ckpt, torch_dtype=torch.float32).eval()
    return vae


def prepare(encoder):
    """Stores each Conv3d's time-summed 2D kernel as a parameter (replacing the 3D one in the exported graph)."""
    for module in encoder.modules():
        if isinstance(module, torch.nn.Conv3d) and not hasattr(module, "w2d"):
            module.w2d = torch.nn.Parameter(module.weight.detach().sum(dim=2).contiguous(), requires_grad=False)
            del module.weight
            module.register_buffer("weight", torch.empty(0), persistent=False)


_movedim = torch.Tensor.movedim


def _movedim_explicit(self, source, destination):
    # x.movedim(1, -1) exports as a Transpose with a negative perm entry, which onnxruntime rejects; emit a permute.
    if isinstance(source, int) and isinstance(destination, int):
        n = self.dim()
        src, dst = source % n, destination % n
        order = [d for d in range(n) if d != src]
        order.insert(dst, src)
        return self.permute(*order)
    return _movedim(self, source, destination)


def safe_rms_norm_forward(self, x):
    """diffusers RMSNorm without FP16 overflow: x^2 of large activations passes 65504 on FP16-only NPUs (MediaTek
    produced an all-NaN latent), so each row is divided by its peak first (as the LiteRT decoder export does)."""
    peak = x.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    xs = x / peak
    out = xs * torch.rsqrt((xs * xs).mean(-1, keepdim=True) + self.eps)
    if self.weight is not None:
        out = out * self.weight
        if getattr(self, "bias", None) is not None:
            out = out + self.bias
    return out


def patch_fp16_safe():
    from diffusers.models.normalization import RMSNorm
    RMSNorm.forward = safe_rms_norm_forward


def patch():
    torch.Tensor.movedim = _movedim_explicit
    ltx.LTXVideoCausalConv3d.forward = causal_conv_forward
    ltx.LTXVideoDownsampler3d.forward = downsampler_forward
    type_enc = ltx.LTXVideoEncoder3d
    type_enc.forward = encoder_forward
    # Plain Conv3d modules outside the causal wrapper (1x1x1 shortcuts) run as 2D too.
    torch.nn.Conv3d.forward = lambda self, x: conv2d_of(self, x) if x.dim() == 4 else F.conv3d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--onnx")
    args = ap.parse_args()
    vae = build(args.ckpt)
    enc = vae.encoder
    n = sum(p.numel() for p in enc.parameters())
    print(f"encoder params {n/1e6:.1f} M, patch {enc.patch_size}x{enc.patch_size_t}, blocks {[type(b).__name__ for b in enc.down_blocks]}")
    torch.manual_seed(0)
    img = torch.rand(1, 3, args.height, args.width) * 2 - 1
    with torch.no_grad():
        ref = enc(img.unsqueeze(2))[:, :128, 0]  # diffusers: [1, 256, 1, h, w] (mean, logvar repeated)
        patch()
        prepare(enc)
        out = Encoder2D(enc)(img)
    print("2D vs diffusers: max abs", (out - ref).abs().max().item(), "ref abs mean", ref.abs().mean().item(), tuple(out.shape))
    if args.onnx:
        with torch.no_grad():
            torch.onnx.export(Encoder2D(enc), (img,), args.onnx, input_names=["image"], output_names=["latent"], opset_version=17, dynamo=False)
        print("exported", args.onnx)


if __name__ == "__main__":
    main()
