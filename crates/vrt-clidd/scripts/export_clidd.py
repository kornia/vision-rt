#!/usr/bin/env python3
"""Export CLIDD, from image to top-K features, as one static ONNX for TensorRT.

    python3 export_clidd.py --variant N64 --size 640x384 --batch 2 --out clidd.onnx [--ref DIR]

Needs torch, kornia >= 0.10 (for `kornia.feature.CLIDD`, which fetches the authors' weights), onnx.

    image (B,3,H,W) RGB in [0,1]  ->  kpts (B,K,2) pixels, scores (B,K) descending logits, descs (B,K,D)

Three things differ from the PyTorch model, none of them its result:

- `grid_sample` is written out with `gather`. TensorRT 11.4 builds the ONNX GridSample of this
  model without a complaint and returns wrong descriptors (median cosine 0.5 to the right ones).
- K is fixed. Past the last corner the scores are about -1e4: cut at the authors' -5.
- fp16 is chosen here (--fp32 turns it off): the backbone and score head run in it, the descriptor
  sampling in fp32, because half precision cannot place a sample on a 640-pixel image.

--ref writes a random-texture input and PyTorch's own answer for `tests/gpu.rs`.
"""

import argparse
import pathlib

import kornia.feature as KF
import kornia.feature.clidd.clidd as clidd_module
import torch
import torch.nn.functional as F
from torch import nn

FAR_BELOW = 1e4


def sample(maps, grid, mode="bilinear", padding_mode="zeros", align_corners=False):
    """`F.grid_sample`, bilinear with zeros outside, from gathers."""
    assert (mode, padding_mode, align_corners) == ("bilinear", "zeros", False)
    b, c, h, w = maps.shape
    _, n, m, _ = grid.shape
    x, y = ((grid[..., 0] + 1) * w - 1) / 2, ((grid[..., 1] + 1) * h - 1) / 2
    x0, y0 = x.floor(), y.floor()
    fx, fy = x - x0, y - y0
    flat, out = maps.reshape(b, c, h * w), 0
    for dx, dy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        u, v = x0 + dx, y0 + dy
        inside = ((u >= 0) & (u < w) & (v >= 0) & (v < h)).to(maps.dtype)
        at = (v.clamp(0, h - 1) * w + u.clamp(0, w - 1)).long().reshape(b, 1, n * m).expand(-1, c, -1)
        out = out + flat.gather(2, at).reshape(b, c, n, m) * (weight * inside).unsqueeze(1)
    return out


class Functional:
    """torch.nn.functional with `sample` in place of grid_sample."""

    def __getattr__(self, name):
        return sample if name == "grid_sample" else getattr(F, name)


class Clidd(nn.Module):
    def __init__(self, variant, top_k, h, w, half):
        super().__init__()
        self.net = KF.CLIDD.from_pretrained(variant, use_triton=False).net
        self.half_, self.top_k, self.w = half, top_k, w
        if half:
            self.net.half()
            self.net.dcn.float()
            self.net.post_conv.float()
        edge = torch.full((1, 1, h, w), FAR_BELOW)
        b = clidd_module._BORDER
        edge[:, :, b:-b, b:-b] = 0
        self.register_buffer("edge", edge)
        self.register_buffer("size", torch.tensor([w, h], dtype=torch.float32))

    def forward(self, image):
        maps, score = self.net(image.half() if self.half_ else image)
        maps, score = tuple(m.float() for m in maps), score.float()
        peak = score >= F.max_pool2d(score, 5, 1, 2)
        score = torch.where(peak, score, torch.full_like(score, -FAR_BELOW)) - self.edge
        scores, at = score.flatten(1).topk(self.top_k, 1)
        kpts = torch.stack([(at % self.w).float(), torch.div(at, self.w, rounding_mode="floor").float()], -1)
        return kpts, scores, self.net.describe(maps, (kpts + 0.5) / self.size * 2 - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="N64")
    ap.add_argument("--top-k", type=int, default=800)
    ap.add_argument("--size", default="640x384", help="WxH, multiples of 32: the image's, rounded down")
    ap.add_argument("--batch", type=int, default=1, help="2 for a stereo pair in one run")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", help="folder for the test's input and PyTorch's answer")
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    assert w % 32 == 0 and h % 32 == 0, "sides must be multiples of 32"

    torch.manual_seed(0)
    coarse = F.interpolate(torch.rand(a.batch, 3, h // 16, w // 16), (h, w), mode="bicubic")
    fine = F.interpolate(torch.rand(a.batch, 3, h // 4, w // 4), (h, w), mode="nearest")
    image = ((0.6 * coarse + 0.4 * fine).clamp(0, 1) * 255).round() / 255

    model = Clidd(a.variant, a.top_k, h, w, not a.fp32).eval()
    clidd_module.F = Functional()
    try:
        torch.onnx.export(model, (image,), a.out, opset_version=17, input_names=["image"],
                          output_names=["kpts", "scores", "descs"], dynamo=False)
    finally:
        clidd_module.F = F
    print(f"wrote {a.out}")

    if a.ref:
        ref = pathlib.Path(a.ref)
        ref.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            out = KF.CLIDD.from_pretrained(a.variant, top_k=a.top_k, use_triton=False)(image)
        (image * 255).round().byte().permute(0, 2, 3, 1).numpy().tofile(ref / "image.u8")
        for i, o in enumerate(out):
            o["keypoints"].float().numpy().tofile(ref / f"kpts{i}.f32")
            o["descriptors"].float().numpy().tofile(ref / f"descs{i}.f32")
        print(f"wrote {ref}: corners {[len(o['scores']) for o in out]}, {w}x{h}")


if __name__ == "__main__":
    main()
