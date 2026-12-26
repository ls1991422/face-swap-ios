#!/usr/bin/env python3
"""Reference numeric checks for the Swift pipeline math (no inference).

Mirrors the Swift implementations in FaceSwap/Core/{Geometry,ImageOps,
FaceSwapEngine,EmapExtractor}.swift and checks them against synthetic
ground truth. With --models-dir it also verifies the downloaded models:
SHA256 vs models.json, ONNX input/output shapes, emap extraction equality
between the raw protobuf parser and the onnx library (if installed).

This does NOT validate end-to-end swap quality: no real face image and no
ONNX Runtime inference were run (Linux VM, keep it light). Quality/speed
can only be judged on device.

Usage:
    python3 scripts/verify_pipeline.py [--models-dir DIR]
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from extract_emap import extract_emap  # noqa: E402

FAILURES = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILURES.append(name)


# --- geometry (mirror of Geometry.swift) ---

def similarity_transform(src, dst):
    n = len(src)
    msx = sum(p[0] for p in src) / n
    msy = sum(p[1] for p in src) / n
    mdx = sum(p[0] for p in dst) / n
    mdy = sum(p[1] for p in dst) / n
    sxx = sxy = syx = syy = var = 0.0
    for (x0, y0), (u0, v0) in zip(src, dst):
        x, y = x0 - msx, y0 - msy
        u, v = u0 - mdx, v0 - mdy
        sxx += x * u; sxy += x * v; syx += y * u; syy += y * v
        var += x * x + y * y
    a = (sxx + syy) / var
    b = (sxy - syx) / var
    tx = mdx - (a * msx - b * msy)
    ty = mdy - (b * msx + a * msy)
    return (a, -b, tx, b, a, ty)  # rows [a b tx; c d ty]


def apply(m, p):
    return (m[0] * p[0] + m[1] * p[1] + m[2],
            m[3] * p[0] + m[4] * p[1] + m[5])


def invert(m):
    a, b, tx, c, d, ty = m
    det = a * d - b * c
    ia, ib, ic, idd = d / det, -b / det, -c / det, a / det
    return (ia, ib, -(ia * tx + ib * ty), ic, idd, -(ic * tx + idd * ty))


def test_similarity():
    template = [(0.36167656, 0.40387734), (0.63696719, 0.40235469),
                (0.50019687, 0.56044219), (0.38710391, 0.72160547),
                (0.61507734, 0.72034453)]
    dst = [(x * 128, y * 128) for x, y in template]
    # Ground truth: scale 2.3, rotate 18deg, translate (40, -15).
    # src = inverse-transformed dst, then estimator must recover dst.
    ang = math.radians(18)
    scale = 2.3
    truth = (scale * math.cos(ang), -scale * math.sin(ang), 40,
             scale * math.sin(ang), scale * math.cos(ang), -15)
    src = [apply(invert(truth), p) for p in dst]
    est = similarity_transform(src, dst)
    max_err = max(abs(apply(est, s)[i] - d[i]) for s, d in zip(src, dst) for i in (0, 1))
    check("similarity transform recovers template points", max_err < 1e-6,
          f"max point error {max_err:.2e} px")
    # Inverse round-trip.
    p = (123.4, 56.7)
    q = apply(invert(est), apply(est, p))
    check("affine inverse round-trip", abs(q[0] - p[0]) < 1e-9 and abs(q[1] - p[1]) < 1e-9)


def decode_scrfd(outputs, size=640, threshold=0.5):
    faces = []
    for level, stride in enumerate((8, 16, 32)):
        scores, boxes, kps = outputs[level], outputs[level + 3], outputs[level + 6]
        grid = size // stride
        for i in range(grid * grid * 2):
            if scores[i] < threshold:
                continue
            cell = i // 2
            ax, ay = (cell % grid) * stride, (cell // grid) * stride
            box = (ax - boxes[i * 4] * stride, ay - boxes[i * 4 + 1] * stride,
                   ax + boxes[i * 4 + 2] * stride, ay + boxes[i * 4 + 3] * stride)
            landmarks = [(ax + kps[i * 10 + k * 2] * stride,
                          ay + kps[i * 10 + k * 2 + 1] * stride) for k in range(5)]
            faces.append((box, scores[i], landmarks))
    return faces


def test_scrfd_decode():
    size = 640
    outputs = []
    for stride in (8, 16, 32):
        n = (size // stride) ** 2 * 2
        outputs.append([0.0] * n)        # scores
    for stride in (8, 16, 32):
        n = (size // stride) ** 2 * 2
        outputs.append([0.0] * (n * 4))  # boxes
    for stride in (8, 16, 32):
        n = (size // stride) ** 2 * 2
        outputs.append([0.0] * (n * 10))  # kps
    # Plant one detection: stride 16, grid cell (x=10, y=20), anchor slot 1.
    stride, grid = 16, size // 16
    idx = (20 * grid + 10) * 2 + 1
    outputs[1][idx] = 0.9
    # anchor = (160, 320); distances (2,3,4,5) stride units.
    outputs[4][idx * 4:idx * 4 + 4] = [2, 3, 4, 5]
    outputs[7][idx * 10:idx * 10 + 10] = [0, 0, 1, 0, 0.5, 1, -1, 2, 2, 2]
    faces = decode_scrfd(outputs, size)
    ok = len(faces) == 1
    check("SCRFD decode finds planted detection", ok, f"{len(faces)} faces")
    if ok:
        box, score, lm = faces[0]
        check("SCRFD box decode", box == (128, 272, 224, 400), f"box={box}")
        check("SCRFD landmark decode",
              lm == [(160, 320), (176, 320), (168, 336), (144, 352), (192, 352)],
              f"lm0={lm[0]} lm4={lm[4]}")


def test_latent_math():
    # Toy emap = 2*identity: latent must equal normalized embedding.
    emb = [0.0] * 512
    emb[0], emb[1] = 0.6, 0.8
    emap = [0.0] * (512 * 512)
    for i in range(512):
        emap[i * 512 + i] = 2.0
    out = [0.0] * 512
    for i in range(512):
        for j in range(512):
            out[j] += emb[i] * emap[i * 512 + j]
    norm = math.sqrt(sum(v * v for v in out))
    out = [v / norm for v in out]
    check("latent = normalize(emb @ emap) with scaled-identity emap",
          abs(out[0] - 0.6) < 1e-12 and abs(out[1] - 0.8) < 1e-12)


def test_oval_mask():
    size = 128
    def mask_at(x, y):
        dx = (x - size / 2) / (size * 0.42)
        dy = (y - size / 2) / (size * 0.48)
        r = math.sqrt(dx * dx + dy * dy)
        t = min(1, max(0, (1.0 - r) / 0.22))
        return t * t * (3 - 2 * t)
    check("oval mask center=1, corner=0, edge feathered",
          mask_at(64, 64) == 1.0 and mask_at(0, 0) == 0.0
          and 0.0 < mask_at(64, 6) < 1.0,
          f"top edge mask={mask_at(64, 6):.3f}")


def test_models(models_dir):
    manifest_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "..", "FaceSwap", "Resources", "models.json")
    with open(manifest_path) as fh:
        manifest = json.load(fh)
    for spec in manifest["models"]:
        path = os.path.join(models_dir, spec["fileName"])
        if not os.path.exists(path):
            check(f"model present: {spec['fileName']}", False, "missing")
            continue
        size = os.path.getsize(path)
        check(f"size: {spec['fileName']}", size == spec["sizeBytes"], f"{size} bytes")
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        check(f"sha256: {spec['fileName']}", digest.hexdigest() == spec["sha256"])

    swap_path = os.path.join(models_dir, "inswapper_128_fp16.onnx")
    if os.path.exists(swap_path):
        with open(swap_path, "rb") as fh:
            emap = extract_emap(fh.read())
        mean = sum(emap) / len(emap)
        std = math.sqrt(sum((v - mean) ** 2 for v in emap) / len(emap))
        check("emap extraction (raw protobuf parser)", len(emap) == 512 * 512,
              f"mean={mean:.6f} std={std:.6f} min={min(emap):.4f} max={max(emap):.4f}")
        try:
            import onnx
            from onnx import numpy_helper
            model = onnx.load(swap_path, load_external_data=False)
            ref = numpy_helper.to_array(model.graph.initializer[-1]).ravel()
            max_diff = max(abs(a - float(b)) for a, b in zip(emap, ref))
            check("emap matches onnx library extraction", max_diff == 0.0,
                  f"max diff {max_diff}")
            for name in ("retinaface_10g.onnx", "arcface_w600k_r50.onnx",
                         "inswapper_128_fp16.onnx"):
                m = onnx.load(os.path.join(models_dir, name), load_external_data=False)
                ins = [(i.name, [d.dim_value or d.dim_param
                                  for d in i.type.tensor_type.shape.dim])
                       for i in m.graph.input]
                outs = [(o.name, [d.dim_value or d.dim_param
                                   for d in o.type.tensor_type.shape.dim])
                        for o in m.graph.output]
                print(f"  {name}: in={ins} out={outs}")
        except ImportError:
            print("  (onnx library not installed; skipped graph cross-check)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir")
    args = parser.parse_args()
    test_similarity()
    test_scrfd_decode()
    test_latent_math()
    test_oval_mask()
    if args.models_dir:
        test_models(args.models_dir)
    else:
        print("(no --models-dir: model checks skipped)")
    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S): {FAILURES}")
        return 1
    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
