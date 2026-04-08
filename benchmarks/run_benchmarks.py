"""
benchmarks/run_benchmarks.py
-----------------------------
StegaVault benchmark suite — reproducible, CI-friendly.

Usage
-----
    cd stegavault
    python benchmarks/run_benchmarks.py --quick
    python benchmarks/run_benchmarks.py --methods adaptive_lsb hill_cost --images 20
    python benchmarks/run_benchmarks.py --output results.json
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from stegavault.core.engine import StegaCore
from stegavault.core.models import SecurityLevel
from stegavault.analysis import StegAnalyser


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class MethodResult:
    method: str
    level:  str
    n:      int
    payload_bytes: int
    embed_ms:   float = 0.0
    extract_ms: float = 0.0
    mean_psnr:  float = 0.0
    mean_ssim:  float = 0.0
    min_psnr:   float = 0.0
    ok:         int   = 0
    fail:       int   = 0
    ber:        float = 0.0
    errors:     list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    n_clean: int
    n_stego: int
    tp: int   = 0
    fp: int   = 0
    tn: int   = 0
    fn: int   = 0
    tpr: float = 0.0
    fpr: float = 0.0
    ms_per_image: float = 0.0


@dataclass
class Report:
    ts:      str
    n:       int
    px:      int
    payload: int
    system:  dict
    methods: list[MethodResult] = field(default_factory=list)
    analysis: AnalysisResult | None = None


# ---------------------------------------------------------------------------
# Image generation
# ---------------------------------------------------------------------------

def make_image(seed: int, size: int) -> tuple[bytes, np.ndarray]:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    for y in range(0, size, 16):
        for x in range(0, size, 16):
            col   = rng.integers(40, 220, 3, dtype=np.uint8)
            noise = rng.integers(-25, 25, (8, 8, 3))
            arr[y:y+8, x:x+8] = np.clip(col + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return buf.getvalue(), arr

def load_images(n: int, size: int) -> list[tuple[bytes, np.ndarray]]:
    return [make_image(i, size) for i in range(n)]

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def bench_method(method: str, images: list, payload: bytes,
                 level: SecurityLevel, engine: StegaCore) -> MethodResult:
    r = MethodResult(method=method, level=level.name.lower(),
                     n=len(images), payload_bytes=len(payload))
    psnr_vals, embed_t, extract_t = [], [], []

    for i, (png, orig) in enumerate(images):
        try:
            t0 = time.perf_counter()
            er = engine.embed(png, payload, method=method,
                              password="bench", security_level=level)
            embed_t.append((time.perf_counter() - t0) * 1000)
            psnr_vals.append(er.psnr_db)
            r.mean_ssim += er.ssim
        except Exception as e:
            r.errors.append(f"[{i}] embed: {e}"); continue

        try:
            t0 = time.perf_counter()
            xr = engine.extract(er.stego_bytes, method=method,
                                password="bench", security_level=level)
            extract_t.append((time.perf_counter() - t0) * 1000)
            if xr.payload.startswith(payload):
                r.ok += 1
            else:
                r.fail += 1; r.errors.append(f"[{i}] roundtrip mismatch")
        except Exception as e:
            r.fail += 1; r.errors.append(f"[{i}] extract: {e}")

    if embed_t:
        r.embed_ms = float(np.mean(embed_t))
    if extract_t:
        r.extract_ms = float(np.mean(extract_t))
    if psnr_vals:
        r.mean_psnr = float(np.mean(psnr_vals))
        r.min_psnr  = float(np.min(psnr_vals))
    if r.n > 0:
        r.mean_ssim /= r.n
    total = r.ok + r.fail
    r.ber = r.fail / total if total else 0.0
    return r


def bench_analysis(clean: list, stego: list) -> AnalysisResult:
    analyser = StegAnalyser()
    r = AnalysisResult(n_clean=len(clean), n_stego=len(stego))
    times = []

    for _, arr in clean:
        t0 = time.perf_counter()
        b  = analyser.analyse(arr, Path("x.png"))
        times.append((time.perf_counter() - t0) * 1000)
        if b.overall_verdict in ("SUSPICIOUS", "STEGO_DETECTED"):
            r.fp += 1
        else:
            r.tn += 1

    for _, arr in stego:
        t0 = time.perf_counter()
        b  = analyser.analyse(arr, Path("x.png"))
        times.append((time.perf_counter() - t0) * 1000)
        if b.overall_verdict in ("SUSPICIOUS", "STEGO_DETECTED"):
            r.tp += 1
        else:
            r.fn += 1

    r.tpr = r.tp / max(r.n_stego, 1)
    r.fpr = r.fp / max(r.n_clean, 1)
    r.ms_per_image = float(np.mean(times)) if times else 0.0
    return r


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(methods=None, n=20, px=256, payload_size=512,
        output=None, quick=False) -> Report:

    if quick: n = 5
    methods = methods or [
        "adaptive_lsb", "pvd_plus", "hill_cost",
        "matrix_f5", "hill_stc",
        "dct_jsteg", "dwt_subband", "spread_spectrum", "jpeg_robust",
    ]
    payload = b"X" * payload_size
    engine  = StegaCore()

    report = Report(
        ts=datetime.datetime.now().isoformat(),
        n=n, px=px, payload=payload_size,
        system={"python": platform.python_version(), "platform": platform.platform()},
    )

    print(f"\n{'═'*58}")
    print(f"  StegaVault Benchmark   n={n}  size={px}px  payload={payload_size}B")
    print(f"{'═'*58}")

    images = load_images(n, px)
    print(f"  Generated {n} synthetic test images ({px}×{px}px)")

    for method in methods:
        print(f"\n  ▶ {method} …", end="", flush=True)
        r = bench_method(method, images, payload, SecurityLevel.MEDIUM, engine)
        report.methods.append(r)
        status = "✓" if r.ber == 0 else f"✗ BER={r.ber:.3f}"
        print(f"\r  {status} {method:<22} PSNR={r.mean_psnr:.2f}dB  "
              f"embed={r.embed_ms:.0f}ms  extract={r.extract_ms:.0f}ms")

    # Steganalysis benchmark
    print(f"\n  ▶ Steganalysis …", end="", flush=True)
    half = n // 2
    clean_imgs = images[:half]
    stego_imgs = []
    for png, orig in images[half:]:
        try:
            er  = engine.embed(png, payload, method="adaptive_lsb",
                               password="", security_level=SecurityLevel.LOW)
            arr = np.array(Image.open(io.BytesIO(er.stego_bytes)), dtype=np.uint8)
            stego_imgs.append((er.stego_bytes, arr))
        except Exception:
            pass

    if clean_imgs and stego_imgs:
        ar = bench_analysis(clean_imgs, stego_imgs)
        report.analysis = ar
        print(f"\r  ✓ Steganalysis             "
              f"TPR={ar.tpr:.1%}  FPR={ar.fpr:.1%}  {ar.ms_per_image:.0f}ms/img")

    # Summary
    print(f"\n{'─'*58}")
    print(f"  {'Method':<22} {'PSNR':>6} {'SSIM':>8} {'emb ms':>7} {'extr ms':>8} {'BER':>6}")
    print(f"{'─'*58}")
    for r in report.methods:
        print(f"  {r.method:<22} {r.mean_psnr:>6.2f} {r.mean_ssim:>8.5f} "
              f"{r.embed_ms:>7.1f} {r.extract_ms:>8.1f} {r.ber:>6.4f}")
    print(f"{'═'*58}\n")

    if output:
        Path(output).write_text(json.dumps(asdict(report), indent=2, default=str))
        print(f"  Results saved → {output}")

    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="StegaVault benchmark suite")
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--images",  type=int, default=20)
    ap.add_argument("--size",    type=int, default=256)
    ap.add_argument("--payload", type=int, default=512)
    ap.add_argument("--output",  type=str, default=None)
    ap.add_argument("--quick",   action="store_true")
    a = ap.parse_args()
    run(methods=a.methods, n=a.images, px=a.size,
        payload_size=a.payload, output=a.output, quick=a.quick)
