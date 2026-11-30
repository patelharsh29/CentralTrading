"""GPU vs CPU, measured: when does an accelerator actually help?

    python scripts/bench_gpu.py [--device mps|cuda]

Three workloads, from "GPU-shaped" to "too small to matter":

1. **Matrix multiply** (4096 x 4096): the raw peak. GPUs exist for this.
2. **FinBERT inference** (a 110M-parameter transformer over 256 headlines):
   big dense matmuls per token, batched; the realistic GPU win in this app.
3. **TorchMLP training** (our 13-feature, 32-16-8 network): tiny kernels.
   Each mini-batch is a few microseconds of math but a fixed launch and
   synchronisation cost on the GPU, so the CPU often wins.

Timing GPU code correctly: kernels are queued asynchronously, so the clock
must stop only after ``synchronize()``; and the first call pays one-off
costs (kernel compilation, memory allocation), so each case is warmed up
before it is timed.
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed(fn, device: str, repeats: int = 3) -> float:
    fn()  # warm-up: compile kernels, allocate buffers
    sync(device)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        sync(device)
        best = min(best, time.perf_counter() - t0)
    return best


def bench_matmul(device: str, dtype, n: int = 4096) -> float:
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    secs = timed(lambda: a @ b, device)
    return 2 * n ** 3 / secs / 1e12  # TFLOP/s


def bench_finbert(device: str, half: bool, n: int = 256) -> float:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval().to(device)
    if half:
        model = model.half()
    texts = [f"Company {i} reports quarterly results above analyst expectations and raises guidance"
             for i in range(n)]

    def run():
        with torch.inference_mode():
            for i in range(0, n, 32):
                enc = tok(texts[i : i + 32], padding=True, truncation=True, max_length=128,
                          return_tensors="pt").to(device)
                model(**enc).logits.float().cpu()

    return n / timed(run, device, repeats=2)  # headlines/s


def bench_mlp(device: str, amp: bool, rows: int = 200_000) -> float:
    from central_trading.ml.zoo import TorchMLP

    rng = np.random.default_rng(0)
    X = rng.normal(size=(rows, 13)).astype(np.float32)
    y = (X[:, 0] * 0.1 + rng.normal(size=rows)).astype(np.float32)
    m = TorchMLP(epochs=3, device=device, amp=amp)
    return timed(lambda: m.fit(X, y), device, repeats=1)  # seconds


def main() -> None:
    ap = argparse.ArgumentParser()
    default = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
    ap.add_argument("--device", default=default)
    args = ap.parse_args()
    devices = ["cpu"] + ([args.device] if args.device else [])
    print(f"torch {torch.__version__}; accelerators: {devices[1:] or 'none'}; CPU threads {torch.get_num_threads()}")

    print("\n1) matmul 4096x4096 (TFLOP/s, higher is better)")
    for d in devices:
        for dt in (torch.float32, torch.float16):
            if d == "cpu" and dt == torch.float16:
                continue  # CPUs have no fast fp16 matmul path; it would only measure emulation
            print(f"   {d:<5} {str(dt).split('.')[-1]:<8} {bench_matmul(d, dt):7.2f}")

    print("\n2) FinBERT inference, 256 headlines (headlines/s, higher is better)")
    for d in devices:
        for half in ((False, True) if d != "cpu" else (False,)):
            print(f"   {d:<5} {'fp16' if half else 'fp32':<8} {bench_finbert(d, half):7.1f}")

    print("\n3) TorchMLP training, 200k rows x 3 epochs (seconds, lower is better)")
    for d in devices:
        for amp in ((False, True) if d != "cpu" else (False,)):
            print(f"   {d:<5} {'amp' if amp else 'fp32':<8} {bench_mlp(d, amp):7.2f}")


if __name__ == "__main__":
    main()
