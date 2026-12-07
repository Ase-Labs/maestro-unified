"""
benchmark.py - Performance benchmark for Maestro Unified PRO
=============================================================

Measures the things that actually matter when MaestroLinear runs in a
training loop:

  1. round-trip latency for a tiny payload (overhead floor)
  2. matmul throughput at different sizes
  3. cached matmul throughput (the same matmul but with weight already on
     the daemon - this is the training fast path)
  4. parallel throughput with a connection pool

Run:
    python benchmark.py
    python benchmark.py --no-cache  (compare against v1 behaviour)
"""

import argparse
import os
import statistics
import time
from typing import List

import numpy as np

from maestro_unified_client import MaestroUnifiedClient


def percentiles(times_ms: List[float]) -> str:
    if not times_ms: return "no data"
    s = sorted(times_ms)
    p50 = s[len(s) // 2]
    p95 = s[int(len(s) * 0.95)]
    return f"p50={p50:.3f} ms, p95={p95:.3f} ms, max={max(s):.3f} ms"


def bench_latency(cli: MaestroUnifiedClient, iterations: int = 1000):
    """Pure round-trip cost (PING)."""
    print("\n=== latency: PING ===")
    times = []
    # warmup
    for _ in range(20): cli.ping()
    for _ in range(iterations):
        t0 = time.perf_counter()
        cli.ping()
        times.append((time.perf_counter() - t0) * 1000)
    print(f"  {iterations} iterations: {percentiles(times)}")


def bench_matmul(cli: MaestroUnifiedClient, sizes: List[int], iterations: int):
    """Full inline matmul (sends A and B every call - v1 behaviour)."""
    print("\n=== matmul (uncached, A and B sent every call) ===")
    rng = np.random.default_rng(0)
    for n in sizes:
        A = rng.standard_normal((n, n), dtype=np.float32)
        B = rng.standard_normal((n, n), dtype=np.float32)
        # warmup
        cli.compute_matmul(A, B)
        cli.cpu_cache_clear()
        times = []
        for _ in range(iterations):
            cli.cpu_cache_clear()           # force MISS each iteration
            t0 = time.perf_counter()
            cli.compute_matmul(A, B)
            times.append((time.perf_counter() - t0) * 1000)
        bandwidth = (2 * n * n * 4) / (statistics.median(times) / 1000) / 1e9
        print(f"  {n}x{n}: {percentiles(times)} "
              f"(payload {2*n*n*4/1e6:.1f} MB, ~{bandwidth:.1f} GB/s effective)")


def bench_matmul_cached(cli: MaestroUnifiedClient, sizes: List[int], iterations: int):
    """Cached matmul (weight uploaded once, only activations sent)."""
    print("\n=== matmul (cached weight, only A sent) ===")
    rng = np.random.default_rng(0)
    for n in sizes:
        B = rng.standard_normal((n, n), dtype=np.float32)
        tid = cli.store_tensor(B)
        A = rng.standard_normal((n, n), dtype=np.float32)
        # warmup
        cli.compute_matmul_cached(A, B_tensor_id=tid, N=n)
        cli.cpu_cache_clear()
        times = []
        for _ in range(iterations):
            cli.cpu_cache_clear()
            t0 = time.perf_counter()
            cli.compute_matmul_cached(A, B_tensor_id=tid, N=n)
            times.append((time.perf_counter() - t0) * 1000)
        print(f"  {n}x{n}: {percentiles(times)} "
              f"(payload only A = {n*n*4/1e6:.1f} MB)")
        cli.drop_tensor(tid)


def bench_parallel(cli: MaestroUnifiedClient, n_threads: int, iterations: int):
    """Throughput with concurrent callers using the connection pool."""
    import threading
    print(f"\n=== parallel matmul: {n_threads} threads, {iterations} ops each ===")
    rng = np.random.default_rng(0)
    A = rng.standard_normal((256, 256), dtype=np.float32)
    B = rng.standard_normal((256, 256), dtype=np.float32)
    tid = cli.store_tensor(B)

    cli.cpu_cache_clear()
    barrier = threading.Barrier(n_threads + 1)
    durations = [None] * n_threads

    def worker(idx):
        barrier.wait()
        t0 = time.perf_counter()
        for _ in range(iterations):
            cli.compute_matmul_cached(A, B_tensor_id=tid, N=256)
        durations[idx] = time.perf_counter() - t0

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads: t.start()
    barrier.wait()
    t0 = time.perf_counter()
    for t in threads: t.join()
    wall = time.perf_counter() - t0
    total_ops = n_threads * iterations
    print(f"  total: {total_ops} ops in {wall:.2f}s -> {total_ops/wall:.0f} ops/s")
    cli.drop_tensor(tid)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="pipe://")
    p.add_argument("--token", default="")
    p.add_argument("--iter", type=int, default=100)
    p.add_argument("--latency-iter", type=int, default=1000)
    p.add_argument("--no-parallel", action="store_true")
    args = p.parse_args()

    token = args.token or os.environ.get("MAESTRO_AUTH_TOKEN", "")
    cli = MaestroUnifiedClient(args.endpoint, auth_token=token, pool_size=8)
    if not cli.ping():
        print("daemon not reachable")
        return 2
    print(f"endpoint: {cli.endpoint}")
    print(f"version:  {cli.version()}")
    snap = cli.snapshot()
    print(f"cpu pool: {snap.get('cpu', {}).get('pool_threads')} threads")

    bench_latency(cli, iterations=args.latency_iter)
    bench_matmul(cli, sizes=[64, 128, 256, 512], iterations=args.iter)
    bench_matmul_cached(cli, sizes=[64, 128, 256, 512], iterations=args.iter)
    if not args.no_parallel:
        bench_parallel(cli, n_threads=4, iterations=args.iter)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
