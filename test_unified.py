"""
test_unified.py - integration test suite for Maestro Unified PRO
================================================================

Prerequisites
-------------
  * maestro_unified_daemon.exe is running (started manually or as task)
  * Python 3.10+ with numpy
  * Optional: GGUF model for GPU tests (--gguf PATH)
  * Optional: remote TCP daemon for TCP tests (--tcp HOST:PORT --token TOK)

Usage
-----
    python test_unified.py
    python test_unified.py --gguf D:\\models\\tinyllama-1.1b.Q4_K_M.gguf
    python test_unified.py --tcp 10.0.0.42:9100 --token mysecret
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from maestro_unified_client import (
    MaestroUnifiedClient,
    MaestroDaemonUnavailable,
    MaestroError,
    MaestroServiceUnavailable,
)


def unlink_with_retry(path: str, attempts: int = 20, delay: float = 0.05):
    last = None
    for _ in range(attempts):
        try: os.unlink(path); return
        except FileNotFoundError: return
        except PermissionError as exc:
            last = exc; time.sleep(delay)
    if last is not None:
        print(f"  WARN: konnte {path} nicht loeschen ({last})")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
class TestResult:
    def __init__(self, name):
        self.name = name; self.ok = None; self.msg = ""; self.duration = 0.0


class TestRunner:
    def __init__(self): self.results = []

    def run(self, name, fn) -> TestResult:
        r = TestResult(name)
        print()
        print("=" * 70); print(f"  {name}"); print("=" * 70)
        t0 = time.perf_counter()
        try:
            fn(r)
            if r.ok is None: r.ok = True
        except AssertionError as exc:
            r.ok = False; r.msg = f"assert: {exc}"
            print(f"  ASSERT FAILED: {exc}")
        except Exception as exc:
            r.ok = False; r.msg = f"{type(exc).__name__}: {exc}"
            print(f"  EXCEPTION: {r.msg}"); traceback.print_exc()
        r.duration = time.perf_counter() - t0
        v = "PASSED" if r.ok else "FAILED"
        color = "\033[32m" if r.ok else "\033[31m"
        print(f"  {color}{v}\033[0m  ({r.duration:.2f}s)")
        if r.msg and not r.ok: print(f"    {r.msg}")
        self.results.append(r); return r

    def summary(self) -> int:
        print()
        print("#" * 70); print("# Summary"); print("#" * 70)
        passed = sum(1 for r in self.results if r.ok)
        for r in self.results:
            v = "PASS" if r.ok else "FAIL"
            print(f"  [{v}] {r.name:<55} {r.duration:6.2f}s")
        print(); print(f"  Total: {passed}/{len(self.results)} passed")
        return 0 if passed == len(self.results) else 1


# ---------------------------------------------------------------------------
# T1: ping + RAM service
# ---------------------------------------------------------------------------
def test_ram(r: TestResult, endpoint: str, token: str):
    cli = MaestroUnifiedClient(endpoint, auth_token=token)
    print(f"  endpoint: {cli.endpoint}")

    print("  ping ...")
    assert cli.ping(), "Daemon antwortet nicht auf PING"
    print("    PING ok")

    print(f"  version: {cli.version()}")
    print(f"  health: {cli.health()}")

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
        tmp.write(os.urandom(1024 * 1024))
        tmp_path = tmp.name
    try:
        mid = cli.load_model(tmp_path)
        print(f"  load_model #1: id={mid}")
        assert mid > 0
        mid2 = cli.load_model(tmp_path)
        print(f"  load_model #2: id={mid2} (should equal {mid})")
        assert mid == mid2

        info = cli.query_model(mid)
        print(f"  query: size={info['size_bytes']} hash={info['xxhash']}")
        assert info["size_bytes"] == 1024 * 1024
        assert info["xxhash"] and info["xxhash"] != "0000000000000000"

        models = cli.list_models()
        print(f"  list: {len(models)} model(s)")
        assert any(m["model_id"] == mid for m in models)

        cli.unload_model(mid)
        print(f"  unload ok")
        try:
            cli.query_model(mid)
            assert False, "query nach unload haette failen muessen"
        except MaestroError as exc:
            assert "not found" in str(exc).lower()
            print(f"  query nach unload: korrekt NOT_FOUND")
    finally:
        unlink_with_retry(tmp_path)


# ---------------------------------------------------------------------------
# T2: CPU matmul + attention (MISS vs HIT)
# ---------------------------------------------------------------------------
def test_cpu(r: TestResult, endpoint: str, token: str):
    cli = MaestroUnifiedClient(endpoint, auth_token=token)
    rng = np.random.default_rng(42)
    A = rng.standard_normal((128, 192), dtype=np.float32)
    B = rng.standard_normal((192, 96),  dtype=np.float32)
    ref = (A @ B).astype(np.float32)

    t0 = time.perf_counter()
    C1 = cli.compute_matmul(A, B)
    miss_ms = (time.perf_counter() - t0) * 1000
    print(f"  matmul MISS: {miss_ms:.2f} ms shape={C1.shape}")
    assert C1.shape == (128, 96)
    assert np.allclose(C1, ref, atol=1e-2), \
        f"matmul max diff = {np.max(np.abs(C1 - ref))}"

    t0 = time.perf_counter()
    C2 = cli.compute_matmul(A, B)
    hit_ms = (time.perf_counter() - t0) * 1000
    print(f"  matmul HIT:  {hit_ms:.2f} ms")
    assert np.array_equal(C1, C2)
    print(f"  HIT/MISS speedup: {miss_ms / max(hit_ms, 1e-3):.1f}x")

    Bx, Sx, Hx, Dx = 1, 4, 2, 8
    Q = rng.standard_normal((Bx, Sx, Hx, Dx), dtype=np.float32)
    Kk= rng.standard_normal((Bx, Sx, Hx, Dx), dtype=np.float32)
    V = rng.standard_normal((Bx, Sx, Hx, Dx), dtype=np.float32)

    scale = 1.0 / np.sqrt(Dx)
    Qh = np.transpose(Q,  (0,2,1,3))
    Kh = np.transpose(Kk, (0,2,1,3))
    Vh = np.transpose(V,  (0,2,1,3))
    s = np.einsum("bhid,bhjd->bhij", Qh, Kh) * scale
    s -= s.max(axis=-1, keepdims=True)
    a = np.exp(s); a /= a.sum(axis=-1, keepdims=True)
    Y_ref = np.transpose(np.einsum("bhij,bhjd->bhid", a, Vh),
                         (0,2,1,3)).astype(np.float32)

    Y1 = cli.compute_attention(Q, Kk, V)
    Y2 = cli.compute_attention(Q, Kk, V)
    diff = float(np.max(np.abs(Y1 - Y_ref)))
    print(f"  attention shape={Y1.shape} max_diff_vs_numpy={diff:.3e}")
    assert diff < 1e-2
    assert np.array_equal(Y1, Y2)


# ---------------------------------------------------------------------------
# T3: Tensor cache + cached matmul (the training fast path)
# ---------------------------------------------------------------------------
def test_tensor_cache(r: TestResult, endpoint: str, token: str):
    cli = MaestroUnifiedClient(endpoint, auth_token=token)
    rng = np.random.default_rng(7)

    # Simulate one Linear layer: weight shape (in=256, out=128), so on the
    # daemon side we store weight.T = (256, 128) and call compute_matmul_cached
    # with N=128.
    in_features, out_features = 256, 128
    W = rng.standard_normal((out_features, in_features), dtype=np.float32)
    Wt = W.T.copy()
    tid = cli.store_tensor(Wt)
    print(f"  stored weight tensor: id={tid}, shape={Wt.shape}")
    assert tid > 0

    A = rng.standard_normal((4, in_features), dtype=np.float32)
    out_ref = (A @ W.T).astype(np.float32)
    out = cli.compute_matmul_cached(A, B_tensor_id=tid, N=out_features)
    diff = float(np.max(np.abs(out - out_ref)))
    print(f"  cached matmul out shape={out.shape}, max_diff={diff:.3e}")
    assert out.shape == (4, out_features)
    assert diff < 1e-2

    # 100 iterations to demonstrate that bandwidth shrinks to A only
    n_iter = 100
    t0 = time.perf_counter()
    for _ in range(n_iter):
        cli.compute_matmul_cached(A, B_tensor_id=tid, N=out_features)
    dt = (time.perf_counter() - t0) * 1000
    print(f"  cached matmul x{n_iter}: {dt:.1f} ms total, {dt/n_iter:.3f} ms/call")

    listed = cli.list_tensors()
    print(f"  list_tensors: {len(listed)} entry/entries")
    assert any(t["tensor_id"] == tid for t in listed)

    cli.drop_tensor(tid)
    print(f"  dropped tensor id={tid}")


# ---------------------------------------------------------------------------
# T4: GPU (skip when no GGUF)
# ---------------------------------------------------------------------------
def test_gpu(r: TestResult, endpoint: str, token: str, gguf_path: str | None):
    cli = MaestroUnifiedClient(endpoint, auth_token=token)
    st = cli.gpu_status()
    print(f"  gpu_status: {st}")
    if st.get("status") == "error":
        r.ok = True; r.msg = "GPU service nicht aktiviert"; print("  -> skip"); return
    if not gguf_path:
        r.ok = True; r.msg = "kein --gguf angegeben"; print("  -> nur status check"); return
    if not Path(gguf_path).exists():
        r.ok = False; r.msg = f"GGUF fehlt: {gguf_path}"; return

    leftover = st.get("open_sessions", []) or []
    for sid in leftover:
        try: cli.gpu_close_session(int(sid))
        except Exception: pass

    print(f"  open_session({gguf_path}) - dauert evtl. Minuten ...")
    sid = cli.gpu_open_session(gguf_path)
    print(f"  session_id = {sid}")
    try:
        out = cli.gpu_generate(sid, "Hallo, wie geht", n_tokens=4)
        print(f"  text: {out.get('text', '')!r}  tok/s: {out.get('tok_per_s')}")
        assert isinstance(out.get("text"), str)
    finally:
        cli.gpu_close_session(sid)


# ---------------------------------------------------------------------------
# T5: parallel RAM + CPU (thread safety + pool reuse)
# ---------------------------------------------------------------------------
def test_parallel(r: TestResult, endpoint: str, token: str):
    cli = MaestroUnifiedClient(endpoint, auth_token=token, pool_size=8)
    rng = np.random.default_rng(2024)

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tmp:
        tmp.write(os.urandom(8 * 1024 * 1024)); tmp_path = tmp.name

    try:
        results = {}
        errors  = {}

        def ram_worker():
            try:
                mid = cli.load_model(tmp_path)
                info = cli.query_model(mid)
                cli.unload_model(mid)
                results["ram"] = (mid, info["size_bytes"])
            except Exception as exc: errors["ram"] = exc

        def cpu_worker():
            try:
                A = rng.standard_normal((96, 96), dtype=np.float32)
                B = rng.standard_normal((96, 96), dtype=np.float32)
                C = cli.compute_matmul(A, B)
                ref = (A @ B).astype(np.float32)
                results["cpu"] = (C.shape, np.allclose(C, ref, atol=1e-2))
            except Exception as exc: errors["cpu"] = exc

        def cache_worker():
            try:
                stats = cli.cpu_cache_stats()
                results["cache"] = stats
            except Exception as exc: errors["cache"] = exc

        threads = [threading.Thread(target=fn) for fn in
                   (ram_worker, cpu_worker, cache_worker)]
        t0 = time.perf_counter()
        for t in threads: t.start()
        for t in threads: t.join()
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"  3 parallele Threads: {elapsed:.1f} ms")
        if errors:
            raise AssertionError(f"thread errors: {errors}")
        print(f"  RAM: {results['ram']}")
        print(f"  CPU: shape={results['cpu'][0]} ok={results['cpu'][1]}")
        print(f"  cache stats: {results['cache']}")
        assert results["cpu"][1]
    finally:
        unlink_with_retry(tmp_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", default="", help="GGUF model for T4")
    p.add_argument("--skip-gpu", action="store_true")
    p.add_argument("--tcp", default="", help="HOST:PORT for TCP test")
    p.add_argument("--token", default="", help="HMAC token for --tcp")
    args = p.parse_args()

    endpoint = "pipe://"
    token = ""
    if args.tcp:
        host, port = args.tcp.split(":", 1)
        endpoint = f"tcp://{host}:{port}"
        token = args.token or os.environ.get("MAESTRO_AUTH_TOKEN", "")
        if not token:
            print("FEHLER: --tcp requires --token")
            return 2

    print("Maestro Unified - Test Suite")
    print("=" * 70)
    print(f"  endpoint: {endpoint}")
    print(f"  GGUF:     {args.gguf or '(none)'}")

    cli = MaestroUnifiedClient(endpoint, auth_token=token)
    if not cli.ping():
        print("\nFEHLER: Daemon nicht erreichbar.")
        return 2

    r = TestRunner()
    r.run("T1: RAM service", lambda res: test_ram(res, endpoint, token))
    r.run("T2: CPU service",  lambda res: test_cpu(res, endpoint, token))
    r.run("T3: Tensor cache + cached matmul",
          lambda res: test_tensor_cache(res, endpoint, token))
    if not args.skip_gpu:
        r.run("T4: GPU service",
              lambda res: test_gpu(res, endpoint, token, args.gguf or None))
    r.run("T5: Parallel RAM + CPU",
          lambda res: test_parallel(res, endpoint, token))

    return r.summary()


if __name__ == "__main__":
    sys.exit(main())
