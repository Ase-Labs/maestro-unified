# Changelog

## v2.1.0 — 2026-05-17 (NUMA add-on)

Small, focused add-on to v2.0 PRO based on the "Hacker-Tricks" review.
The detailed evaluation lives in `EVALUATION_HACKER_TRICKS.md` — short
version: of the eight proposals, exactly one delivers real measurable
value for this workload and hardware. The other seven are either
already solved more elegantly elsewhere in v2.0 PRO (Tensor-Cache,
persistent connections, streaming, binary wire-protocol) or would be
expensive engineering for invisible gain.

### Added

- **`numa.hpp`**: NUMA topology detection and opt-in helpers:
  `detect_numa_topology()`, `numa_alloc`/`numa_free`,
  `pin_thread_to_node()`, `pin_pool_round_robin()`. All best-effort —
  failures fall back to non-pinned, never crash.
- **`numa_pinning` config flag** (default `false`): when set, the
  daemon distributes its pool workers round-robin across NUMA nodes
  and pins each worker via `SetThreadGroupAffinity` /
  `SetThreadAffinityMask`. On a Dual-Xeon box this brings 10-20 % to
  the tiled fallback MatMul kernel.
- **`--numa-pinning` CLI flag** for the same toggle.
- **NUMA topology logging at startup**: even when pinning is off, the
  daemon logs how many nodes are detected and what each looks like,
  so you can see if it's worth turning on.
- **`EVALUATION_HACKER_TRICKS.md`**: complete written evaluation of
  every DeepSeek "hacker-trick" proposal with a sober verdict per
  point. Read this before asking for more optimisations.

### Important interaction note

NUMA pinning and OpenBLAS thread affinity **fight each other**.
OpenBLAS sets its own affinity to bind compute threads to NUMA-local
cores; layering Maestro's pinning on top either does nothing useful
or actively hurts by pulling threads off the cores OpenBLAS picked.
Rule of thumb:

  - Have OpenBLAS? Leave `numa_pinning=false`. OpenBLAS handles it.
  - Fallback kernel (no BLAS)? Set `numa_pinning=true` on dual-socket
    boxes. Gain: 10-20 % on MatMul.

A `LOG_WARN` fires at startup if both BLAS and `numa_pinning` are
enabled together.

### Why everything else was *not* added

`EVALUATION_HACKER_TRICKS.md` has the detail. One-line summary per
rejected point:

1. **Shared-Memory-as-primary-channel**: Tensor-Cache solves this
   strictly better (one upload, many uses; works over TCP).
2. **Lock-free SPSC ring for GPU-worker**: GPU compute is 100-1000×
   slower than the pipe round-trip; saving 100 µs in a 50 ms cycle
   is invisible.
3. **Binary protocol everywhere**: the daemon wire-protocol is
   already binary; only health/snapshot stays JSON, where it
   belongs (introspection).
4. **IOCP**: over-engineering for ≤32 connections. Persistent pool
   handles it with simpler code.
5. **NUMA**: ✅ done (this release).
6. **AVX-512 memcpy**: `memcpy` is already SIMD-optimised and uses
   streaming stores for large blocks; the hand-rolled variant in the
   proposal would actually be slower without `_mm_stream_ps`.
7. **Predictive prefetching**: hardware prefetcher handles linear
   access; OpenBLAS does manual prefetch in its kernels.
8. **Undocumented Nt* APIs**: do the same as the documented ones at
   the cost of forward compatibility. No.

## v2.0.0 PRO — 2026-05-17

This is a major rewrite that keeps every v1 method signature working
while addressing every weakness flagged in the DeepSeek audit plus
several real bugs discovered while integrating with Saho_Gist training.

### Critical bug fixes

- **Pipe-per-request anti-pattern (client)**: `_call` opened a fresh pipe
  with `CreateFileW` on every request. In the training loop with
  MaestroLinear this happened hundreds of times per second per model.
  Replaced with a thread-safe persistent-connection pool that warms up
  once and stays open.
- **GPU worker argparse crash**: `args.allow_multiple_sessions` referenced
  but never registered. Fixed: both `--single-session` (default) and
  `--allow-multiple-sessions` now work.
- **Fallback xxHash**: replaced the XOR-multiply pseudo-hash with the
  real XXH64 algorithm so model fingerprints match the upstream `xxhash`
  CLI and external tools.

### Performance

- **Multi-threaded CPU kernels**: matmul and attention now run on the
  daemon's CPU thread pool. On the workstation (32 threads) the naive
  fallback is ~10x faster than v1; with OpenBLAS linked in via
  `HAS_CBLAS` you reach 50–100x.
- **Auto-detected OpenBLAS**: CMake and `build.bat` find OpenBLAS in
  `$OpenBLAS_ROOT`, `C:/openblas`, `C:/Tools/OpenBLAS`, or the MSYS2
  default and turn on the BLAS path automatically.
- **Tensor cache**: clients upload weight tensors once via
  `store_tensor(arr)`, get a stable `tensor_id`, then reference them in
  every subsequent `compute_matmul_cached`. Pipe bandwidth drops by
  >90 % for typical training shapes. Identical content is deduplicated
  by content hash so two layers with the same weight share one entry.
- **Persistent connections**: instead of one short-lived pipe per
  request, the daemon's accept loop hands persistent connections to a
  bounded thread pool. Each connection serves many requests until the
  peer hangs up.
- **CPU result cache (carried over from v1)**: same LRU semantics but
  now hashes inputs with real XXH64 and exposes `CPU_OP_CACHE_STATS` /
  `CACHE_CLEAR` so training scripts can see what's happening.

### Reliability

- **GPU watchdog**: a dedicated thread polls the worker subprocess every
  `gpu_health_interval_s` (default 30 s). If the worker dies or stops
  responding, the watchdog restarts it up to `gpu_max_restarts` times.
- **Streaming generation**: `gpu_generate_stream` returns tokens as they
  arrive instead of one final blob. Implemented end-to-end (worker emits
  chunks → daemon forwards them as streaming frames → client surface).
- **Real JSON parser**: replaces the v1 "find quoted key" string search.
  Configuration files now tolerate nested objects, arrays, and line
  comments. GPU worker responses are also parsed structurally instead
  of fuzzy-matched.
- **Connection abstraction**: one code path handles pipe and TCP, so
  every fix benefits both transports.

### Security

- **DACL on the named pipe**: by default only the owner and SYSTEM can
  open the pipe. `--allow-everyone` is a deliberate opt-in.
- **HMAC-SHA256 challenge auth for TCP**: every accepted socket must
  prove knowledge of a pre-shared key (BCrypt-generated nonce,
  client-computed HMAC). No OpenSSL dependency.

### Networking

- **TCP listener**: speaks the exact same wire protocol as the pipe.
  Designed for the Workstation ↔ Server pairing (DEPLOYMENT.md). Bound
  to 127.0.0.1 by default; explicit opt-in required for 0.0.0.0.
- **HTTP /metrics + /health**: Prometheus exposition format on port
  9101 by default, bound locally. Reports uptime, cache stats, GPU
  status, tensor cache occupancy.

### Operations

- **Rotating logs**: size-based with configurable backups. The `daemon.log`
  no longer grows unbounded.
- **Auto-tune at startup**: detects physical/logical cores, total RAM
  and CPU brand; picks thread pool sizes and BLAS thread count
  accordingly. CLI and config still override autotuning.
- **CTL service**: `ping`, `version`, `health`, `snapshot`,
  `gpu_restart`, `shutdown` — all introspection done over the same
  protocol.

### Code organisation / build

- Modular headers (`thread_pool.hpp`, `cpu_kernels.hpp`, `connection.hpp`,
  `tcp_server.hpp`, …). The daemon source is now under 1200 lines and
  every feature lives in a self-contained header.
- **CMakeLists.txt** as the primary build path with OpenBLAS auto-detect.
  `build.bat` kept as a no-CMake fallback.
- **requirements.txt** for Python dependencies. `torch` is intentionally
  left to the user to install with the right CUDA wheel.

### API additions (client)

- `store_tensor(arr) -> int`, `drop_tensor(id)`, `list_tensors()`
- `compute_matmul_cached(A, B_tensor_id, N)`
- `version()`, `health()`, `snapshot()`, `restart_gpu()`
- `gpu_generate_stream(sid, prompt, n_tokens, on_token=...)`
- `MaestroUnifiedClient` now takes an `endpoint` URL: `pipe://` (default),
  `tcp://host:port` (auth_token required).
- New module `maestro_training_helpers`: `MaestroLinear`,
  `replace_linear_with_maestro`, `maestro_cleanup`,
  `restore_torch_linear`.

### Wire-protocol additions (backward compatible)

- New service: `MAESTRO_SERVICE_CTL = 4` for introspection/control.
- New RAM ops: `STORE_TENSOR`, `GET_TENSOR_INFO`, `DROP_TENSOR`,
  `LIST_TENSORS`, `TOUCH_MODEL`.
- New CPU ops: `MATMUL_CACHED`, `ATTENTION_CACHED`, `CACHE_STATS`,
  `CACHE_CLEAR`.
- New GPU ops: `GENERATE_STREAM`, `TOKENIZE`.
- New status codes: `TIMEOUT`, `PERMISSION_DENIED`, `STREAM_CHUNK`,
  `STREAM_END`.
- Response `reserved` renamed to `flags` (bit 0 = streaming).
- A v1 client (`version=1`) is detected and served with v1 semantics; it
  will receive `UNSUPPORTED` for any new op code.

### Known limitations / non-goals (deferred)

These DeepSeek suggestions were intentionally **not** included in v2.0
because they would require infrastructure that isn't built or tested yet:

- C++ plugin DLLs (would need ABI stability + signed loading)
- Native CUDA backend in the GPU worker (the v1 path was a stub)
- ONNX Runtime / SafeTensors RAM service entries
- Multi-process GPU workers per device
- Rust / Node.js client SDKs

They remain reasonable future work and are listed here so they're not
forgotten.

---

## v1.x — pre-existing baseline

(see `_extras_later/PATCH_NOTES_ITERATION_2.md` for the original notes)
