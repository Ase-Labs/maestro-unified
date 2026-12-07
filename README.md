# Maestro Unified Daemon

## Überblick (Deutsch)

- **Was:** Ein Windows-Daemon in C++17, der in einem Prozess eine RAM-Modellregistrierung (memory-mapped, mit Tensor-Cache), einen CPU-Rechendienst mit Ergebnis-Cache (MatMul/Attention, optional mit OpenBLAS) und eine GPU-Inferenzbrücke zu einem Python-Worker (llama.cpp) bereitstellt. Erreichbar ist er über die Named Pipe `\.\pipe\maestro_unified` und optional über TCP mit HMAC-SHA256-Authentifizierung; dazu gehören ein Python-Client, Trainings-Helfer (`MaestroLinear`) und ein Prometheus-Endpunkt `/metrics`.
- **Stand:** Version 2.0 „PRO“ (Mai 2026). Das CHANGELOG führt zusätzlich ein NUMA-Add-on als v2.1.0; das Programm meldet sich als `2.0.0 PRO`. Ein vorkompiliertes Programm liegt nicht bei. `test_unified.py` enthält Integrationstests, die einen laufenden Daemon brauchen.
- **Voraussetzungen:** Windows (CMake bricht auf anderen Systemen ab); MinGW-w64 `g++` mit C++17, CMake ≥ 3.16 empfohlen (`build.bat` als Alternative ohne CMake); OpenBLAS optional (`BUILD_OPENBLAS.md`). Python 3.10+ mit `numpy` und `psutil`; für den GPU-Worker `llama-cpp-python`, für die Trainings-Helfer `torch` (passend zur CUDA-Version separat installieren).
- **Hardware:** Die Beispielkonfigurationen beschreiben eine Dual-Xeon-Workstation mit 2× Quadro RTX 6000 und 256 GB RAM (`config.json`) sowie einen Server mit 2× Xeon E5-2630 v2, 224 GB und 2× Tesla P4 (`config.server.json`). Thread-Pools werden beim Start an die vorhandene Hardware angepasst; der GPU-Dienst lässt sich mit `--no-gpu` abschalten.
- **Schnellstart:** `cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release` und `cmake --build build -j` (oder `.\build.bat`), dann `pip install -r requirements.txt`, in `config.json` die Pfade `gpu_python_exe` und `gpu_worker_path` setzen, den Daemon mit `maestro_unified_daemon.exe --config .\config.json --log-file .\Logs\daemon.log` starten und `python test_unified.py` ausführen.
- **Sicherheit:** Der TCP-Listener bindet an `0.0.0.0` und akzeptiert jedes Token, das in der Konfiguration steht – auch den Platzhalter. Vor dem Einschalten von TCP deshalb `auth_token` in `config.server.json` durch ein eigenes Geheimnis ersetzen oder es über die Umgebungsvariable `MAESTRO_TCP_AUTH_TOKEN` setzen, und den Port nur im eigenen Netz freigeben (siehe `DEPLOYMENT.md`).
- **Lizenz:** MIT – siehe [`LICENSE`](LICENSE). Nutzung, Änderung und Weitergabe sind frei, auch kommerziell; der Urhebervermerk „Copyright (c) 2026 Ahmet Ase“ muss erhalten bleiben. Die mitgelieferte Datei `xxhash.h` steht weiter unter BSD-2-Clause (Yann Collet).

---

# Maestro Unified Daemon — PRO release (v2.0)

A high-performance, single-process AI runtime for Windows that multiplexes
**RAM-resident model registry**, **CPU compute cache**, **GPU inference
bridge**, and **control/health** services over one named pipe (and,
optionally, one authenticated TCP listener). Built specifically to feed
the Saho_Gist training loop on a Dual-Xeon / RTX 6000 workstation, but
generic enough for any Windows AI workload.

## Architecture at a glance

```
                     +---------------------+
                     | Saho_Gist training  |   any Python: torch, numpy
                     | gist_multi_agent.py |   MaestroLinear inside CPU
                     +----------+----------+        agents
                                |
                                |  pool of persistent pipe / TCP
                                |  connections (Connection-Pool)
                                v
+--------------------------------------------------------------+
|             maestro_unified_daemon.exe (v2.0)                |
|                                                              |
|  +---------------+   +---------------+   +-----------------+ |
|  |  RAM service  |   |  CPU service  |   |   GPU service   | |
|  |               |   |               |   |                 | |
|  |  mmap'd model |   | matmul +      |   | subprocess +    | |
|  |  registry +   |   | attention,    |   | watchdog (auto- | |
|  |  Tensor cache |   | LRU result    |   | restart),       | |
|  |  (xxHash)     |   | cache,        |   | streaming gen.  | |
|  |               |   | OpenBLAS or   |   |                 | |
|  |               |   | tiled MT      |   |                 | |
|  +---------------+   +---------------+   +-----------------+ |
|                                                              |
|  +--------------+   +--------------+   +-------------------+ |
|  | CTL service  |   | Thread pools |   | HTTP /metrics     | |
|  | (health,     |   | (pipe accept |   | + /health         | |
|  | snapshot,    |   |  + CPU       |   | (Prometheus)      | |
|  | shutdown)    |   |  kernels)    |   |                   | |
|  +--------------+   +--------------+   +-------------------+ |
+------------------------+----------+--------------------------+
                          |          \\
                          |           \\  stdin/stdout JSON
                          |            v
              one named pipe         +-------------------------------+
              \\\\.\\pipe\\maestro_unified | maestro_unified_gpu_worker.py |
              (always on, local)    | llama.cpp / native CUDA       |
                          |          +-------------------------------+
                          v
              optional TCP listener (HMAC-SHA256 auth)
              cross-machine offloading
```

## What's new in v2.0 (vs. v1)

| Area                | v1                            | v2 PRO                                        |
| ------------------- | ----------------------------- | --------------------------------------------- |
| Hashing             | XOR-multiply fallback         | **Real XXH64**, byte-compatible with `xxhash` |
| Threading           | `thread().detach()` per req   | **Fixed thread pool**, bounded                |
| Connection lifetime | new pipe per request          | **Persistent connections + client pool**      |
| Pipe ACL            | default (everyone)            | **Owner + SYSTEM** DACL (opt-in for Everyone) |
| CPU kernels         | naive triple loop, no BLAS    | **Multi-threaded tiled + OpenBLAS** dispatch  |
| GPU worker          | manual restart on crash       | **Auto-restart watchdog** with backoff        |
| Generation          | request → big blob response   | **Streaming chunks** (token-by-token)         |
| Config              | flag soup, brittle JSON       | **Real JSON parser**, env > JSON > CLI merge  |
| Network             | local pipe only               | **TCP listener** with HMAC-SHA256 auth        |
| Tensor reuse        | weights resent every call     | **Tensor cache** by id (training fast path)   |
| Health              | scattered logs                | **CTL service** + Prometheus `/metrics`       |
| Logging             | unbounded file                | **Size-rotated** files                        |
| Bugs                | `args.allow_multiple_sessions` undefined | **fixed**                                 |

## Quick start

### 1. Build the daemon

The recommended path is CMake (auto-detects OpenBLAS):

```powershell
cmake -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release `
      -DOpenBLAS_ROOT=C:/openblas
cmake --build build -j
```

Or use the legacy script:

```powershell
.\build.bat
```

See `BUILD_OPENBLAS.md` for getting OpenBLAS itself.

### 2. Install Python dependencies

```powershell
pip install -r requirements.txt
# install torch separately for your CUDA version
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 3. Configure

Edit `config.json` and set `gpu_python_exe` and `gpu_worker_path` to
absolute paths on your machine. Everything else is auto-tuned.

### 4. Run

```powershell
.\maestro_unified_daemon.exe --config .\config.json --log-file .\Logs\daemon.log
```

### 5. Test

```powershell
python test_unified.py
python test_unified.py --gguf D:\models\tinyllama-1.1b.Q4_K_M.gguf
python benchmark.py
```

## Wiring it into Saho_Gist (the training)

In `gist_multi_agent.py` replace the inline `MaestroLinear` /
`MaestroMatMulFunction` classes and the `_replace_linear_with_maestro`
method with the helpers from this release:

```python
# at top of gist_multi_agent.py:
from maestro_training_helpers import (
    MaestroLinear,
    replace_linear_with_maestro,
    maestro_cleanup,
)

# inside class MultiGISTAgent:
def _enable_maestro_cpu(self):
    n = replace_linear_with_maestro(self.model)
    logger.info("Maestro CPU-Beschleunigung aktiviert (%d Linear layers)", n)
```

That's it. The helpers:

- share **one** `MaestroUnifiedClient` across **all** agents (instead of
  one client per layer as v1 did)
- upload each weight tensor to the daemon **once** and reference it by id
  on every forward pass — bandwidth on a 100M-param model drops by >90%
- fall back to plain torch when the daemon isn't reachable, so training
  never breaks because of a daemon hiccup
- respect `MAESTRO_ENDPOINT=tcp://server:9100` to offload CPU agents to a
  remote box

See `DEPLOYMENT.md` for the multi-machine setup.

## File map

```
maestro_unified_daemon.cpp        - main daemon source
maestro_unified_proto.h           - wire protocol (v2 + v1-compat)
xxhash.h                          - real XXH64 (BSD-2)
thread_pool.hpp                   - fixed-size pool + parallel_for
log_rotate.hpp                    - rotating logger
json_mini.hpp                     - small JSON parser
cpu_kernels.hpp                   - tiled MT matmul + attention (BLAS opt)
connection.hpp                    - Pipe/TCP read/write abstraction
tcp_server.hpp                    - Winsock listener + HMAC handshake
tensor_cache.hpp                  - server-side tensor store
autotune.hpp                      - hardware detection + defaults
http_metrics.hpp                  - Prometheus /metrics + /health

maestro_unified_client.py         - Python client (pool, TCP, streaming)
maestro_unified_gpu_worker.py     - Python GPU worker (llama.cpp + stream)
maestro_training_helpers.py       - drop-in MaestroLinear for Saho_Gist

CMakeLists.txt                    - primary build script
build.bat                         - MinGW-only fallback
config.json                       - workstation profile
config.server.json                - server profile

test_unified.py                   - integration tests
benchmark.py                      - performance benchmarks

README.md / CHANGELOG.md / DEPLOYMENT.md / BUILD_OPENBLAS.md
requirements.txt
```

## Licence

Original code: MIT License, Copyright (c) 2026 Ahmet Ase — see `LICENSE`.
Bundled third-party: xxHash (BSD-2-Clause, Yann Collet) — fully attributed
in `xxhash.h`.
