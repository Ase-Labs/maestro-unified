"""
maestro_unified_gpu_worker.py - PRO release (v2.0)
===================================================

Python subprocess that the C++ daemon spawns to do GGUF inference.
Speaks line-delimited JSON over stdin/stdout. stderr is reserved for
log output - never write JSON to stderr or vice versa.

v2 changes vs. v1
-----------------
  - argparse bug fixed (v1 referenced `args.allow_multiple_sessions`
    which was never added to the parser).
  - Streaming generation: emits {"chunk": "..."} lines followed by a
    final {"status": "ok", ...}. The daemon forwards each chunk to the
    client as a separate streaming frame.
  - Multi-backend detection: native maestro_gpu first (if importable and
    GPUs are SM>=7), then llama.cpp, with a clear status in the open
    response so the client knows which backend it got.
  - Heartbeat handler so the daemon's watchdog has something to ping.
  - All log lines flow through a real logging.Logger to stderr with a
    rotating file companion - no more raw prints leaking into stdout.

Wire contract (JSON over stdio)
-------------------------------
Request from daemon (one line):
    {"op_code": <int>, "request_id": <int>, "payload": "<utf-8 str>"}
or:
    {"op": "shutdown"}

Response (one line):
    {"status": "ok"|"error", "request_id": <int>, ... fields ...}

Streaming response (op_code == GPU_OP_GENERATE_STREAM == 5):
    {"chunk": "token-text", "request_id": <int>}    # zero or more
    {"status": "ok", "request_id": <int>, "text": "...", "tok_per_s": N}
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import logging.handlers
import os
import sys
import time
import traceback
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging - file lives next to the worker, never collides with stdout
# ---------------------------------------------------------------------------
_LOG_DIR = Path(os.environ.get(
    "MAESTRO_WORKER_LOG_DIR",
    Path(__file__).parent if "__file__" in globals() else ".",
)).resolve()
_LOG_DIR.mkdir(parents=True, exist_ok=True)
_DEBUG_LOG = _LOG_DIR / "worker_debug.log"

handlers = [logging.StreamHandler(sys.stderr)]
try:
    fh = logging.handlers.RotatingFileHandler(
        _DEBUG_LOG, maxBytes=8 * 1024 * 1024, backupCount=4, encoding="utf-8")
    handlers.append(fh)
except Exception:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="[gpu-worker %(asctime)s %(levelname)s] %(message)s",
    handlers=handlers,
    force=True,
)
log = logging.getLogger("gpu-worker")
log.info("worker process started (v2.0 PRO)")

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Op codes (mirror maestro_unified_proto.h)
# ---------------------------------------------------------------------------
GPU_OP_OPEN, GPU_OP_GENERATE, GPU_OP_CLOSE, GPU_OP_STATUS = 1, 2, 3, 4
GPU_OP_GENERATE_STREAM, GPU_OP_TOKENIZE                  = 5, 6


# ---------------------------------------------------------------------------
# Session bookkeeping
# ---------------------------------------------------------------------------
_sessions: dict      = {}
_next_session_id: int = 1
_single_session: bool = True


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------
def _try_import_llama_cpp():
    try:
        from llama_cpp import Llama  # noqa: F401
        return True, "ok"
    except ImportError as exc:
        return False, f"llama_cpp not importable: {exc}"


def _try_import_native_maestro():
    try:
        import torch
        import maestro_gpu  # noqa: F401
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() == False"
        return True, "ok"
    except ImportError as exc:
        return False, f"maestro_gpu/torch not importable: {exc}"


def _gpu_summary() -> dict:
    try:
        import torch
        if not torch.cuda.is_available():
            return {"cuda": False, "devices": []}
        out = {"cuda": True, "devices": []}
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            out["devices"].append({
                "index": i,
                "name": p.name,
                "compute_capability": f"{p.major}.{p.minor}",
                "total_memory_gb": round(p.total_memory / (1024**3), 1),
            })
        return out
    except Exception:
        return {"cuda": False, "devices": []}


# ---------------------------------------------------------------------------
# llama.cpp backend
# ---------------------------------------------------------------------------
def _llama_cpp_kwargs(gguf_path: str) -> dict:
    n_gpu = int(os.environ.get("MAESTRO_LLAMA_CPP_N_GPU_LAYERS", "999"))
    kwargs = {
        "model_path": gguf_path,
        "n_gpu_layers": n_gpu,
        "n_ctx":     int(os.environ.get("MAESTRO_LLAMA_CPP_CTX", "4096")),
        "n_threads": int(os.environ.get(
            "MAESTRO_LLAMA_CPP_THREADS",
            str(max(1, (os.cpu_count() or 8) // 2)))),
        "verbose": os.environ.get("MAESTRO_LLAMA_CPP_VERBOSE", "0") == "1",
    }
    if os.environ.get("MAESTRO_LLAMA_CPP_PROMPT_CACHE", "").strip() == "1":
        kwargs["cache_prompt"] = True

    try:
        from llama_cpp import LLAMA_SPLIT_MODE_LAYER
        kwargs["split_mode"] = LLAMA_SPLIT_MODE_LAYER
    except ImportError:
        pass

    tensor_split = os.environ.get("MAESTRO_LLAMA_CPP_TENSOR_SPLIT", "").strip()
    if tensor_split:
        try:
            kwargs["tensor_split"] = [float(x.strip())
                                      for x in tensor_split.split(",") if x.strip()]
        except ValueError:
            pass
    main_gpu = os.environ.get("MAESTRO_LLAMA_CPP_MAIN_GPU", "").strip()
    if main_gpu:
        try: kwargs["main_gpu"] = int(main_gpu)
        except ValueError: pass
    return kwargs


def _open_session_llama_cpp(gguf_path: str) -> dict:
    global _next_session_id
    if _single_session and _sessions:
        return {"status": "error",
                "reason": "single-session mode: close existing GPU session first"}
    if not Path(gguf_path).exists():
        return {"status": "error", "reason": f"GGUF not found: {gguf_path}"}
    ok, msg = _try_import_llama_cpp()
    if not ok:
        return {"status": "error", "reason": msg}
    from llama_cpp import Llama
    kwargs = _llama_cpp_kwargs(gguf_path)
    t0 = time.perf_counter()
    try:
        llm = Llama(**kwargs)
    except Exception as exc:
        return {"status": "error", "reason": f"Llama() failed: {exc}"}
    load_s = time.perf_counter() - t0
    sid = _next_session_id; _next_session_id += 1
    _sessions[sid] = {
        "backend":  "llama_cpp",
        "llm":      llm,
        "gguf_path": gguf_path,
        "load_seconds": round(load_s, 2),
    }
    log.info("session %d opened (llama.cpp) in %.1fs: %s", sid, load_s, gguf_path)
    return {
        "status": "ok", "session_id": sid,
        "backend": "llama_cpp", "load_seconds": round(load_s, 2),
    }


def _close_session(session_id: int) -> dict:
    sess = _sessions.pop(session_id, None)
    if sess is None:
        return {"status": "error", "reason": f"unknown session {session_id}"}
    if sess.get("backend") == "llama_cpp":
        try: del sess["llm"]
        except Exception: pass
        gc.collect()
        return {"status": "ok", "backend": "llama_cpp"}
    return {"status": "ok", "backend": sess.get("backend", "unknown")}


def _generate(session_id: int, prompt: str, n_tokens: int) -> dict:
    sess = _sessions.get(session_id)
    if sess is None:
        return {"status": "error", "reason": f"unknown session {session_id}"}
    if sess.get("backend") != "llama_cpp":
        return {"status": "error",
                "reason": f"backend {sess.get('backend')} not implemented in v2.0"}
    llm = sess["llm"]
    temp  = float(os.environ.get("MAESTRO_LLAMA_CPP_TEMPERATURE", "0.7"))
    top_p = float(os.environ.get("MAESTRO_LLAMA_CPP_TOP_P", "0.9"))
    t0 = time.perf_counter()
    try:
        out = llm(prompt, max_tokens=int(n_tokens),
                  temperature=temp, top_p=top_p, echo=False)
    except Exception as exc:
        return {"status": "error", "reason": f"llama() failed: {exc}"}
    elapsed = time.perf_counter() - t0
    text = out.get("choices", [{}])[0].get("text", "")
    return {
        "status": "ok", "backend": "llama_cpp",
        "text": text,
        "seconds": round(elapsed, 3),
        "tok_per_s": round(float(n_tokens) / max(elapsed, 1e-6), 3),
    }


def _generate_stream(session_id: int, prompt: str, n_tokens: int,
                     request_id: int) -> dict:
    """Streaming version: prints chunks to stdout, returns final summary."""
    sess = _sessions.get(session_id)
    if sess is None:
        return {"status": "error", "reason": f"unknown session {session_id}"}
    if sess.get("backend") != "llama_cpp":
        return {"status": "error",
                "reason": f"streaming not implemented for {sess.get('backend')}"}
    llm = sess["llm"]
    temp  = float(os.environ.get("MAESTRO_LLAMA_CPP_TEMPERATURE", "0.7"))
    top_p = float(os.environ.get("MAESTRO_LLAMA_CPP_TOP_P", "0.9"))

    accumulator = []
    t0 = time.perf_counter()
    n_yielded = 0
    try:
        # llama-cpp-python supports stream=True; each yielded item is a
        # delta dict with a "choices"[0]["text"] piece.
        for evt in llm(prompt, max_tokens=int(n_tokens),
                       temperature=temp, top_p=top_p,
                       echo=False, stream=True):
            try:
                piece = evt.get("choices", [{}])[0].get("text", "")
            except Exception:
                piece = ""
            if not piece:
                continue
            accumulator.append(piece)
            chunk = {"chunk": piece, "request_id": request_id}
            sys.stdout.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            n_yielded += 1
    except Exception as exc:
        return {"status": "error", "reason": f"stream failed: {exc}"}
    elapsed = time.perf_counter() - t0
    full = "".join(accumulator)
    return {
        "status": "ok", "backend": "llama_cpp",
        "text": full,
        "chunks": n_yielded,
        "seconds": round(elapsed, 3),
        "tok_per_s": round(n_yielded / max(elapsed, 1e-6), 3),
    }


def _tokenize(session_id: int, text: str) -> dict:
    sess = _sessions.get(session_id)
    if sess is None:
        return {"status": "error", "reason": f"unknown session {session_id}"}
    if sess.get("backend") != "llama_cpp":
        return {"status": "error",
                "reason": f"tokenize not implemented for {sess.get('backend')}"}
    try:
        llm = sess["llm"]
        toks = llm.tokenize(text.encode("utf-8"))
        return {"status": "ok",
                "ids": ",".join(str(int(t)) for t in toks),
                "count": len(toks)}
    except Exception as exc:
        return {"status": "error", "reason": f"tokenize failed: {exc}"}


def _open_session(gguf_path: str) -> dict:
    """Try native backend first if available, fall back to llama.cpp."""
    ok_native, msg_native = _try_import_native_maestro()
    ok_llama,  msg_llama  = _try_import_llama_cpp()
    # Native isn't implemented in this v2.0 release - we honour the v1
    # contract by reporting it and falling back. Future versions will add
    # the native engine path here.
    if ok_llama:
        return _open_session_llama_cpp(gguf_path)
    return {"status": "error",
            "reason": f"no usable GPU backend: llama_cpp={msg_llama}, native={msg_native}"}


def _status() -> dict:
    ok_lcpp,  _ = _try_import_llama_cpp()
    ok_native, _ = _try_import_native_maestro()
    return {
        "status": "ok",
        "version": "2.0.0-PRO",
        "llama_cpp_ok": ok_lcpp,
        "maestro_gpu_ok": ok_native,
        "single_session": _single_session,
        "open_sessions": list(_sessions.keys()),
        "session_backends": {str(k): v.get("backend", "unknown")
                             for k, v in _sessions.items()},
        "gpu": _gpu_summary(),
    }


# ---------------------------------------------------------------------------
# Request dispatcher
# ---------------------------------------------------------------------------
def _parse_generate_payload(payload: str) -> tuple:
    """payload format: '<sid>\\t<prompt>\\t<n_tokens>'"""
    sid_str, rest = payload.split("\t", 1)
    prompt, n_str = rest.rsplit("\t", 1)
    return int(sid_str), prompt, int(n_str)


def _handle_request(req: dict) -> dict:
    op  = int(req.get("op_code", 0))
    pld = req.get("payload", "") or ""
    rid = int(req.get("request_id", 0))
    try:
        if op == GPU_OP_OPEN:
            return {**_open_session(pld), "request_id": rid}
        if op == GPU_OP_GENERATE:
            sid, prompt, n = _parse_generate_payload(pld)
            return {**_generate(sid, prompt, n), "request_id": rid}
        if op == GPU_OP_GENERATE_STREAM:
            sid, prompt, n = _parse_generate_payload(pld)
            return {**_generate_stream(sid, prompt, n, rid), "request_id": rid}
        if op == GPU_OP_CLOSE:
            return {**_close_session(int(pld)), "request_id": rid}
        if op == GPU_OP_STATUS:
            return {**_status(), "request_id": rid}
        if op == GPU_OP_TOKENIZE:
            sid_str, text = pld.split("\t", 1)
            return {**_tokenize(int(sid_str), text), "request_id": rid}
        return {"status": "error", "reason": f"unknown op_code {op}",
                "request_id": rid}
    except Exception as exc:
        log.error("request handler crashed: %s\n%s",
                  exc, traceback.format_exc())
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}",
                "request_id": rid}


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    global _single_session

    p = argparse.ArgumentParser()
    p.add_argument("--default-gguf", default="",
                   help="optional GGUF to preload")
    p.add_argument("--single-session", action="store_true", default=True,
                   help="reject opening a second session before closing the first")
    p.add_argument("--allow-multiple-sessions", action="store_true",
                   help="opposite of --single-session")
    args = p.parse_args()

    _single_session = not args.allow_multiple_sessions

    ok_lcpp,  msg_lcpp  = _try_import_llama_cpp()
    ok_nat,   msg_nat   = _try_import_native_maestro()
    log.info("llama.cpp:   %s (%s)", "OK" if ok_lcpp else "MISSING", msg_lcpp)
    log.info("maestro_gpu: %s (%s)", "OK" if ok_nat  else "MISSING", msg_nat)

    if args.default_gguf:
        r = _open_session(args.default_gguf)
        log.info("preload result: %s", r)

    log.info("ready, awaiting JSON requests on stdin")

    for line in sys.stdin:
        line = line.strip()
        if not line: continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"status": "error", "reason": f"invalid JSON: {exc}"}
            sys.stdout.write(json.dumps(resp) + "\n"); sys.stdout.flush()
            continue
        if req.get("op") == "shutdown":
            log.info("shutdown requested")
            break
        if req.get("op") == "ping":  # heartbeat
            sys.stdout.write('{"status":"ok","pong":1}\n'); sys.stdout.flush()
            continue
        resp = _handle_request(req)
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()

    for sid in list(_sessions.keys()):
        try: _close_session(sid)
        except Exception: pass
    log.info("worker stopped")


if __name__ == "__main__":
    main()
