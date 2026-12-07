"""
maestro_unified_client.py - PRO release (v2.0)
==============================================

High-level Python client for the Maestro Unified Daemon.

Major v2 changes:
  - Persistent connection pool: avoids one CreateFileW per request, which
    was the dominant cost when MaestroLinear was used inside a training
    loop (hundreds of layers x forward/backward pass).
  - TCP transport with HMAC-SHA256 challenge auth: lets the Workstation
    offload MatMul jobs to the Server (or vice versa).
  - Endpoint syntax: pipe://./maestro_unified, tcp://host:port.
  - Tensor cache helpers: upload weights once, reference by id on every
    call. Cuts pipe bandwidth for training by >90%.
  - Streaming GPU generation (gpu_generate_stream): tokens arrive as
    chunks instead of one big blob at the end.
  - Health/snapshot/metrics queries via the CTL service.

Backward compatibility: every v1 method (load_model, compute_matmul,
gpu_open_session, ...) keeps the same signature. v1 callers just drop in.

IMPORTANT: All ctypes calls have explicit argtypes/restype. Without these,
ctypes on 64-bit Windows treats HANDLE/pointer returns as c_int (32-bit),
which silently truncates high-bit handles and produces hangs. This was
the v1 "test 2 freezes at 172 KB" bug.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import hmac
import os
import socket
import struct
import sys
import threading
import time
import secrets
from contextlib import contextmanager
from typing import Optional, Tuple, Iterator, Callable, List
from urllib.parse import urlparse

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Wire-protocol constants (mirror maestro_unified_proto.h v2)
# ---------------------------------------------------------------------------

PIPE_NAME       = r"\\.\pipe\maestro_unified"
MAGIC           = 0x554E4946
VERSION         = 2
VERSION_LEGACY  = 1
CONNECT_TIMEOUT = 2000  # ms

SVC_RAM, SVC_CPU, SVC_GPU, SVC_CTL, SVC_PING = 1, 2, 3, 4, 255

RAM_OP_LOAD,  RAM_OP_QUERY, RAM_OP_LIST,  RAM_OP_UNLOAD, RAM_OP_TOUCH = 1, 2, 3, 4, 5
RAM_OP_STORE_TENSOR, RAM_OP_GET_TENSOR_INFO, RAM_OP_DROP_TENSOR, RAM_OP_LIST_TENSORS = 6, 7, 8, 9

CPU_OP_MATMUL,         CPU_OP_ATTENTION       = 1, 2
CPU_OP_CACHE_STATS,    CPU_OP_CACHE_CLEAR     = 3, 4
CPU_OP_MATMUL_CACHED,  CPU_OP_ATTENTION_CACHED = 5, 6

GPU_OP_OPEN, GPU_OP_GENERATE, GPU_OP_CLOSE, GPU_OP_STATUS, GPU_OP_GENERATE_STREAM, GPU_OP_TOKENIZE = 1, 2, 3, 4, 5, 6

CTL_OP_PING, CTL_OP_VERSION, CTL_OP_HEALTH, CTL_OP_SNAPSHOT, CTL_OP_GPU_RESTART, CTL_OP_SHUTDOWN = 1, 2, 3, 4, 5, 6

UNI_OK, UNI_BAD_REQUEST, UNI_INTERNAL, UNI_UNSUPPORTED, UNI_NOT_FOUND = 0, 1, 2, 3, 4
UNI_NOT_AVAILABLE, UNI_BUSY, UNI_TIMEOUT, UNI_PERMISSION_DENIED = 5, 6, 7, 8
UNI_STREAM_CHUNK, UNI_STREAM_END = 100, 101

UNI_FLAG_STREAMING        = 0x00000001
UNI_FLAG_CHUNK_INDEX_SHIFT = 8

DTYPE_FP32, DTYPE_FP16, DTYPE_BF16, DTYPE_INT8 = 1, 2, 3, 4

REQ_FMT  = "<IIIIQQ"        # magic, version, service, op, payload_size, request_id
RESP_FMT = "<IIIIQQQ"       # magic, version, status, flags, result_size, handle, request_id
REQ_LEN  = struct.calcsize(REQ_FMT)
RESP_LEN = struct.calcsize(RESP_FMT)
assert REQ_LEN  == 32, REQ_LEN
assert RESP_LEN == 40, RESP_LEN


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class MaestroError(RuntimeError):
    """Base error."""

class MaestroDaemonUnavailable(MaestroError):
    """Daemon not running / pipe or TCP endpoint unreachable."""

class MaestroServiceUnavailable(MaestroError):
    """The targeted sub-service (RAM/CPU/GPU) is not initialised."""

class MaestroAuthError(MaestroError):
    """TCP auth handshake failed."""


# ---------------------------------------------------------------------------
# ctypes for the pipe transport (Windows only)
# ---------------------------------------------------------------------------

_IS_WINDOWS = sys.platform == "win32"

if _IS_WINDOWS:
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _kernel32.CreateFileW.argtypes = [
        wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p,
        wt.DWORD,   wt.DWORD, ctypes.c_void_p,
    ]
    _kernel32.CreateFileW.restype = ctypes.c_void_p

    _kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    _kernel32.CloseHandle.restype  = wt.BOOL

    _kernel32.WriteFile.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, wt.DWORD,
        ctypes.POINTER(wt.DWORD), ctypes.c_void_p,
    ]
    _kernel32.WriteFile.restype = wt.BOOL

    _kernel32.ReadFile.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, wt.DWORD,
        ctypes.POINTER(wt.DWORD), ctypes.c_void_p,
    ]
    _kernel32.ReadFile.restype = wt.BOOL

    _kernel32.WaitNamedPipeW.argtypes = [wt.LPCWSTR, wt.DWORD]
    _kernel32.WaitNamedPipeW.restype  = wt.BOOL

    _kernel32.MapViewOfFile.argtypes = [
        ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_size_t,
    ]
    _kernel32.MapViewOfFile.restype = ctypes.c_void_p

    _kernel32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    _kernel32.UnmapViewOfFile.restype  = wt.BOOL

    GENERIC_READ         = 0x80000000
    GENERIC_WRITE        = 0x40000000
    OPEN_EXISTING        = 3
    ERROR_PIPE_BUSY      = 231
    FILE_MAP_READ        = 0x0004
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value


# ---------------------------------------------------------------------------
# Transport abstraction
# ---------------------------------------------------------------------------

class _Transport:
    """One persistent connection. Sub-classes implement read/write/close."""
    def write(self, data: bytes) -> None: raise NotImplementedError
    def read(self, n: int) -> bytes:      raise NotImplementedError
    def close(self) -> None:              raise NotImplementedError
    def is_pipe(self) -> bool:            return False


class _PipeTransport(_Transport):
    """Windows named pipe transport, persistent (handle stays open)."""

    def __init__(self, name: str = PIPE_NAME, timeout_ms: int = CONNECT_TIMEOUT):
        if not _IS_WINDOWS:
            raise MaestroError("Pipe transport requires Windows.")
        last_err = 0
        for _ in range(3):
            h = _kernel32.CreateFileW(
                name, GENERIC_READ | GENERIC_WRITE,
                0, None, OPEN_EXISTING, 0, None,
            )
            if h is None:
                raise MaestroDaemonUnavailable(
                    f"CreateFileW({name}) returned NULL")
            if h != INVALID_HANDLE_VALUE:
                self._h = h
                self._closed = False
                return
            last_err = ctypes.get_last_error()
            if last_err != ERROR_PIPE_BUSY:
                raise MaestroDaemonUnavailable(
                    f"CreateFileW({name}) GLE={last_err} - daemon running?")
            if not _kernel32.WaitNamedPipeW(name, timeout_ms):
                raise MaestroDaemonUnavailable(
                    f"WaitNamedPipeW timed out for {name}")
        raise MaestroDaemonUnavailable("Could not open pipe.")

    def is_pipe(self) -> bool: return True

    def write(self, data: bytes) -> None:
        n = len(data)
        if n == 0: return
        buf = (ctypes.c_char * n).from_buffer_copy(data)
        base = ctypes.addressof(buf)
        off = 0
        while off < n:
            w = wt.DWORD(0)
            ok = _kernel32.WriteFile(self._h, ctypes.c_void_p(base + off),
                                     n - off, ctypes.byref(w), None)
            if not ok:
                raise MaestroError(f"WriteFile GLE={ctypes.get_last_error()}")
            if w.value == 0:
                raise MaestroError("WriteFile returned 0 (pipe closed)")
            off += w.value

    def read(self, n: int) -> bytes:
        if n == 0: return b""
        buf = (ctypes.c_char * n)()
        base = ctypes.addressof(buf)
        off = 0
        while off < n:
            got = wt.DWORD(0)
            ok = _kernel32.ReadFile(self._h, ctypes.c_void_p(base + off),
                                    n - off, ctypes.byref(got), None)
            if not ok:
                raise MaestroError(f"ReadFile GLE={ctypes.get_last_error()}")
            if got.value == 0:
                raise MaestroError("ReadFile returned 0 (pipe closed)")
            off += got.value
        return bytes(buf)

    def close(self) -> None:
        if not self._closed and self._h:
            _kernel32.CloseHandle(self._h)
            self._h = 0
            self._closed = True


class _TcpTransport(_Transport):
    """TCP transport. Performs HMAC-SHA256 challenge-response after connect."""

    def __init__(self, host: str, port: int, auth_token: str, timeout: float = 5.0):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.connect((host, port))
        except OSError as exc:
            s.close()
            raise MaestroDaemonUnavailable(
                f"TCP connect to {host}:{port} failed: {exc}")
        s.settimeout(None)
        # Auth handshake: receive 32-byte nonce, respond with HMAC(key, nonce)
        try:
            nonce = self._recv_exact(s, 32)
            mac = hmac.new(auth_token.encode("utf-8"), nonce,
                           hashlib.sha256).digest()
            s.sendall(mac)
            ack = self._recv_exact(s, 1)
            if ack != b"\x01":
                raise MaestroAuthError("TCP auth failed (wrong token?)")
        except (OSError, MaestroAuthError) as exc:
            s.close()
            if isinstance(exc, MaestroAuthError): raise
            raise MaestroDaemonUnavailable(f"TCP auth handshake: {exc}")
        self._s = s

    @staticmethod
    def _recv_exact(s: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = s.recv(n - len(buf))
            if not chunk:
                raise MaestroDaemonUnavailable("TCP connection closed")
            buf.extend(chunk)
        return bytes(buf)

    def write(self, data: bytes) -> None:
        try: self._s.sendall(data)
        except OSError as exc: raise MaestroError(f"TCP send: {exc}")

    def read(self, n: int) -> bytes:
        return self._recv_exact(self._s, n)

    def close(self) -> None:
        try: self._s.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        try: self._s.close()
        except OSError: pass


# ---------------------------------------------------------------------------
# Connection pool: many concurrent callers share a bounded set of persistent
# transports, with thread-safe checkout/return.
# ---------------------------------------------------------------------------

class _ConnectionPool:
    def __init__(self, factory: Callable[[], _Transport], max_size: int = 8):
        self._factory = factory
        self._max = max_size
        self._pool: List[_Transport] = []
        self._inflight = 0
        self._mtx = threading.Lock()
        self._cv  = threading.Condition(self._mtx)
        self._closed = False

    @contextmanager
    def acquire(self) -> Iterator[_Transport]:
        with self._cv:
            while True:
                if self._closed:
                    raise MaestroError("connection pool closed")
                if self._pool:
                    t = self._pool.pop()
                    break
                if self._inflight < self._max:
                    self._inflight += 1
                    t = None
                    break
                self._cv.wait()
            # Outside the lock: open a new transport if needed
        if t is None:
            try:
                t = self._factory()
            except Exception:
                with self._cv:
                    self._inflight -= 1
                    self._cv.notify()
                raise
        broken = False
        try:
            yield t
        except (MaestroError, OSError):
            broken = True
            raise
        finally:
            if broken:
                try: t.close()
                except Exception: pass
                with self._cv:
                    self._inflight -= 1
                    self._cv.notify()
            else:
                with self._cv:
                    if self._closed:
                        try: t.close()
                        except Exception: pass
                        self._inflight -= 1
                    else:
                        self._pool.append(t)
                    self._cv.notify()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            for t in self._pool:
                try: t.close()
                except Exception: pass
            self._pool.clear()
            self._cv.notify_all()


# ---------------------------------------------------------------------------
# MaestroUnifiedClient
# ---------------------------------------------------------------------------

def _parse_endpoint(endpoint: str) -> tuple:
    """Returns (kind, host_or_name, port). kind in ('pipe', 'tcp')."""
    if endpoint.startswith(r"\\."):
        return ("pipe", endpoint, 0)
    u = urlparse(endpoint)
    scheme = u.scheme.lower()
    if scheme == "pipe":
        return ("pipe", PIPE_NAME, 0)
    if scheme == "tcp":
        if not u.hostname:
            raise ValueError(f"tcp endpoint missing host: {endpoint}")
        return ("tcp", u.hostname, u.port or 9100)
    raise ValueError(f"unsupported transport scheme: {scheme}")


class MaestroUnifiedClient:
    """Thread-safe client with persistent connection pool.

    Examples
    --------
    Local pipe (default):
        cli = MaestroUnifiedClient()

    Remote TCP (workstation -> server):
        cli = MaestroUnifiedClient("tcp://10.0.0.42:9100",
                                   auth_token="my-pre-shared-key")

    Use the same instance from multiple threads. Reuse it across many
    calls - the pool keeps connections warm.
    """

    def __init__(self, endpoint: str = "pipe://", auth_token: str = "",
                 pool_size: int = 8):
        kind, host, port = _parse_endpoint(endpoint)
        if kind == "pipe":
            pipe_name = host if host.startswith(r"\\.") else PIPE_NAME
            self._endpoint_str = f"pipe://{pipe_name}"
            self._factory = lambda: _PipeTransport(pipe_name)
        else:
            self._endpoint_str = f"tcp://{host}:{port}"
            if not auth_token:
                raise ValueError("tcp endpoint requires auth_token")
            self._factory = lambda: _TcpTransport(host, port, auth_token)
        self._pool = _ConnectionPool(self._factory, max_size=pool_size)
        self._req_counter = 0
        self._counter_lock = threading.Lock()

    @property
    def endpoint(self) -> str:
        return self._endpoint_str

    def close(self) -> None:
        self._pool.close()

    def __enter__(self):  return self
    def __exit__(self, *exc): self.close()

    # ------------------------------------------------------------------- internals
    def _next_request_id(self) -> int:
        with self._counter_lock:
            self._req_counter += 1
            return self._req_counter

    def _call(self, service: int, op: int, payload: bytes,
              timeout_ms: int = 60000) -> Tuple[int, int, int, bytes]:
        """Returns (status, flags, handle, body). Raises on transport failure."""
        rid = self._next_request_id()
        header = struct.pack(REQ_FMT, MAGIC, VERSION, service, op,
                             len(payload), rid)
        with self._pool.acquire() as t:
            t.write(header)
            if payload:
                t.write(payload)
            resp = t.read(RESP_LEN)
            (magic, ver, status, flags,
             result_size, handle, _rid) = struct.unpack(RESP_FMT, resp)
            if magic != MAGIC or ver not in (VERSION, VERSION_LEGACY):
                raise MaestroError(f"bad response magic/version: {magic:#x}/{ver}")
            body = t.read(result_size) if result_size else b""
        return status, flags, handle, body

    def _call_streaming(self, service: int, op: int, payload: bytes,
                        on_chunk: Callable[[bytes, int], None],
                        timeout_ms: int = 600000):
        """Sends one request, reads chunks until the terminal frame."""
        rid = self._next_request_id()
        header = struct.pack(REQ_FMT, MAGIC, VERSION, service, op,
                             len(payload), rid)
        with self._pool.acquire() as t:
            t.write(header)
            if payload:
                t.write(payload)
            while True:
                resp = t.read(RESP_LEN)
                magic, ver, status, flags, result_size, handle, _rid = \
                    struct.unpack(RESP_FMT, resp)
                if magic != MAGIC:
                    raise MaestroError(f"bad magic: {magic:#x}")
                body = t.read(result_size) if result_size else b""
                if status == UNI_STREAM_CHUNK:
                    chunk_idx = flags >> UNI_FLAG_CHUNK_INDEX_SHIFT
                    on_chunk(body, chunk_idx)
                    continue
                # terminal frame
                if status != UNI_OK:
                    self._check_status("stream", status, body)
                return body  # final JSON body

    @staticmethod
    def _check_status(svc: str, status: int, body: bytes = b"") -> None:
        if status == UNI_OK: return
        msg_map = {
            UNI_BAD_REQUEST:   f"{svc}: bad request",
            UNI_INTERNAL:      f"{svc}: internal error",
            UNI_UNSUPPORTED:   f"{svc}: unsupported op",
            UNI_NOT_FOUND:     f"{svc}: not found",
            UNI_NOT_AVAILABLE: f"{svc}: service not available",
            UNI_BUSY:          f"{svc}: busy",
            UNI_TIMEOUT:       f"{svc}: timeout",
            UNI_PERMISSION_DENIED: f"{svc}: permission denied",
        }
        msg = msg_map.get(status, f"{svc}: status={status}")
        if body:
            try: msg += f" ({body.decode('utf-8', errors='replace')})"
            except Exception: pass
        if status == UNI_NOT_AVAILABLE:
            raise MaestroServiceUnavailable(msg)
        raise MaestroError(msg)

    # --------------------------------------------------------------------- ping
    def ping(self) -> bool:
        try:
            status, _, _, body = self._call(SVC_PING, 0, b"")
            return status == UNI_OK and body == b"pong"
        except MaestroDaemonUnavailable:
            return False
        except MaestroError:
            return False

    def version(self) -> str:
        status, _, _, body = self._call(SVC_CTL, CTL_OP_VERSION, b"")
        self._check_status("CTL/version", status, body)
        return body.decode("utf-8", errors="replace")

    def health(self) -> dict:
        import json
        status, _, _, body = self._call(SVC_CTL, CTL_OP_HEALTH, b"")
        self._check_status("CTL/health", status, body)
        return json.loads(body.decode("utf-8", errors="replace"))

    def snapshot(self) -> dict:
        import json
        status, _, _, body = self._call(SVC_CTL, CTL_OP_SNAPSHOT, b"")
        self._check_status("CTL/snapshot", status, body)
        return json.loads(body.decode("utf-8", errors="replace"))

    def restart_gpu(self) -> None:
        status, _, _, body = self._call(SVC_CTL, CTL_OP_GPU_RESTART, b"")
        self._check_status("CTL/restart_gpu", status, body)

    # ---------------------------------------------------------------------- RAM
    def load_model(self, path: str) -> int:
        status, _, handle, body = self._call(
            SVC_RAM, RAM_OP_LOAD, os.fspath(path).encode("utf-8"),
            timeout_ms=30000)
        self._check_status("RAM/load", status, body)
        return int(handle)

    def query_model(self, model_id: int) -> dict:
        status, _, handle, body = self._call(
            SVC_RAM, RAM_OP_QUERY, struct.pack("<I", int(model_id)))
        self._check_status("RAM/query", status, body)
        parts = body.decode("utf-8", errors="replace").split("\t", 2)
        return {
            "model_id":   int(handle),
            "size_bytes": int(parts[0]) if parts and parts[0] else 0,
            "xxhash":     parts[1] if len(parts) > 1 else "",
            "path":       parts[2] if len(parts) > 2 else "",
        }

    def list_models(self) -> list:
        status, _, _, body = self._call(SVC_RAM, RAM_OP_LIST, b"")
        self._check_status("RAM/list", status, body)
        out = []
        for line in body.decode("utf-8", errors="replace").splitlines():
            if not line.strip(): continue
            parts = line.split("\t", 3)
            if len(parts) >= 4:
                out.append({"model_id": int(parts[0]),
                            "size_bytes": int(parts[1]),
                            "xxhash": parts[2],
                            "path": parts[3]})
        return out

    def unload_model(self, model_id: int) -> None:
        status, _, _, body = self._call(
            SVC_RAM, RAM_OP_UNLOAD, struct.pack("<I", int(model_id)))
        self._check_status("RAM/unload", status, body)

    def touch_model(self, model_id: int) -> None:
        status, _, _, body = self._call(
            SVC_RAM, RAM_OP_TOUCH, struct.pack("<I", int(model_id)),
            timeout_ms=120000)
        self._check_status("RAM/touch", status, body)

    # ------------------------------------------------------------- tensor cache
    def store_tensor(self, arr: NDArray) -> int:
        """Upload a tensor to the daemon. Returns a stable tensor_id."""
        if arr.dtype == np.float32:
            dtype = DTYPE_FP32
        elif arr.dtype == np.float16:
            dtype = DTYPE_FP16
        elif arr.dtype == np.int8:
            dtype = DTYPE_INT8
        else:
            raise ValueError(f"unsupported dtype {arr.dtype}")
        if arr.ndim < 1 or arr.ndim > 8:
            raise ValueError(f"unsupported ndim {arr.ndim}")
        c = np.ascontiguousarray(arr)
        hdr = struct.pack("<II", dtype, c.ndim) + b"".join(
            struct.pack("<I", int(d)) for d in c.shape)
        payload = hdr + c.tobytes()
        status, _, handle, body = self._call(
            SVC_RAM, RAM_OP_STORE_TENSOR, payload, timeout_ms=120000)
        self._check_status("RAM/store_tensor", status, body)
        return int(handle)

    def drop_tensor(self, tensor_id: int) -> None:
        status, _, _, body = self._call(
            SVC_RAM, RAM_OP_DROP_TENSOR,
            struct.pack("<Q", int(tensor_id)))
        self._check_status("RAM/drop_tensor", status, body)

    def list_tensors(self) -> list:
        status, _, _, body = self._call(SVC_RAM, RAM_OP_LIST_TENSORS, b"")
        self._check_status("RAM/list_tensors", status, body)
        out = []
        for line in body.decode("utf-8", errors="replace").splitlines():
            if not line.strip(): continue
            parts = line.split("\t")
            if len(parts) >= 5:
                out.append({"tensor_id": int(parts[0]),
                            "dtype": int(parts[1]),
                            "shape": parts[2],
                            "bytes": int(parts[3]),
                            "hash": parts[4],
                            "accesses": int(parts[5]) if len(parts) > 5 else 0})
        return out

    # --------------------------------------------------------------- CPU compute
    def compute_matmul(self, A: NDArray[np.float32],
                       B: NDArray[np.float32]) -> NDArray[np.float32]:
        """Plain MatMul, inline tensors."""
        if A.ndim != 2 or B.ndim != 2:
            raise ValueError("A, B must be 2-D")
        if A.dtype != np.float32 or B.dtype != np.float32:
            raise ValueError("A, B must be dtype=float32")
        if A.shape[1] != B.shape[0]:
            raise ValueError(f"shape mismatch: {A.shape} @ {B.shape}")
        M, K = A.shape; _, N = B.shape
        Ac = np.ascontiguousarray(A); Bc = np.ascontiguousarray(B)
        payload = struct.pack("<III", M, N, K) + Ac.tobytes() + Bc.tobytes()
        status, _, handle, body = self._call(
            SVC_CPU, CPU_OP_MATMUL, payload, timeout_ms=120000)
        self._check_status("CPU/matmul", status, body)
        return self._extract_float_result(handle, body, M * N * 4, (M, N))

    def compute_matmul_cached(self,
                              A: NDArray[np.float32],
                              B_tensor_id: int,
                              N: int) -> NDArray[np.float32]:
        """MatMul where B is referenced by tensor_id. A is sent inline.

        Used by training: weights are cached server-side once, only
        activations are sent on every forward pass. Bandwidth drops by
        >90% for typical layers.
        """
        if A.ndim != 2 or A.dtype != np.float32:
            raise ValueError("A must be 2-D float32")
        M, K = A.shape
        Ac = np.ascontiguousarray(A)
        # header: M, N, K, mode_A=0 (inline), mode_B=1 (id)
        payload = (struct.pack("<IIIII", M, N, K, 0, 1)
                   + Ac.tobytes()
                   + struct.pack("<Q", int(B_tensor_id)))
        status, _, handle, body = self._call(
            SVC_CPU, CPU_OP_MATMUL_CACHED, payload, timeout_ms=120000)
        self._check_status("CPU/matmul_cached", status, body)
        return self._extract_float_result(handle, body, M * N * 4, (M, N))

    def compute_attention(self, Q, K, V) -> NDArray[np.float32]:
        for n, a in (("Q", Q), ("K", K), ("V", V)):
            if a.ndim != 4 or a.dtype != np.float32:
                raise ValueError(f"{n} must be 4-D float32")
        if Q.shape != K.shape or Q.shape != V.shape:
            raise ValueError(f"Q/K/V shape mismatch: {Q.shape} {K.shape} {V.shape}")
        B, S, H, D = Q.shape
        Qc = np.ascontiguousarray(Q); Kc = np.ascontiguousarray(K); Vc = np.ascontiguousarray(V)
        payload = (struct.pack("<IIII", B, S, H, D)
                   + Qc.tobytes() + Kc.tobytes() + Vc.tobytes())
        status, _, handle, body = self._call(
            SVC_CPU, CPU_OP_ATTENTION, payload, timeout_ms=120000)
        self._check_status("CPU/attention", status, body)
        return self._extract_float_result(handle, body,
                                          B*S*H*D*4, (B, S, H, D))

    def cpu_cache_stats(self) -> dict:
        import json
        status, _, _, body = self._call(SVC_CPU, CPU_OP_CACHE_STATS, b"")
        self._check_status("CPU/cache_stats", status, body)
        return json.loads(body.decode("utf-8", errors="replace"))

    def cpu_cache_clear(self) -> None:
        status, _, _, body = self._call(SVC_CPU, CPU_OP_CACHE_CLEAR, b"")
        self._check_status("CPU/cache_clear", status, body)

    def _extract_float_result(self, handle: int, body: bytes,
                              expected_bytes: int,
                              shape: tuple) -> NDArray[np.float32]:
        """Pipe path: handle is a duplicated section. TCP path: body has data."""
        if body:
            # TCP fallback: result delivered inline
            return np.frombuffer(body, dtype=np.float32).reshape(shape).copy()
        # Pipe path: handle is a section, map it
        if not _IS_WINDOWS:
            raise MaestroError("expected inline body on non-Windows")
        addr = _kernel32.MapViewOfFile(
            ctypes.c_void_p(handle), FILE_MAP_READ, 0, 0, expected_bytes,
        )
        if not addr:
            gle = ctypes.get_last_error()
            _kernel32.CloseHandle(ctypes.c_void_p(handle))
            raise MaestroError(
                f"MapViewOfFile failed GLE={gle} handle={handle:#x}")
        try:
            buf_t = (ctypes.c_byte * expected_bytes).from_address(addr)
            arr = np.frombuffer(buf_t, dtype=np.float32).reshape(shape).copy()
        finally:
            _kernel32.UnmapViewOfFile(ctypes.c_void_p(addr))
            _kernel32.CloseHandle(ctypes.c_void_p(handle))
        return arr

    # ---------------------------------------------------------------------- GPU
    def gpu_status(self) -> dict:
        status, _, _, body = self._call(SVC_GPU, GPU_OP_STATUS, b"",
                                        timeout_ms=10000)
        if status == UNI_NOT_AVAILABLE:
            return {"status": "error", "reason": "GPU service not enabled"}
        return self._parse_gpu_body(body)

    def gpu_open_session(self, gguf_path: str) -> int:
        payload = os.fspath(gguf_path).encode("utf-8")
        status, _, _, body = self._call(SVC_GPU, GPU_OP_OPEN, payload,
                                        timeout_ms=20*60*1000)
        result = self._parse_gpu_body(body)
        if status != UNI_OK or result.get("status") != "ok":
            raise MaestroServiceUnavailable(
                f"gpu_open_session failed: {result.get('reason', 'unknown')}")
        return int(result["session_id"])

    def gpu_generate(self, session_id: int, prompt: str, n_tokens: int = 8) -> dict:
        body_str = f"{int(session_id)}\t{prompt}\t{int(n_tokens)}"
        status, _, _, body = self._call(
            SVC_GPU, GPU_OP_GENERATE, body_str.encode("utf-8"),
            timeout_ms=10*60*1000)
        result = self._parse_gpu_body(body)
        if status != UNI_OK or result.get("status") != "ok":
            raise MaestroError(
                f"gpu_generate failed: {result.get('reason', 'unknown')}")
        return result

    def gpu_generate_stream(self, session_id: int, prompt: str,
                            n_tokens: int = 64,
                            on_token: Optional[Callable[[str], None]] = None
                            ) -> dict:
        """Streaming generation. on_token is called for each chunk (a piece
        of text). Returns the final summary dict."""
        import json
        body_str = f"{int(session_id)}\t{prompt}\t{int(n_tokens)}"
        chunks: List[str] = []

        def handle_chunk(raw: bytes, idx: int):
            try:
                obj = json.loads(raw.decode("utf-8", errors="replace"))
                txt = obj.get("chunk", "")
                chunks.append(txt)
                if on_token: on_token(txt)
            except Exception:
                pass

        final = self._call_streaming(
            SVC_GPU, GPU_OP_GENERATE_STREAM,
            body_str.encode("utf-8"), handle_chunk,
            timeout_ms=30*60*1000)
        result = self._parse_gpu_body(final)
        result.setdefault("text", "".join(chunks))
        return result

    def gpu_close_session(self, session_id: int) -> None:
        status, _, _, body = self._call(
            SVC_GPU, GPU_OP_CLOSE,
            str(int(session_id)).encode("utf-8"), timeout_ms=10000)
        if status != UNI_OK:
            self._check_status("GPU/close", status, body)

    def _parse_gpu_body(self, body: bytes) -> dict:
        import json
        if not body:
            return {"status": "error", "reason": "empty response"}
        text = body.decode("utf-8", errors="replace").strip()
        try: return json.loads(text)
        except json.JSONDecodeError: pass
        for line in text.splitlines():
            line = line.strip()
            if not line or not line.startswith("{"): continue
            try: return json.loads(line)
            except json.JSONDecodeError: continue
        return {"status": "error", "reason": "invalid JSON", "raw": text[:200]}


# ---------------------------------------------------------------------------
# Process-global default client (used by MaestroLinear in the training code)
# ---------------------------------------------------------------------------

_default_client: Optional[MaestroUnifiedClient] = None
_default_client_lock = threading.Lock()


def get_default_client(endpoint: str = "pipe://",
                       auth_token: str = "",
                       pool_size: int = 8) -> Optional[MaestroUnifiedClient]:
    """Returns a shared client, creating it on first use. Returns None if
    the daemon can't be reached (training code should fall back to torch).
    Reads MAESTRO_ENDPOINT / MAESTRO_AUTH_TOKEN env vars if set."""
    global _default_client
    if _default_client is not None:
        return _default_client
    ep   = os.environ.get("MAESTRO_ENDPOINT", endpoint) or endpoint
    tok  = os.environ.get("MAESTRO_AUTH_TOKEN", auth_token) or auth_token
    with _default_client_lock:
        if _default_client is not None:
            return _default_client
        try:
            c = MaestroUnifiedClient(ep, auth_token=tok, pool_size=pool_size)
            if not c.ping():
                c.close()
                return None
            _default_client = c
            return c
        except Exception:
            return None


def close_default_client() -> None:
    global _default_client
    with _default_client_lock:
        if _default_client is not None:
            try: _default_client.close()
            except Exception: pass
            _default_client = None
