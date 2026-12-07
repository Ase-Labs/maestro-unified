/*
 * maestro_unified_proto.h - Wire protocol for the Maestro Unified Daemon.
 * =======================================================================
 * Version 2 - PRO release.
 *
 * One named pipe (\\.\pipe\maestro_unified) multiplexes four logical
 * services: RAM registry, CPU compute (matmul/attention), GPU bridge
 * (via Python worker) and an out-of-band health/control service.
 *
 * Wire layout (little-endian, 1-byte packed, x86_64):
 *
 *   Request (32 bytes)
 *   +---------+----------+------------+----------+--------------+
 *   | magic   | version  | service_id | op_code  | payload_size |
 *   |  4 B    |   4 B    |    4 B     |   4 B    |    8 B       |
 *   +---------+----------+------------+----------+--------------+
 *   | request_id (8 B)                                          |
 *   +-----------------------------------------------------------+
 *
 *   Response header (40 bytes)
 *   +---------+----------+--------+--------+-------------+----------+
 *   | magic   | version  | status | flags  | result_size | handle   |
 *   |  4 B    |   4 B    |  4 B   |  4 B   |    8 B      |   8 B    |
 *   +---------+----------+--------+--------+-------------+----------+
 *   | request_id (8 B)                                              |
 *   +---------------------------------------------------------------+
 *
 * The 'flags' field replaces the v1 reserved word. Bit 0 set indicates a
 * streaming response: zero or more "chunk" frames precede the final
 * response. Each chunk has the same layout as a response, with status
 * set to UNI_STATUS_STREAM_CHUNK and flags carrying the chunk index in
 * the upper 24 bits. Streams always terminate with a non-chunk frame
 * (success or error).
 *
 * The "handle" field is service-specific:
 *   - RAM service: model id
 *   - GPU service: inference session id
 *   - CPU service: duplicated section handle for the result (zero-copy)
 *   - CTL service: agreed-upon scalar value (e.g. uptime in seconds)
 *
 * Backward compatibility: A v1 client (magic=UNIF, version=1) is detected
 * by the server and served with v1 semantics. New op codes return
 * UNI_STATUS_UNSUPPORTED to v1 clients.
 */
#ifndef MAESTRO_UNIFIED_PROTO_H
#define MAESTRO_UNIFIED_PROTO_H

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAESTRO_UNIFIED_MAGIC    0x554E4946u   /* "UNIF" little-endian   */
#define MAESTRO_UNIFIED_VERSION  2u            /* PRO release - v2       */
#define MAESTRO_UNIFIED_VERSION_LEGACY 1u      /* v1 clients still work  */

/* ---- Service IDs ------------------------------------------------------- */
#define MAESTRO_SERVICE_RAM   1u
#define MAESTRO_SERVICE_CPU   2u
#define MAESTRO_SERVICE_GPU   3u
#define MAESTRO_SERVICE_CTL   4u   /* control / introspection            */
#define MAESTRO_SERVICE_PING  255u /* legacy alias for CTL/PING          */

/* ---- RAM op codes ------------------------------------------------------ */
#define RAM_OP_LOAD_MODEL     1u   /* payload: utf-8 path; resp: handle = model_id */
#define RAM_OP_QUERY_MODEL    2u   /* payload: model_id (uint32);    resp: utf-8 info  */
#define RAM_OP_LIST_MODELS    3u   /* payload: empty;                resp: utf-8 list  */
#define RAM_OP_UNLOAD_MODEL   4u   /* payload: model_id (uint32);    resp: status only */
#define RAM_OP_TOUCH_MODEL    5u   /* payload: model_id; prefetches pages into RAM     */
/* Tensor cache - critical for training workloads.
   Lets the client upload weight tensors once and reference them by id in
   subsequent matmul/attention calls. Saves >90% of pipe bandwidth.
   STORE_TENSOR payload: 4B dtype, 4B ndim, 4B*ndim shape (uint32), data
                         resp: handle = tensor_id (uint64)
   GET_TENSOR_INFO payload: 8B tensor_id; resp: utf-8 info */
#define RAM_OP_STORE_TENSOR   6u
#define RAM_OP_GET_TENSOR_INFO 7u
#define RAM_OP_DROP_TENSOR    8u   /* payload: 8B tensor_id */
#define RAM_OP_LIST_TENSORS   9u   /* resp: utf-8 list of tensor_ids and shapes */

/* dtype constants for stored tensors */
#define MAESTRO_DTYPE_FP32    1u
#define MAESTRO_DTYPE_FP16    2u   /* reserved - not yet used by CPU kernels */
#define MAESTRO_DTYPE_BF16    3u   /* reserved */
#define MAESTRO_DTYPE_INT8    4u   /* reserved */

/* ---- CPU op codes ------------------------------------------------------ */
#define CPU_OP_MATMUL_FP32    1u
#define CPU_OP_ATTENTION_FWD  2u
#define CPU_OP_CACHE_STATS    3u   /* resp: utf-8 JSON with cache stats */
#define CPU_OP_CACHE_CLEAR    4u
/* Cache-aware MatMul: input is [M, N, K (3*4B)] + [A bytes (M*K*fp32)] +
   [B-mode (1B)] + [B-payload]. If B-mode == 0, B-payload is raw FP32 bytes
   (size K*N*4). If B-mode == 1, B-payload is a single uint64_t tensor_id
   referring to a previously stored tensor whose shape is [K, N].
   Mode 2 caches BOTH A and B by id. This is the hot path for training. */
#define CPU_OP_MATMUL_CACHED  5u
/* Same idea for attention: payload begins with [B,S,H,D,mode] where mode
   encodes for Q/K/V whether they are inline (0) or tensor_id (1). */
#define CPU_OP_ATTENTION_CACHED 6u

/* ---- GPU op codes ------------------------------------------------------ */
#define GPU_OP_OPEN_SESSION   1u   /* payload: utf-8 gguf path; resp: handle = session_id */
#define GPU_OP_GENERATE       2u   /* payload: session_id\tprompt\tn_tokens; resp: utf-8 json */
#define GPU_OP_CLOSE_SESSION  3u
#define GPU_OP_STATUS         4u
#define GPU_OP_GENERATE_STREAM 5u  /* same payload as GENERATE; streams chunks         */
#define GPU_OP_TOKENIZE       6u   /* payload: session_id\ttext; resp: comma-separated token ids */

/* ---- CTL (control / health) op codes ----------------------------------- */
#define CTL_OP_PING           1u   /* resp body "pong" + handle = uptime seconds       */
#define CTL_OP_VERSION        2u   /* resp body utf-8 version string                   */
#define CTL_OP_HEALTH         3u   /* resp body utf-8 JSON status per service          */
#define CTL_OP_SNAPSHOT       4u   /* resp body utf-8 JSON full runtime snapshot       */
#define CTL_OP_GPU_RESTART    5u   /* triggers controlled GPU worker restart           */
#define CTL_OP_SHUTDOWN       6u   /* graceful shutdown request (ACL: owner only)      */

/* ---- Status codes ------------------------------------------------------ */
#define UNI_STATUS_OK              0u
#define UNI_STATUS_BAD_REQUEST     1u
#define UNI_STATUS_INTERNAL        2u
#define UNI_STATUS_UNSUPPORTED     3u
#define UNI_STATUS_NOT_FOUND       4u
#define UNI_STATUS_NOT_AVAILABLE   5u  /* service tot / nicht initialisiert      */
#define UNI_STATUS_BUSY            6u
#define UNI_STATUS_TIMEOUT         7u
#define UNI_STATUS_PERMISSION_DENIED 8u
#define UNI_STATUS_STREAM_CHUNK    100u /* intermediate streaming frame           */
#define UNI_STATUS_STREAM_END      101u /* terminal streaming frame, status in body */

/* ---- Response flags (bit positions) ------------------------------------ */
#define UNI_FLAG_STREAMING        0x00000001u
#define UNI_FLAG_GZIPPED          0x00000002u   /* reserved for future use         */
#define UNI_FLAG_CHUNK_INDEX_SHIFT 8u            /* low 24 bits: chunk index        */

/* ---- Pipe and timeouts ------------------------------------------------- */
#define MAESTRO_UNIFIED_PIPE_NAME  L"\\\\.\\pipe\\maestro_unified"
#define MAESTRO_UNIFIED_CONNECT_TIMEOUT_MS  2000

/* ---- Wire structures --------------------------------------------------- */
#pragma pack(push, 1)
struct maestro_unified_request {
    uint32_t magic;          /* MAESTRO_UNIFIED_MAGIC          */
    uint32_t version;        /* MAESTRO_UNIFIED_VERSION        */
    uint32_t service_id;     /* MAESTRO_SERVICE_*              */
    uint32_t op_code;        /* op-code, service-specific      */
    uint64_t payload_size;   /* number of payload bytes that follow */
    uint64_t request_id;     /* opaque, echoed in response     */
};

struct maestro_unified_response {
    uint32_t magic;
    uint32_t version;
    uint32_t status;
    uint32_t flags;          /* was 'reserved' in v1           */
    uint64_t result_size;
    uint64_t handle;
    uint64_t request_id;
};
#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(struct maestro_unified_request)  == 32,
              "request must be 32 bytes on the wire");
static_assert(sizeof(struct maestro_unified_response) == 40,
              "response must be 40 bytes on the wire");
#endif

/* ---- I/O helpers (reused from v1) -------------------------------------- */

static __inline int unified_write_full(HANDLE h, const void* buf, size_t len) {
    const char* p = (const char*)buf;
    size_t off = 0;
    while (off < len) {
        DWORD w = 0;
        if (!WriteFile(h, p + off, (DWORD)(len - off), &w, NULL) || w == 0) {
            return 0;
        }
        off += w;
    }
    return 1;
}

static __inline int unified_read_full(HANDLE h, void* buf, size_t len) {
    char* p = (char*)buf;
    size_t off = 0;
    while (off < len) {
        DWORD r = 0;
        if (!ReadFile(h, p + off, (DWORD)(len - off), &r, NULL) || r == 0) {
            return 0;
        }
        off += r;
    }
    return 1;
}

static __inline void unified_perror(const char* what) {
    DWORD e = GetLastError();
    fprintf(stderr, "[maestro-unified] %s failed: GLE=%lu\n",
            what, (unsigned long)e);
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MAESTRO_UNIFIED_PROTO_H */
