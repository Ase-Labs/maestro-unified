/*
 * maestro_unified_daemon.cpp - Maestro Unified Daemon, PRO release (v2.0).
 * ========================================================================
 *
 * One process exposes four logical services over two transports:
 *   - Named pipe \\.\pipe\maestro_unified (always on, local zero-copy)
 *   - Optional TCP listener (--transport tcp), HMAC-SHA256 authenticated
 *
 * Services:
 *   RAM - mmapped model registry + tensor cache (xxHash64 fingerprints)
 *   CPU - LRU-cached matmul/attention; tiled MT kernel or BLAS dispatch
 *   GPU - bridge to a Python worker process with auto-restart watchdog
 *   CTL - health/snapshot/restart/shutdown
 *
 * Major changes vs. v1
 * --------------------
 *   - Real xxHash64 (interoperable with the upstream xxhash CLI)
 *   - Fixed thread pool for pipe accept (no more thread().detach())
 *   - Persistent connections: one pipe instance serves many requests
 *   - Connection abstraction over pipe AND tcp
 *   - HMAC-SHA256 challenge auth for TCP (Windows BCrypt, no OpenSSL)
 *   - Tensor cache: clients upload weights once, reuse them by id
 *   - Multi-threaded CPU kernels, optional OpenBLAS dispatch (HAS_CBLAS)
 *   - Watchdog auto-restarts the GPU worker on crash
 *   - Real JSON parser for config + worker responses (no string-search)
 *   - DACL on the named pipe (owner + SYSTEM, opt-in for Everyone)
 *   - Size-rotated log files
 *   - Streaming GPU generation (token-by-token chunks)
 *   - HTTP /metrics + /health endpoint (Prometheus compatible)
 *   - Auto-tuned thread pool / cache sizes based on detected hardware
 *
 * Build with CMake (recommended) or build.bat (MinGW-w64).
 */

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <memoryapi.h>
#include <accctrl.h>
#include <aclapi.h>
#include <sddl.h>

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <cstdarg>
#include <atomic>
#include <chrono>
#include <thread>
#include <mutex>
#include <shared_mutex>
#include <condition_variable>
#include <unordered_map>
#include <list>
#include <memory>
#include <vector>
#include <string>
#include <sstream>
#include <algorithm>

#include "xxhash.h"
#include "maestro_unified_proto.h"
#include "thread_pool.hpp"
#include "log_rotate.hpp"
#include "json_mini.hpp"
#include "cpu_kernels.hpp"
#include "connection.hpp"
#include "tcp_server.hpp"
#include "tensor_cache.hpp"
#include "autotune.hpp"
#include "http_metrics.hpp"
#include "numa.hpp"

// =============================================================================
// Version / build metadata
// =============================================================================
static const char* MAESTRO_VERSION_STRING = "maestro-unified 2.0.0 PRO";

static std::atomic<bool>                       g_shutdown{false};
static std::chrono::steady_clock::time_point   g_started_at;

// Shared pools and stores - declared up here so every handler can reach them.
static std::unique_ptr<maestro::ThreadPool> g_pool_pipe;
static std::unique_ptr<maestro::ThreadPool> g_pool_cpu;
static maestro::TensorCache                 g_tensor_cache;
static maestro::TcpListener                 g_tcp_listener;
static maestro::HttpMetricsServer           g_http_metrics;

// =============================================================================
// Console handler - clean shutdown on Ctrl+C / logoff / etc.
// =============================================================================
static BOOL WINAPI console_handler(DWORD ctrl) {
    if (ctrl == CTRL_C_EVENT || ctrl == CTRL_BREAK_EVENT ||
        ctrl == CTRL_CLOSE_EVENT || ctrl == CTRL_SHUTDOWN_EVENT ||
        ctrl == CTRL_LOGOFF_EVENT) {
        if (!g_shutdown.exchange(true)) {
            LOG_INFO("shutdown signal received (ctrl=%lu)", (unsigned long)ctrl);
            // unstick the accept loop
            HANDLE h = CreateFileW(MAESTRO_UNIFIED_PIPE_NAME,
                                   GENERIC_READ | GENERIC_WRITE,
                                   0, NULL, OPEN_EXISTING, 0, NULL);
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
        }
        return TRUE;
    }
    return FALSE;
}

// =============================================================================
// Response helpers (work over any Connection)
// =============================================================================
static void send_response(const maestro::Connection& conn, uint64_t request_id,
                          uint32_t status, uint32_t flags, uint64_t handle,
                          const void* body, size_t body_len) {
    maestro_unified_response resp;
    memset(&resp, 0, sizeof(resp));
    resp.magic       = MAESTRO_UNIFIED_MAGIC;
    resp.version     = MAESTRO_UNIFIED_VERSION;
    resp.status      = status;
    resp.flags       = flags;
    resp.result_size = (uint64_t)body_len;
    resp.handle      = handle;
    resp.request_id  = request_id;
    if (!conn.write_full(&resp, sizeof(resp))) return;
    if (body_len > 0 && body) conn.write_full(body, body_len);
}

static void send_status(const maestro::Connection& c, uint64_t rid, uint32_t s) {
    send_response(c, rid, s, 0, 0, nullptr, 0);
}

static void send_body(const maestro::Connection& c, uint64_t rid, uint32_t s,
                      uint64_t h, const std::string& body) {
    send_response(c, rid, s, 0, h, body.data(), body.size());
}

// =============================================================================
// Named pipe security: owner + SYSTEM, optionally Everyone.
// =============================================================================
struct PipeSecurity {
    PSECURITY_DESCRIPTOR psd  = nullptr;
    PACL                 dacl = nullptr;
    PSID                 user_sid   = nullptr;
    PSID                 system_sid = nullptr;
    PSID                 world_sid  = nullptr;
    SECURITY_ATTRIBUTES  sa{};
    bool                 valid = false;

    ~PipeSecurity() {
        if (psd)        LocalFree(psd);
        if (dacl)       LocalFree(dacl);
        if (user_sid)   LocalFree(user_sid);
        if (system_sid) FreeSid(system_sid);
        if (world_sid)  FreeSid(world_sid);
    }
};

static bool build_pipe_security(PipeSecurity& sec, bool allow_everyone) {
    SID_IDENTIFIER_AUTHORITY nt_auth    = SECURITY_NT_AUTHORITY;
    SID_IDENTIFIER_AUTHORITY world_auth = SECURITY_WORLD_SID_AUTHORITY;

    if (!AllocateAndInitializeSid(&nt_auth, 1, SECURITY_LOCAL_SYSTEM_RID,
                                  0,0,0,0,0,0,0, &sec.system_sid)) return false;

    HANDLE tok = NULL;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &tok)) return false;
    DWORD len = 0;
    GetTokenInformation(tok, TokenUser, NULL, 0, &len);
    if (!len) { CloseHandle(tok); return false; }
    std::vector<char> tbuf(len);
    if (!GetTokenInformation(tok, TokenUser, tbuf.data(), len, &len)) {
        CloseHandle(tok); return false;
    }
    CloseHandle(tok);
    PSID raw = ((PTOKEN_USER)tbuf.data())->User.Sid;
    DWORD slen = GetLengthSid(raw);
    sec.user_sid = (PSID)LocalAlloc(LPTR, slen);
    if (!sec.user_sid || !CopySid(slen, sec.user_sid, raw)) return false;

    int n_ea = allow_everyone ? 3 : 2;
    std::vector<EXPLICIT_ACCESSW> ea(n_ea);
    memset(ea.data(), 0, sizeof(EXPLICIT_ACCESSW) * n_ea);

    ea[0].grfAccessPermissions = GENERIC_READ | GENERIC_WRITE | SYNCHRONIZE;
    ea[0].grfAccessMode        = SET_ACCESS;
    ea[0].grfInheritance       = NO_INHERITANCE;
    ea[0].Trustee.TrusteeForm  = TRUSTEE_IS_SID;
    ea[0].Trustee.TrusteeType  = TRUSTEE_IS_USER;
    ea[0].Trustee.ptstrName    = (LPWSTR)sec.user_sid;

    ea[1].grfAccessPermissions = GENERIC_READ | GENERIC_WRITE | SYNCHRONIZE;
    ea[1].grfAccessMode        = SET_ACCESS;
    ea[1].grfInheritance       = NO_INHERITANCE;
    ea[1].Trustee.TrusteeForm  = TRUSTEE_IS_SID;
    ea[1].Trustee.TrusteeType  = TRUSTEE_IS_USER;
    ea[1].Trustee.ptstrName    = (LPWSTR)sec.system_sid;

    if (allow_everyone) {
        if (!AllocateAndInitializeSid(&world_auth, 1, SECURITY_WORLD_RID,
                                      0,0,0,0,0,0,0, &sec.world_sid)) return false;
        ea[2].grfAccessPermissions = GENERIC_READ | GENERIC_WRITE | SYNCHRONIZE;
        ea[2].grfAccessMode        = SET_ACCESS;
        ea[2].grfInheritance       = NO_INHERITANCE;
        ea[2].Trustee.TrusteeForm  = TRUSTEE_IS_SID;
        ea[2].Trustee.TrusteeType  = TRUSTEE_IS_WELL_KNOWN_GROUP;
        ea[2].Trustee.ptstrName    = (LPWSTR)sec.world_sid;
    }

    if (SetEntriesInAclW((ULONG)n_ea, ea.data(), NULL, &sec.dacl) != ERROR_SUCCESS)
        return false;
    sec.psd = (PSECURITY_DESCRIPTOR)LocalAlloc(LPTR, SECURITY_DESCRIPTOR_MIN_LENGTH);
    if (!sec.psd) return false;
    if (!InitializeSecurityDescriptor(sec.psd, SECURITY_DESCRIPTOR_REVISION)) return false;
    if (!SetSecurityDescriptorDacl(sec.psd, TRUE, sec.dacl, FALSE)) return false;

    sec.sa.nLength              = sizeof(sec.sa);
    sec.sa.bInheritHandle       = FALSE;
    sec.sa.lpSecurityDescriptor = sec.psd;
    sec.valid                   = true;
    return true;
}

// =============================================================================
// Configuration
// =============================================================================
struct Config {
    bool        ram_enabled         = true;
    bool        cpu_enabled         = true;
    bool        gpu_enabled         = true;

    size_t      cpu_cache_bytes_max = 0;
    size_t      cpu_pool_threads    = 0;          // 0 = autotune
    size_t      tensor_cache_max    = 0;          // 0 = no soft limit

    std::string gpu_python_exe;
    std::string gpu_worker_path;
    std::string gpu_default_gguf;
    bool        gpu_watchdog        = true;
    uint32_t    gpu_max_restarts    = 8;
    uint32_t    gpu_health_interval_s = 30;

    size_t      pipe_pool_threads   = 0;          // 0 = autotune
    bool        pipe_allow_everyone = false;

    // NUMA (opt-in; see numa.hpp). Generally OFF when using OpenBLAS.
    bool        numa_pinning        = false;

    // TCP
    bool        tcp_enabled         = false;
    std::string tcp_bind_addr       = "127.0.0.1";
    uint16_t    tcp_bind_port       = 9100;
    std::string tcp_auth_token;

    // HTTP metrics
    bool        http_enabled        = false;
    std::string http_bind_addr      = "127.0.0.1";
    uint16_t    http_bind_port      = 9101;

    // Logging
    std::string log_path;
    uint64_t    log_max_bytes       = 64ull * 1024 * 1024;
    int         log_backups         = 5;

    static std::string find_config_path(const std::string& cli) {
        if (!cli.empty()) return cli;
        if (const char* e = std::getenv("MAESTRO_CONFIG")) {
            if (*e) return e;
        }
        return "config.json";
    }

    static bool load_file(const std::string& path, maestro::Json& out) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        std::string buf; char tmp[4096]; size_t n;
        while ((n = fread(tmp, 1, sizeof(tmp), f)) > 0) buf.append(tmp, n);
        fclose(f);
        std::string err;
        if (!maestro::Json::parse(buf, out, &err)) {
            fprintf(stderr, "[config] parse failed: %s (%s)\n", path.c_str(), err.c_str());
            return false;
        }
        return true;
    }

    void apply_json(const maestro::Json& j) {
        if (!j.is_object()) return;
        ram_enabled          = j.get("ram_enabled").bool_or(ram_enabled);
        cpu_enabled          = j.get("cpu_enabled").bool_or(cpu_enabled);
        gpu_enabled          = j.get("gpu_enabled").bool_or(gpu_enabled);
        gpu_watchdog         = j.get("gpu_watchdog").bool_or(gpu_watchdog);
        pipe_allow_everyone  = j.get("pipe_allow_everyone").bool_or(pipe_allow_everyone);
        numa_pinning         = j.get("numa_pinning").bool_or(numa_pinning);

        double cache_gb      = j.get("cpu_cache_gb").number_or(-1.0);
        if (cache_gb >= 0)   cpu_cache_bytes_max = (size_t)(cache_gb * 1024.0 * 1024.0 * 1024.0);
        double tens_gb       = j.get("tensor_cache_gb").number_or(-1.0);
        if (tens_gb >= 0)    tensor_cache_max    = (size_t)(tens_gb * 1024.0 * 1024.0 * 1024.0);

        double cpu_thr = j.get("cpu_pool_threads").number_or(-1);
        if (cpu_thr >= 0)    cpu_pool_threads = (size_t)cpu_thr;
        double pipe_thr = j.get("pipe_pool_threads").number_or(-1);
        if (pipe_thr >= 0)   pipe_pool_threads = (size_t)pipe_thr;

        gpu_max_restarts      = (uint32_t)j.get("gpu_max_restarts").number_or((double)gpu_max_restarts);
        gpu_health_interval_s = (uint32_t)j.get("gpu_health_interval_s").number_or((double)gpu_health_interval_s);

        gpu_python_exe    = j.get("gpu_python_exe").string_or(gpu_python_exe);
        gpu_worker_path   = j.get("gpu_worker_path").string_or(gpu_worker_path);
        gpu_default_gguf  = j.get("gpu_default_gguf").string_or(gpu_default_gguf);
        log_path          = j.get("log_file").string_or(log_path);

        double mb = j.get("log_max_mb").number_or(-1.0);
        if (mb > 0) log_max_bytes = (uint64_t)(mb * 1024.0 * 1024.0);
        double bk = j.get("log_backups").number_or(-1);
        if (bk >= 0) log_backups = (int)bk;

        // TCP
        auto tj = j.get("tcp");
        if (tj.is_object()) {
            tcp_enabled    = tj.get("enabled").bool_or(tcp_enabled);
            tcp_bind_addr  = tj.get("bind_addr").string_or(tcp_bind_addr);
            tcp_bind_port  = (uint16_t)tj.get("bind_port").number_or((double)tcp_bind_port);
            tcp_auth_token = tj.get("auth_token").string_or(tcp_auth_token);
        }
        // HTTP
        auto hj = j.get("http");
        if (hj.is_object()) {
            http_enabled   = hj.get("enabled").bool_or(http_enabled);
            http_bind_addr = hj.get("bind_addr").string_or(http_bind_addr);
            http_bind_port = (uint16_t)hj.get("bind_port").number_or((double)http_bind_port);
        }
    }

    void apply_env() {
        auto get = [](const char* k) -> std::string {
            const char* v = std::getenv(k); return v ? v : "";
        };
        std::string s;
        if (!(s = get("MAESTRO_GPU_PYTHON_EXE")).empty())  gpu_python_exe   = s;
        if (!(s = get("MAESTRO_GPU_WORKER_PATH")).empty()) gpu_worker_path  = s;
        if (!(s = get("MAESTRO_GPU_DEFAULT_GGUF")).empty()) gpu_default_gguf = s;
        if (!(s = get("MAESTRO_LOG_FILE")).empty())        log_path         = s;
        if (!(s = get("MAESTRO_TCP_AUTH_TOKEN")).empty())  tcp_auth_token   = s;
    }
};

static Config g_cfg;

// =============================================================================
// RAM service - mmapped model registry + tensor cache
// =============================================================================
struct RamModelEntry {
    uint32_t    model_id    = 0;
    std::string path;
    HANDLE      hFile       = INVALID_HANDLE_VALUE;
    HANDLE      hMapping    = NULL;
    void*       view        = nullptr;
    uint64_t    size_bytes  = 0;
    uint64_t    xxhash      = 0;
};

static std::shared_mutex                                       g_ram_mtx;
static std::unordered_map<uint32_t, std::shared_ptr<RamModelEntry>> g_ram_by_id;
static std::unordered_map<std::string, uint32_t>               g_ram_by_path;
static std::atomic<uint32_t>                                   g_next_model_id{1};

static uint64_t xxhash_buffer(const void* data, size_t len) {
    return XXH64(data, len, /*seed=*/0);
}

static void handle_ram(const maestro::Connection& conn, const maestro_unified_request& req,
                       const std::vector<uint8_t>& payload) {
    switch (req.op_code) {
    case RAM_OP_LOAD_MODEL: {
        std::string path((const char*)payload.data(), payload.size());
        if (path.empty()) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        {
            std::shared_lock<std::shared_mutex> rl(g_ram_mtx);
            auto it = g_ram_by_path.find(path);
            if (it != g_ram_by_path.end()) {
                send_response(conn, req.request_id, UNI_STATUS_OK, 0,
                              (uint64_t)it->second, nullptr, 0);
                return;
            }
        }
        HANDLE hFile = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                   NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hFile == INVALID_HANDLE_VALUE) {
            LOG_WARN("RAM LOAD not found: %s (GLE=%lu)", path.c_str(), GetLastError());
            send_status(conn, req.request_id, UNI_STATUS_NOT_FOUND); return;
        }
        LARGE_INTEGER sz; sz.QuadPart = 0;
        if (!GetFileSizeEx(hFile, &sz) || sz.QuadPart <= 0) {
            CloseHandle(hFile); send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return;
        }
        HANDLE hMap = CreateFileMappingA(hFile, NULL, PAGE_READONLY,
                                         (DWORD)(sz.QuadPart >> 32),
                                         (DWORD)(sz.QuadPart & 0xffffffff), NULL);
        if (!hMap) {
            CloseHandle(hFile); send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return;
        }
        void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, (SIZE_T)sz.QuadPart);
        if (!view) {
            CloseHandle(hMap); CloseHandle(hFile);
            send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return;
        }
        auto e = std::make_shared<RamModelEntry>();
        e->path = path; e->hFile = hFile; e->hMapping = hMap; e->view = view;
        e->size_bytes = (uint64_t)sz.QuadPart;
        size_t hlen = (size_t)std::min<int64_t>(sz.QuadPart, 64ll * 1024 * 1024);
        e->xxhash   = xxhash_buffer(view, hlen);
        e->model_id = g_next_model_id.fetch_add(1);
        {
            std::unique_lock<std::shared_mutex> wl(g_ram_mtx);
            g_ram_by_id[e->model_id] = e;
            g_ram_by_path[path]      = e->model_id;
        }
        LOG_INFO("RAM LOAD id=%u size=%llu xxh=%016llx path=%s",
                 e->model_id, (unsigned long long)e->size_bytes,
                 (unsigned long long)e->xxhash, path.c_str());
        send_response(conn, req.request_id, UNI_STATUS_OK, 0,
                      (uint64_t)e->model_id, nullptr, 0);
        return;
    }
    case RAM_OP_QUERY_MODEL: {
        if (payload.size() < 4) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        uint32_t id = 0; memcpy(&id, payload.data(), 4);
        std::shared_lock<std::shared_mutex> rl(g_ram_mtx);
        auto it = g_ram_by_id.find(id);
        if (it == g_ram_by_id.end()) { send_status(conn, req.request_id, UNI_STATUS_NOT_FOUND); return; }
        char buf[2048];
        int n = snprintf(buf, sizeof(buf), "%llu\t%016llx\t%s",
                         (unsigned long long)it->second->size_bytes,
                         (unsigned long long)it->second->xxhash,
                         it->second->path.c_str());
        send_response(conn, req.request_id, UNI_STATUS_OK, 0,
                      (uint64_t)id, buf, (size_t)n);
        return;
    }
    case RAM_OP_LIST_MODELS: {
        std::string out;
        std::shared_lock<std::shared_mutex> rl(g_ram_mtx);
        char line[2048];
        for (auto& kv : g_ram_by_id) {
            int n = snprintf(line, sizeof(line), "%u\t%llu\t%016llx\t%s\n",
                             kv.first,
                             (unsigned long long)kv.second->size_bytes,
                             (unsigned long long)kv.second->xxhash,
                             kv.second->path.c_str());
            out.append(line, (size_t)n);
        }
        send_body(conn, req.request_id, UNI_STATUS_OK, 0, out);
        return;
    }
    case RAM_OP_UNLOAD_MODEL: {
        if (payload.size() < 4) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        uint32_t id = 0; memcpy(&id, payload.data(), 4);
        std::shared_ptr<RamModelEntry> e;
        {
            std::unique_lock<std::shared_mutex> wl(g_ram_mtx);
            auto it = g_ram_by_id.find(id);
            if (it == g_ram_by_id.end()) { send_status(conn, req.request_id, UNI_STATUS_NOT_FOUND); return; }
            e = it->second;
            g_ram_by_path.erase(e->path);
            g_ram_by_id.erase(it);
        }
        if (e->view)     UnmapViewOfFile(e->view);
        if (e->hMapping) CloseHandle(e->hMapping);
        if (e->hFile != INVALID_HANDLE_VALUE) CloseHandle(e->hFile);
        LOG_INFO("RAM UNLOAD id=%u", id);
        send_status(conn, req.request_id, UNI_STATUS_OK);
        return;
    }
    case RAM_OP_TOUCH_MODEL: {
        if (payload.size() < 4) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        uint32_t id = 0; memcpy(&id, payload.data(), 4);
        std::shared_lock<std::shared_mutex> rl(g_ram_mtx);
        auto it = g_ram_by_id.find(id);
        if (it == g_ram_by_id.end()) { send_status(conn, req.request_id, UNI_STATUS_NOT_FOUND); return; }
        volatile uint8_t sink = 0;
        const uint8_t* p = (const uint8_t*)it->second->view;
        const uint64_t  n = it->second->size_bytes;
        for (uint64_t i = 0; i < n; i += 4096) sink ^= p[i];
        (void)sink;
        send_status(conn, req.request_id, UNI_STATUS_OK);
        return;
    }
    case RAM_OP_STORE_TENSOR: {
        // Layout: 4B dtype | 4B ndim | 4B*ndim shape | data bytes
        if (payload.size() < 8) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        uint32_t dtype = 0, ndim = 0;
        memcpy(&dtype, payload.data() + 0, 4);
        memcpy(&ndim,  payload.data() + 4, 4);
        if (ndim == 0 || ndim > 8) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        size_t hdr = 8 + (size_t)ndim * 4;
        if (payload.size() < hdr) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        std::vector<uint32_t> shape(ndim);
        size_t expect_elems = 1;
        for (uint32_t i = 0; i < ndim; ++i) {
            memcpy(&shape[i], payload.data() + 8 + 4 * i, 4);
            expect_elems *= shape[i];
        }
        size_t elem_bytes = (dtype == MAESTRO_DTYPE_FP32) ? 4
                          : (dtype == MAESTRO_DTYPE_FP16 || dtype == MAESTRO_DTYPE_BF16) ? 2
                          : (dtype == MAESTRO_DTYPE_INT8) ? 1
                          : 0;
        if (elem_bytes == 0) { send_status(conn, req.request_id, UNI_STATUS_UNSUPPORTED); return; }
        size_t need = hdr + expect_elems * elem_bytes;
        if (payload.size() != need) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        std::vector<uint8_t> data(payload.begin() + hdr, payload.end());
        uint64_t tid = g_tensor_cache.store(dtype, std::move(shape), std::move(data));
        send_response(conn, req.request_id, UNI_STATUS_OK, 0, tid, nullptr, 0);
        if (g_cfg.tensor_cache_max > 0 && g_tensor_cache.bytes() > g_cfg.tensor_cache_max) {
            size_t ev = g_tensor_cache.evict_unused(g_cfg.tensor_cache_max);
            if (ev) LOG_INFO("tensor cache evicted %zu entries", ev);
        }
        return;
    }
    case RAM_OP_GET_TENSOR_INFO: {
        if (payload.size() < 8) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        uint64_t tid = 0; memcpy(&tid, payload.data(), 8);
        auto t = g_tensor_cache.get(tid);
        if (!t) { send_status(conn, req.request_id, UNI_STATUS_NOT_FOUND); return; }
        char buf[256];
        int n = snprintf(buf, sizeof(buf), "%u\t%zu\t%016llx",
                         t->dtype, t->bytes(),
                         (unsigned long long)t->content_hash);
        send_response(conn, req.request_id, UNI_STATUS_OK, 0, tid, buf, (size_t)n);
        return;
    }
    case RAM_OP_DROP_TENSOR: {
        if (payload.size() < 8) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
        uint64_t tid = 0; memcpy(&tid, payload.data(), 8);
        bool dropped = g_tensor_cache.drop(tid);
        send_status(conn, req.request_id, dropped ? UNI_STATUS_OK : UNI_STATUS_NOT_FOUND);
        return;
    }
    case RAM_OP_LIST_TENSORS: {
        std::string out = g_tensor_cache.list_text();
        send_body(conn, req.request_id, UNI_STATUS_OK, 0, out);
        return;
    }
    default:
        send_status(conn, req.request_id, UNI_STATUS_UNSUPPORTED); return;
    }
}

// =============================================================================
// CPU service - cached matmul / attention with multi-threaded kernels
// =============================================================================
struct CpuCacheEntry {
    std::string                       key;
    std::vector<float>                data;
    std::list<std::string>::iterator  lru_it;
};

static std::mutex                                     g_cpu_mtx;
static std::unordered_map<std::string, CpuCacheEntry> g_cpu_cache;
static std::list<std::string>                         g_cpu_lru;
static size_t                                         g_cpu_cache_bytes = 0;
static std::atomic<uint64_t>                          g_cpu_hits{0}, g_cpu_misses{0}, g_cpu_evicts{0};

static std::string hash_payload(uint32_t op, const uint8_t* data, size_t len) {
    uint64_t h = xxhash_buffer(data, len);
    char buf[64];
    snprintf(buf, sizeof(buf), "%u:%016llx:%llu",
             op, (unsigned long long)h, (unsigned long long)len);
    return buf;
}

static void cpu_cache_put(const std::string& key, std::vector<float>&& data) {
    size_t bytes = data.size() * sizeof(float);
    if (g_cfg.cpu_cache_bytes_max > 0 && bytes > g_cfg.cpu_cache_bytes_max) return;
    std::lock_guard<std::mutex> lk(g_cpu_mtx);
    auto old = g_cpu_cache.find(key);
    if (old != g_cpu_cache.end()) {
        g_cpu_cache_bytes -= old->second.data.size() * sizeof(float);
        g_cpu_lru.erase(old->second.lru_it);
        g_cpu_cache.erase(old);
    }
    g_cpu_lru.push_front(key);
    CpuCacheEntry e;
    e.key = key; e.data = std::move(data); e.lru_it = g_cpu_lru.begin();
    g_cpu_cache_bytes += e.data.size() * sizeof(float);
    g_cpu_cache.emplace(key, std::move(e));
    while (g_cfg.cpu_cache_bytes_max > 0 &&
           g_cpu_cache_bytes > g_cfg.cpu_cache_bytes_max &&
           !g_cpu_lru.empty()) {
        std::string victim = g_cpu_lru.back(); g_cpu_lru.pop_back();
        auto it = g_cpu_cache.find(victim);
        if (it != g_cpu_cache.end()) {
            g_cpu_cache_bytes -= it->second.data.size() * sizeof(float);
            g_cpu_cache.erase(it); g_cpu_evicts++;
        }
    }
}

static bool cpu_cache_get(const std::string& key, std::vector<float>& out) {
    std::lock_guard<std::mutex> lk(g_cpu_mtx);
    auto it = g_cpu_cache.find(key);
    if (it == g_cpu_cache.end()) return false;
    g_cpu_lru.erase(it->second.lru_it);
    g_cpu_lru.push_front(key);
    it->second.lru_it = g_cpu_lru.begin();
    out = it->second.data;
    return true;
}

/* Zero-copy result delivery via DuplicateHandle (pipes only).
   For TCP connections, fall back to inline body. */
static bool duplicate_section_to_client(HANDLE pipe, HANDLE hMap, HANDLE* out) {
    *out = NULL;
    ULONG clientPid = 0;
    typedef BOOL (WINAPI *GetNamedPipeClientProcessIdFn)(HANDLE, PULONG);
    static GetNamedPipeClientProcessIdFn fn = (GetNamedPipeClientProcessIdFn)
        GetProcAddress(GetModuleHandleA("kernel32.dll"), "GetNamedPipeClientProcessId");
    if (!fn || !fn(pipe, &clientPid)) return false;
    HANDLE hCli = OpenProcess(PROCESS_DUP_HANDLE, FALSE, clientPid);
    if (!hCli) return false;
    BOOL ok = DuplicateHandle(GetCurrentProcess(), hMap, hCli, out,
                              FILE_MAP_READ, FALSE, 0);
    CloseHandle(hCli);
    return ok && *out != NULL;
}

static void send_float_result(const maestro::Connection& conn,
                              const maestro_unified_request& req,
                              const std::vector<float>& data) {
    if (conn.is_tcp()) {
        // No shared memory possible across the network: send inline.
        send_response(conn, req.request_id, UNI_STATUS_OK, 0, 0,
                      data.data(), data.size() * sizeof(float));
        return;
    }
    // Pipe: zero-copy via duplicated section handle.
    size_t bytes = data.size() * sizeof(float);
    HANDLE hMap = CreateFileMappingA(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
                                     (DWORD)(((uint64_t)bytes) >> 32),
                                     (DWORD)(((uint64_t)bytes) & 0xffffffff), NULL);
    if (!hMap) { send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return; }
    void* view = MapViewOfFile(hMap, FILE_MAP_WRITE, 0, 0, bytes);
    if (!view) { CloseHandle(hMap); send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return; }
    memcpy(view, data.data(), bytes);
    UnmapViewOfFile(view);
    HANDLE hDup = NULL;
    if (!duplicate_section_to_client(conn.pipe(), hMap, &hDup)) {
        LOG_ERROR("DuplicateHandle to client failed GLE=%lu", GetLastError());
        CloseHandle(hMap); send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return;
    }
    CloseHandle(hMap);
    send_response(conn, req.request_id, UNI_STATUS_OK, 0,
                  (uint64_t)(uintptr_t)hDup, nullptr, 0);
}

static void handle_cpu(const maestro::Connection& conn,
                       const maestro_unified_request& req,
                       const std::vector<uint8_t>& payload) {
    if (req.op_code == CPU_OP_CACHE_STATS) {
        char buf[384];
        std::lock_guard<std::mutex> lk(g_cpu_mtx);
        int n = snprintf(buf, sizeof(buf),
            "{\"entries\":%zu,\"bytes\":%zu,\"max_bytes\":%zu,"
            "\"hits\":%llu,\"misses\":%llu,\"evicts\":%llu,"
            "\"tensor_entries\":%zu,\"tensor_bytes\":%zu}",
            g_cpu_cache.size(), g_cpu_cache_bytes, g_cfg.cpu_cache_bytes_max,
            (unsigned long long)g_cpu_hits.load(),
            (unsigned long long)g_cpu_misses.load(),
            (unsigned long long)g_cpu_evicts.load(),
            g_tensor_cache.count(), g_tensor_cache.bytes());
        send_response(conn, req.request_id, UNI_STATUS_OK, 0, 0, buf, (size_t)n);
        return;
    }
    if (req.op_code == CPU_OP_CACHE_CLEAR) {
        std::lock_guard<std::mutex> lk(g_cpu_mtx);
        g_cpu_cache.clear(); g_cpu_lru.clear(); g_cpu_cache_bytes = 0;
        LOG_INFO("CPU cache cleared");
        send_status(conn, req.request_id, UNI_STATUS_OK);
        return;
    }

    // Inputs may include large weight tensors directly, or references to
    // them through tensor ids. Result cache keys are hashed over the
    // *effective* inputs so both paths share the same cache.
    std::vector<float> out;
    std::string cache_key;

    try {
        if (req.op_code == CPU_OP_MATMUL_FP32) {
            if (payload.size() < 12) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
            uint32_t M, N, K;
            memcpy(&M, payload.data() + 0, 4);
            memcpy(&N, payload.data() + 4, 4);
            memcpy(&K, payload.data() + 8, 4);
            size_t need = 12ull + ((size_t)M*K + (size_t)K*N) * sizeof(float);
            if (payload.size() != need || M == 0 || N == 0 || K == 0) {
                send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return;
            }
            cache_key = hash_payload(req.op_code, payload.data(), payload.size());
            if (cpu_cache_get(cache_key, out)) {
                g_cpu_hits++; send_float_result(conn, req, out); return;
            }
            g_cpu_misses++;
            const float* A  = (const float*)(payload.data() + 12);
            const float* Bp = A + (size_t)M * K;
            out = maestro::matmul_fp32(A, Bp, M, N, K, g_pool_cpu.get());
        }
        else if (req.op_code == CPU_OP_MATMUL_CACHED) {
            // Header: M, N, K, mode_A, mode_B (each 4B uint32, 20 B total).
            // mode == 0 => inline FP32 data; mode == 1 => 8B tensor_id.
            if (payload.size() < 20) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
            uint32_t M, N, K, mode_A, mode_B;
            memcpy(&M,      payload.data() + 0,  4);
            memcpy(&N,      payload.data() + 4,  4);
            memcpy(&K,      payload.data() + 8,  4);
            memcpy(&mode_A, payload.data() + 12, 4);
            memcpy(&mode_B, payload.data() + 16, 4);
            size_t off = 20;
            const float* A = nullptr;
            std::shared_ptr<maestro::StoredTensor> tA, tB;
            if (mode_A == 0) {
                size_t need_A = (size_t)M * K * sizeof(float);
                if (payload.size() < off + need_A) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
                A = (const float*)(payload.data() + off);
                off += need_A;
            } else if (mode_A == 1) {
                if (payload.size() < off + 8) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
                uint64_t tid = 0; memcpy(&tid, payload.data() + off, 8); off += 8;
                tA = g_tensor_cache.get(tid);
                if (!tA || tA->bytes() != (size_t)M * K * sizeof(float)) {
                    send_status(conn, req.request_id, UNI_STATUS_NOT_FOUND); return;
                }
                A = (const float*)tA->data.data();
            } else {
                send_status(conn, req.request_id, UNI_STATUS_UNSUPPORTED); return;
            }
            const float* Bp = nullptr;
            if (mode_B == 0) {
                size_t need_B = (size_t)K * N * sizeof(float);
                if (payload.size() < off + need_B) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
                Bp = (const float*)(payload.data() + off);
                off += need_B;
            } else if (mode_B == 1) {
                if (payload.size() < off + 8) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
                uint64_t tid = 0; memcpy(&tid, payload.data() + off, 8); off += 8;
                tB = g_tensor_cache.get(tid);
                if (!tB || tB->bytes() != (size_t)K * N * sizeof(float)) {
                    send_status(conn, req.request_id, UNI_STATUS_NOT_FOUND); return;
                }
                Bp = (const float*)tB->data.data();
            } else {
                send_status(conn, req.request_id, UNI_STATUS_UNSUPPORTED); return;
            }
            if (payload.size() != off) {
                send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return;
            }
            cache_key = hash_payload(req.op_code, payload.data(), payload.size());
            if (cpu_cache_get(cache_key, out)) {
                g_cpu_hits++; send_float_result(conn, req, out); return;
            }
            g_cpu_misses++;
            out = maestro::matmul_fp32(A, Bp, M, N, K, g_pool_cpu.get());
        }
        else if (req.op_code == CPU_OP_ATTENTION_FWD) {
            if (payload.size() < 16) { send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return; }
            uint32_t B, S, H, D;
            memcpy(&B, payload.data() + 0,  4);
            memcpy(&S, payload.data() + 4,  4);
            memcpy(&H, payload.data() + 8,  4);
            memcpy(&D, payload.data() + 12, 4);
            size_t elems = (size_t)B * S * H * D;
            size_t need  = 16ull + 3ull * elems * sizeof(float);
            if (payload.size() != need || B == 0 || S == 0 || H == 0 || D == 0) {
                send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST); return;
            }
            cache_key = hash_payload(req.op_code, payload.data(), payload.size());
            if (cpu_cache_get(cache_key, out)) {
                g_cpu_hits++; send_float_result(conn, req, out); return;
            }
            g_cpu_misses++;
            const float* Q  = (const float*)(payload.data() + 16);
            const float* Kp = Q  + elems;
            const float* V  = Kp + elems;
            out = maestro::attention_fp32(Q, Kp, V, B, S, H, D, g_pool_cpu.get());
        }
        else {
            send_status(conn, req.request_id, UNI_STATUS_UNSUPPORTED); return;
        }
    } catch (const std::exception& ex) {
        LOG_ERROR("CPU op %u failed: %s", req.op_code, ex.what());
        send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return;
    } catch (...) {
        send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return;
    }

    if (!cache_key.empty()) {
        std::vector<float> cache_copy = out;
        cpu_cache_put(cache_key, std::move(cache_copy));
    }
    send_float_result(conn, req, out);
}

// =============================================================================
// GPU bridge with watchdog
// =============================================================================
static HANDLE                g_gpu_in_w     = NULL;
static HANDLE                g_gpu_out_r    = NULL;
static HANDLE                g_gpu_proc     = NULL;
static std::mutex            g_gpu_mtx;
static std::atomic<bool>     g_gpu_alive{false};
static std::atomic<uint64_t> g_gpu_restarts{0};

static std::string json_escape(const std::string& s) {
    std::string out; out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char b[8]; snprintf(b, sizeof(b), "\\u%04x", c);
                    out += b;
                } else out.push_back((char)c);
        }
    }
    return out;
}

static bool gpu_read_line_locked(std::string& out, DWORD timeout_ms) {
    out.clear();
    DWORD start = GetTickCount();
    while (true) {
        if (GetTickCount() - start > timeout_ms) return false;
        DWORD avail = 0;
        if (!PeekNamedPipe(g_gpu_out_r, NULL, 0, NULL, &avail, NULL)) return false;
        if (avail == 0) { Sleep(2); continue; }
        char ch; DWORD r = 0;
        if (!ReadFile(g_gpu_out_r, &ch, 1, &r, NULL) || r == 0) return false;
        if (ch == '\n') return true;
        if (ch != '\r') out.push_back(ch);
        if (out.size() > (8u << 20)) return false;
    }
}

static bool gpu_call(const std::string& req, std::string& resp,
                     DWORD timeout_ms = 1200000) {
    if (!g_gpu_alive.load()) return false;
    std::lock_guard<std::mutex> lk(g_gpu_mtx);
    std::string msg = req;
    if (msg.empty() || msg.back() != '\n') msg += '\n';
    DWORD w = 0;
    if (!WriteFile(g_gpu_in_w, msg.data(), (DWORD)msg.size(), &w, NULL)) return false;
    return gpu_read_line_locked(resp, timeout_ms);
}

static bool gpu_call_streaming(const std::string& req,
                               std::function<void(const std::string&)> on_chunk,
                               std::string& final_line,
                               DWORD timeout_ms = 3600000) {
    if (!g_gpu_alive.load()) return false;
    std::lock_guard<std::mutex> lk(g_gpu_mtx);
    std::string msg = req;
    if (msg.empty() || msg.back() != '\n') msg += '\n';
    DWORD w = 0;
    if (!WriteFile(g_gpu_in_w, msg.data(), (DWORD)msg.size(), &w, NULL)) return false;
    while (true) {
        std::string line;
        if (!gpu_read_line_locked(line, timeout_ms)) return false;
        // Heuristic: streaming chunks contain "chunk" key without "status"
        if (line.find("\"chunk\"") != std::string::npos &&
            line.find("\"status\"") == std::string::npos) {
            on_chunk(line);
            continue;
        }
        final_line = std::move(line);
        return true;
    }
}

static bool gpu_start_worker() {
    if (!g_cfg.gpu_enabled) {
        LOG_INFO("GPU disabled in config"); return false;
    }
    if (g_cfg.gpu_python_exe.empty() || g_cfg.gpu_worker_path.empty()) {
        LOG_INFO("GPU worker paths not configured -> service off"); return false;
    }
    SECURITY_ATTRIBUTES sa{}; sa.nLength = sizeof(sa); sa.bInheritHandle = TRUE;
    HANDLE in_r=NULL, in_w=NULL, out_r=NULL, out_w=NULL;
    if (!CreatePipe(&in_r,  &in_w,  &sa, 1 << 20)) return false;
    if (!CreatePipe(&out_r, &out_w, &sa, 1 << 20)) {
        CloseHandle(in_r); CloseHandle(in_w); return false;
    }
    SetHandleInformation(in_w,  HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out_r, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOA si{}; si.cb = sizeof(si); si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput  = in_r;
    si.hStdOutput = out_w;
    si.hStdError  = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION pi{};
    std::string cmd = "\"" + g_cfg.gpu_python_exe + "\" -u \"" +
                      g_cfg.gpu_worker_path + "\" --single-session";
    if (!g_cfg.gpu_default_gguf.empty())
        cmd += " --default-gguf \"" + g_cfg.gpu_default_gguf + "\"";
    char* cmdline = _strdup(cmd.c_str());
    BOOL ok = CreateProcessA(NULL, cmdline, NULL, NULL, TRUE,
                             CREATE_NO_WINDOW, NULL, NULL, &si, &pi);
    free(cmdline);
    CloseHandle(in_r); CloseHandle(out_w);
    if (!ok) {
        LOG_ERROR("GPU worker spawn failed GLE=%lu cmd=%s",
                  GetLastError(), cmd.c_str());
        CloseHandle(in_w); CloseHandle(out_r); return false;
    }
    CloseHandle(pi.hThread);
    g_gpu_proc  = pi.hProcess;
    g_gpu_in_w  = in_w;
    g_gpu_out_r = out_r;
    g_gpu_alive.store(true);
    LOG_INFO("GPU worker started PID=%lu", pi.dwProcessId);
    return true;
}

static void gpu_stop_worker() {
    if (!g_gpu_alive.exchange(false)) return;
    if (g_gpu_in_w) {
        const char* bye = "{\"op\":\"shutdown\"}\n";
        DWORD w = 0; WriteFile(g_gpu_in_w, bye, (DWORD)strlen(bye), &w, NULL);
        CloseHandle(g_gpu_in_w); g_gpu_in_w = NULL;
    }
    if (g_gpu_out_r) { CloseHandle(g_gpu_out_r); g_gpu_out_r = NULL; }
    if (g_gpu_proc)  {
        WaitForSingleObject(g_gpu_proc, 5000);
        TerminateProcess(g_gpu_proc, 0);
        CloseHandle(g_gpu_proc); g_gpu_proc = NULL;
    }
}

static bool gpu_restart_worker() {
    LOG_WARN("GPU worker restart requested");
    gpu_stop_worker();
    Sleep(500);
    bool ok = gpu_start_worker();
    if (ok) g_gpu_restarts.fetch_add(1);
    return ok;
}

static void gpu_watchdog_loop() {
    while (!g_shutdown.load()) {
        std::this_thread::sleep_for(std::chrono::seconds(g_cfg.gpu_health_interval_s));
        if (g_shutdown.load()) break;
        if (!g_cfg.gpu_enabled) continue;
        if (!g_gpu_alive.load()) {
            if (g_gpu_restarts.load() >= g_cfg.gpu_max_restarts) {
                LOG_ERROR("GPU watchdog: max restarts (%u) reached", g_cfg.gpu_max_restarts);
                continue;
            }
            LOG_WARN("GPU watchdog: not alive, restarting");
            gpu_start_worker();
            continue;
        }
        DWORD code = 0;
        if (g_gpu_proc && GetExitCodeProcess(g_gpu_proc, &code) && code != STILL_ACTIVE) {
            LOG_ERROR("GPU watchdog: worker exited (code=%lu), restarting", (unsigned long)code);
            g_gpu_alive.store(false);
            if (g_gpu_restarts.load() < g_cfg.gpu_max_restarts) gpu_restart_worker();
        }
    }
}

static void handle_gpu(const maestro::Connection& conn,
                       const maestro_unified_request& req,
                       const std::vector<uint8_t>& payload) {
    if (!g_gpu_alive.load()) { send_status(conn, req.request_id, UNI_STATUS_NOT_AVAILABLE); return; }
    std::string body((const char*)payload.data(), payload.size());
    char header[128];
    snprintf(header, sizeof(header), "{\"op_code\":%u,\"request_id\":%llu,",
             req.op_code, (unsigned long long)req.request_id);
    std::string j = header;
    j += "\"payload\":\"" + json_escape(body) + "\"}";

    if (req.op_code == GPU_OP_GENERATE_STREAM) {
        std::atomic<uint32_t> idx{0};
        std::string final_line;
        auto on_chunk = [&](const std::string& line) {
            uint32_t i = idx.fetch_add(1);
            uint32_t flags = UNI_FLAG_STREAMING |
                             ((i & 0x00FFFFFFu) << UNI_FLAG_CHUNK_INDEX_SHIFT);
            send_response(conn, req.request_id, UNI_STATUS_STREAM_CHUNK,
                          flags, 0, line.data(), line.size());
        };
        if (!gpu_call_streaming(j, on_chunk, final_line)) {
            send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return;
        }
        maestro::Json fj;
        bool parsed = maestro::Json::parse(final_line, fj);
        uint32_t status = (parsed && fj.get("status").string_or("") == "ok")
                         ? UNI_STATUS_OK : UNI_STATUS_INTERNAL;
        send_response(conn, req.request_id, status, UNI_FLAG_STREAMING, 0,
                      final_line.data(), final_line.size());
        return;
    }

    std::string raw;
    if (!gpu_call(j, raw)) { send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return; }
    maestro::Json rj;
    bool parsed = maestro::Json::parse(raw, rj);
    uint32_t status = (parsed && rj.get("status").string_or("") == "ok")
                     ? UNI_STATUS_OK : UNI_STATUS_INTERNAL;
    uint64_t handle_out = 0;
    if (parsed && rj.get("session_id").is_number()) {
        handle_out = (uint64_t)rj.get("session_id").as_number();
    }
    send_response(conn, req.request_id, status, 0, handle_out,
                  raw.data(), raw.size());
}

// =============================================================================
// CTL service
// =============================================================================
static std::string build_health_json() {
    auto uptime_s = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - g_started_at).count();
    char buf[2048];
    snprintf(buf, sizeof(buf),
        "{"
            "\"version\":\"%s\","
            "\"uptime_seconds\":%lld,"
            "\"services\":{\"ram\":\"%s\",\"cpu\":\"%s\",\"gpu\":\"%s\"},"
            "\"gpu\":{\"alive\":%s,\"restarts\":%llu}"
        "}",
        MAESTRO_VERSION_STRING, (long long)uptime_s,
        g_cfg.ram_enabled ? "on" : "off",
        g_cfg.cpu_enabled ? "on" : "off",
        g_gpu_alive.load() ? "on" : "off",
        g_gpu_alive.load() ? "true" : "false",
        (unsigned long long)g_gpu_restarts.load());
    return std::string(buf);
}

static std::string build_snapshot_json() {
    std::shared_lock<std::shared_mutex> rl(g_ram_mtx);
    size_t n_ram = g_ram_by_id.size();
    uint64_t ram_bytes = 0;
    for (auto& kv : g_ram_by_id) ram_bytes += kv.second->size_bytes;
    rl.unlock();
    size_t cpu_n = 0, cpu_b = 0;
    {
        std::lock_guard<std::mutex> lk(g_cpu_mtx);
        cpu_n = g_cpu_cache.size();
        cpu_b = g_cpu_cache_bytes;
    }
    char buf[2048];
    snprintf(buf, sizeof(buf),
        "{"
            "\"version\":\"%s\","
            "\"ram\":{\"models\":%zu,\"bytes\":%llu},"
            "\"tensor_cache\":{\"entries\":%zu,\"bytes\":%zu},"
            "\"cpu\":{\"entries\":%zu,\"bytes\":%zu,\"hits\":%llu,\"misses\":%llu,\"evicts\":%llu,\"pool_threads\":%zu},"
            "\"gpu\":{\"alive\":%s,\"restarts\":%llu}"
        "}",
        MAESTRO_VERSION_STRING,
        n_ram, (unsigned long long)ram_bytes,
        g_tensor_cache.count(), g_tensor_cache.bytes(),
        cpu_n, cpu_b,
        (unsigned long long)g_cpu_hits.load(),
        (unsigned long long)g_cpu_misses.load(),
        (unsigned long long)g_cpu_evicts.load(),
        g_pool_cpu ? g_pool_cpu->size() : 0,
        g_gpu_alive.load() ? "true" : "false",
        (unsigned long long)g_gpu_restarts.load());
    return std::string(buf);
}

static std::string build_metrics_text() {
    // Prometheus exposition format
    auto uptime_s = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - g_started_at).count();
    std::ostringstream o;
    std::shared_lock<std::shared_mutex> rl(g_ram_mtx);
    size_t n_ram = g_ram_by_id.size();
    uint64_t ram_bytes = 0;
    for (auto& kv : g_ram_by_id) ram_bytes += kv.second->size_bytes;
    rl.unlock();
    size_t cpu_n, cpu_b;
    {
        std::lock_guard<std::mutex> lk(g_cpu_mtx);
        cpu_n = g_cpu_cache.size(); cpu_b = g_cpu_cache_bytes;
    }
    o << "# HELP maestro_uptime_seconds Daemon uptime in seconds\n";
    o << "# TYPE maestro_uptime_seconds counter\n";
    o << "maestro_uptime_seconds " << uptime_s << "\n";
    o << "# HELP maestro_ram_models Number of mmapped models\n";
    o << "# TYPE maestro_ram_models gauge\n";
    o << "maestro_ram_models " << n_ram << "\n";
    o << "maestro_ram_bytes " << ram_bytes << "\n";
    o << "maestro_tensor_cache_entries " << g_tensor_cache.count() << "\n";
    o << "maestro_tensor_cache_bytes " << g_tensor_cache.bytes() << "\n";
    o << "maestro_cpu_cache_entries " << cpu_n << "\n";
    o << "maestro_cpu_cache_bytes " << cpu_b << "\n";
    o << "maestro_cpu_hits_total " << g_cpu_hits.load() << "\n";
    o << "maestro_cpu_misses_total " << g_cpu_misses.load() << "\n";
    o << "maestro_cpu_evicts_total " << g_cpu_evicts.load() << "\n";
    o << "maestro_gpu_alive " << (g_gpu_alive.load() ? 1 : 0) << "\n";
    o << "maestro_gpu_restarts_total " << g_gpu_restarts.load() << "\n";
    return o.str();
}

static void handle_ctl(const maestro::Connection& conn,
                       const maestro_unified_request& req,
                       const std::vector<uint8_t>& /*payload*/) {
    auto uptime_s = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now() - g_started_at).count();
    switch (req.op_code) {
        case CTL_OP_PING:
            send_response(conn, req.request_id, UNI_STATUS_OK, 0,
                          (uint64_t)uptime_s, "pong", 4); return;
        case CTL_OP_VERSION:
            send_body(conn, req.request_id, UNI_STATUS_OK, 0, MAESTRO_VERSION_STRING); return;
        case CTL_OP_HEALTH:   send_body(conn, req.request_id, UNI_STATUS_OK, 0, build_health_json());   return;
        case CTL_OP_SNAPSHOT: send_body(conn, req.request_id, UNI_STATUS_OK, 0, build_snapshot_json()); return;
        case CTL_OP_GPU_RESTART: {
            bool ok = gpu_restart_worker();
            send_status(conn, req.request_id, ok ? UNI_STATUS_OK : UNI_STATUS_INTERNAL);
            return;
        }
        case CTL_OP_SHUTDOWN: {
            LOG_INFO("CTL: shutdown requested via pipe");
            send_status(conn, req.request_id, UNI_STATUS_OK);
            g_shutdown.store(true);
            HANDLE h = CreateFileW(MAESTRO_UNIFIED_PIPE_NAME,
                                   GENERIC_READ | GENERIC_WRITE,
                                   0, NULL, OPEN_EXISTING, 0, NULL);
            if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
            return;
        }
        default: send_status(conn, req.request_id, UNI_STATUS_UNSUPPORTED); return;
    }
}

// =============================================================================
// Per-connection request loop (persistent connections).
// Reads requests in a loop until the peer disconnects. This is the major
// throughput win over v1, which closed the pipe after each request.
// =============================================================================
static void process_one_request(const maestro::Connection& conn,
                                const maestro_unified_request& req,
                                const std::vector<uint8_t>& payload) {
    try {
        switch (req.service_id) {
            case MAESTRO_SERVICE_PING:
                send_response(conn, req.request_id, UNI_STATUS_OK, 0, 0, "pong", 4);
                break;
            case MAESTRO_SERVICE_RAM:
                if (!g_cfg.ram_enabled) { send_status(conn, req.request_id, UNI_STATUS_NOT_AVAILABLE); break; }
                handle_ram(conn, req, payload); break;
            case MAESTRO_SERVICE_CPU:
                if (!g_cfg.cpu_enabled) { send_status(conn, req.request_id, UNI_STATUS_NOT_AVAILABLE); break; }
                handle_cpu(conn, req, payload); break;
            case MAESTRO_SERVICE_GPU:
                handle_gpu(conn, req, payload); break;
            case MAESTRO_SERVICE_CTL:
                handle_ctl(conn, req, payload); break;
            default:
                send_status(conn, req.request_id, UNI_STATUS_UNSUPPORTED); break;
        }
    } catch (const std::exception& ex) {
        LOG_ERROR("request handler exception: %s", ex.what());
        send_status(conn, req.request_id, UNI_STATUS_INTERNAL);
    } catch (...) {
        LOG_ERROR("request handler: unknown exception");
        send_status(conn, req.request_id, UNI_STATUS_INTERNAL);
    }
}

static void connection_loop(maestro::Connection conn) {
    struct Guard {
        maestro::Connection& c;
        ~Guard() { c.close(); }
    } guard{conn};
    while (!g_shutdown.load()) {
        maestro_unified_request req;
        if (!conn.read_full(&req, sizeof(req))) return;   // peer closed
        if (req.magic != MAESTRO_UNIFIED_MAGIC ||
            (req.version != MAESTRO_UNIFIED_VERSION &&
             req.version != MAESTRO_UNIFIED_VERSION_LEGACY) ||
            req.payload_size > (1ull << 32)) {
            send_status(conn, req.request_id, UNI_STATUS_BAD_REQUEST);
            return;
        }
        std::vector<uint8_t> payload;
        try { payload.resize((size_t)req.payload_size); }
        catch (...) { send_status(conn, req.request_id, UNI_STATUS_INTERNAL); return; }
        if (req.payload_size &&
            !conn.read_full(payload.data(), payload.size())) {
            return;
        }
        process_one_request(conn, req, payload);
    }
}

// =============================================================================
// Main
// =============================================================================
static void print_usage() {
    fprintf(stderr,
        "%s\n"
        "usage: maestro_unified_daemon.exe [options]\n"
        "  --config PATH            config.json (default: ./config.json)\n"
        "  --cpu-cache-gb N         CPU result cache cap, GiB (0 = unlimited)\n"
        "  --tensor-cache-gb N      tensor cache soft limit, GiB (0 = no eviction)\n"
        "  --cpu-pool-threads N     CPU compute pool size (0 = autotune)\n"
        "  --pipe-pool-threads N    pipe accept pool size (0 = autotune)\n"
        "  --gpu-python PATH        python.exe with torch/CUDA\n"
        "  --gpu-worker PATH        maestro_unified_gpu_worker.py\n"
        "  --gpu-default-gguf PATH  optional GGUF for preloading\n"
        "  --no-gpu                 disable GPU service\n"
        "  --no-watchdog            disable GPU watchdog auto-restart\n"
        "  --allow-everyone         allow Everyone in the pipe ACL (not recommended)\n"
        "  --numa-pinning           pin pool threads to NUMA-local CPUs (no BLAS)\n"
        "  --transport pipe|tcp     enable TCP listener as well (default: pipe only)\n"
        "  --bind ADDR:PORT         TCP bind (default 127.0.0.1:9100)\n"
        "  --auth-token TOKEN       HMAC pre-shared key for TCP (required if TCP on)\n"
        "  --http-port PORT         expose /metrics + /health on 127.0.0.1:PORT\n"
        "  --log-file PATH          rotating log file\n"
        "  --log-max-mb N           rotate at N MiB (default 64)\n"
        "  --log-backups N          historical files to keep (default 5)\n"
        "  --version | --help\n",
        MAESTRO_VERSION_STRING);
}

int main(int argc, char** argv) {
    SetConsoleCtrlHandler(console_handler, TRUE);
    g_started_at = std::chrono::steady_clock::now();

    std::string cli_config_path;
    for (int i = 1; i < argc; ++i) {
        if ((!strcmp(argv[i], "--config") || !strcmp(argv[i], "-c")) && i + 1 < argc) {
            cli_config_path = argv[++i];
        } else if (!strcmp(argv[i], "--version")) {
            printf("%s\n", MAESTRO_VERSION_STRING); return 0;
        } else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_usage(); return 0;
        }
    }

    // 1) defaults
    // 2) JSON
    std::string cfg_path = Config::find_config_path(cli_config_path);
    maestro::Json cfg_json;
    bool have_cfg = Config::load_file(cfg_path, cfg_json);
    if (have_cfg) g_cfg.apply_json(cfg_json);
    // 3) env
    g_cfg.apply_env();
    // 4) CLI
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](std::string& dst) {
            if (i + 1 >= argc) { print_usage(); exit(2); }
            dst = argv[++i];
        };
        if (a == "--config" || a == "-c") { ++i; }
        else if (a == "--cpu-cache-gb")    { g_cfg.cpu_cache_bytes_max = (size_t)(atof(argv[++i]) * (1ull<<30)); }
        else if (a == "--tensor-cache-gb") { g_cfg.tensor_cache_max    = (size_t)(atof(argv[++i]) * (1ull<<30)); }
        else if (a == "--cpu-pool-threads")  { g_cfg.cpu_pool_threads  = (size_t)atoi(argv[++i]); }
        else if (a == "--pipe-pool-threads") { g_cfg.pipe_pool_threads = (size_t)atoi(argv[++i]); }
        else if (a == "--gpu-python")        need(g_cfg.gpu_python_exe);
        else if (a == "--gpu-worker")        need(g_cfg.gpu_worker_path);
        else if (a == "--gpu-default-gguf")  need(g_cfg.gpu_default_gguf);
        else if (a == "--no-gpu")            g_cfg.gpu_enabled  = false;
        else if (a == "--no-watchdog")       g_cfg.gpu_watchdog = false;
        else if (a == "--allow-everyone")    g_cfg.pipe_allow_everyone = true;
        else if (a == "--numa-pinning")      g_cfg.numa_pinning = true;
        else if (a == "--transport") {
            std::string t; need(t);
            if (t == "tcp") g_cfg.tcp_enabled = true;
        }
        else if (a == "--bind") {
            std::string b; need(b);
            size_t c = b.find(':');
            if (c != std::string::npos) {
                g_cfg.tcp_bind_addr = b.substr(0, c);
                g_cfg.tcp_bind_port = (uint16_t)atoi(b.substr(c+1).c_str());
            }
        }
        else if (a == "--auth-token")        need(g_cfg.tcp_auth_token);
        else if (a == "--http-port") {
            g_cfg.http_enabled = true;
            g_cfg.http_bind_port = (uint16_t)atoi(argv[++i]);
        }
        else if (a == "--log-file")          need(g_cfg.log_path);
        else if (a == "--log-max-mb")        { g_cfg.log_max_bytes = (uint64_t)(atof(argv[++i]) * 1024 * 1024); }
        else if (a == "--log-backups")       { g_cfg.log_backups   = atoi(argv[++i]); }
        else if (a == "--version" || a == "--help" || a == "-h") { continue; }
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (!g_cfg.log_path.empty()) {
        maestro::RotatingLogger::instance().configure(g_cfg.log_path,
                                                      g_cfg.log_max_bytes,
                                                      g_cfg.log_backups);
    }
    LOG_INFO("starting %s", MAESTRO_VERSION_STRING);
    LOG_INFO("config: %s%s", cfg_path.c_str(), have_cfg ? "" : " (not found, using defaults)");

    // Autotune
    auto hw   = maestro::detect_hardware();
    auto tune = maestro::autotune(hw);
    if (g_cfg.cpu_pool_threads  == 0) g_cfg.cpu_pool_threads  = tune.cpu_pool_threads;
    if (g_cfg.pipe_pool_threads == 0) g_cfg.pipe_pool_threads = tune.pipe_pool_threads;
    LOG_INFO("hardware: %s, %u physical / %u logical cores, %.1f GB RAM",
             hw.cpu_brand.c_str(), hw.physical_cores, hw.logical_cores,
             hw.total_ram_bytes / (1024.0 * 1024.0 * 1024.0));
    LOG_INFO("autotune: cpu_pool=%zu pipe_pool=%zu cpu_cache=%zu MB tensor_cache=%zu MB",
             g_cfg.cpu_pool_threads, g_cfg.pipe_pool_threads,
             g_cfg.cpu_cache_bytes_max / (1024*1024),
             g_cfg.tensor_cache_max / (1024*1024));

#ifdef HAS_CBLAS
    if (tune.blas_threads > 0) {
        // openblas_set_num_threads / mkl_set_num_threads aren't part of the
        // CBLAS API but most implementations expose them. We try OpenBLAS.
        typedef void (*OB_SetNum)(int);
        HMODULE m = GetModuleHandleA("libopenblas.dll");
        if (m) {
            OB_SetNum f = (OB_SetNum)GetProcAddress(m, "openblas_set_num_threads");
            if (f) { f(tune.blas_threads); LOG_INFO("BLAS threads set to %d", tune.blas_threads); }
        }
    }
    LOG_INFO("CPU kernels: OpenBLAS path active (HAS_CBLAS)");
#else
    LOG_INFO("CPU kernels: tiled multi-threaded fallback (no BLAS)");
#endif

    g_pool_cpu  = std::make_unique<maestro::ThreadPool>(g_cfg.cpu_pool_threads);
    g_pool_pipe = std::make_unique<maestro::ThreadPool>(g_cfg.pipe_pool_threads);

    // NUMA topology: log unconditionally, pin opt-in
    auto numa_topo = maestro::detect_numa_topology();
    if (numa_topo.multi_node) {
        LOG_INFO("NUMA: %d nodes detected", numa_topo.n_nodes);
        for (const auto& nd : numa_topo.nodes) {
            LOG_INFO("  node %d: %llu MiB free, cpu_mask=0x%llx",
                     nd.node, (unsigned long long)(nd.available_bytes / (1024*1024)),
                     (unsigned long long)nd.cpu_mask);
        }
        if (g_cfg.numa_pinning) {
#ifdef HAS_CBLAS
            LOG_WARN("NUMA pinning is enabled WITH OpenBLAS - this may conflict "
                     "with OpenBLAS's own thread affinity. Consider setting "
                     "numa_pinning=false in config when using BLAS.");
#endif
            LOG_INFO("NUMA pinning: distributing pool workers round-robin");
            maestro::pin_pool_round_robin(*g_pool_cpu,  numa_topo);
            maestro::pin_pool_round_robin(*g_pool_pipe, numa_topo);
        } else {
            LOG_INFO("NUMA pinning: OFF (set numa_pinning=true to enable; "
                     "recommended only without OpenBLAS)");
        }
    } else {
        LOG_INFO("NUMA: single-node system, no pinning needed");
    }

    // GPU
    bool gpu_ok = gpu_start_worker();
    LOG_INFO("services: RAM=%s CPU=%s GPU=%s",
             g_cfg.ram_enabled ? "on" : "off",
             g_cfg.cpu_enabled ? "on" : "off",
             gpu_ok ? "on" : "off");

    std::thread watchdog_thread;
    if (g_cfg.gpu_watchdog && g_cfg.gpu_enabled) {
        watchdog_thread = std::thread(gpu_watchdog_loop);
        LOG_INFO("GPU watchdog: every %us, max_restarts=%u",
                 g_cfg.gpu_health_interval_s, g_cfg.gpu_max_restarts);
    }

    // Pipe security
    PipeSecurity sec;
    bool sec_ok = build_pipe_security(sec, g_cfg.pipe_allow_everyone);
    if (!sec_ok) LOG_WARN("could not build pipe ACL, using default Windows DACL");
    SECURITY_ATTRIBUTES* psa = sec_ok ? &sec.sa : NULL;

    HANDLE pipe = CreateNamedPipeW(MAESTRO_UNIFIED_PIPE_NAME,
        PIPE_ACCESS_DUPLEX,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        PIPE_UNLIMITED_INSTANCES,
        1 << 20, 1 << 20, 0, psa);
    if (pipe == INVALID_HANDLE_VALUE) {
        LOG_ERROR("CreateNamedPipe initial failed GLE=%lu", GetLastError());
        gpu_stop_worker(); return 1;
    }
    CloseHandle(pipe);
    LOG_INFO("listening on %ls", MAESTRO_UNIFIED_PIPE_NAME);

    // Optional TCP listener
    if (g_cfg.tcp_enabled) {
        bool tok = g_tcp_listener.start(
            g_cfg.tcp_bind_addr, g_cfg.tcp_bind_port,
            g_cfg.tcp_auth_token, *g_pool_pipe,
            [](SOCKET s) {
                connection_loop(maestro::Connection::from_tcp(s));
            });
        if (!tok) LOG_WARN("TCP listener could not start - continuing pipe-only");
    }

    // Optional HTTP metrics
    if (g_cfg.http_enabled) {
        g_http_metrics.start(g_cfg.http_bind_addr, g_cfg.http_bind_port,
                             build_metrics_text,
                             [] { return g_gpu_alive.load() || !g_cfg.gpu_enabled; });
    }

    // Main accept loop for the named pipe
    while (!g_shutdown.load()) {
        HANDLE p = CreateNamedPipeW(MAESTRO_UNIFIED_PIPE_NAME,
            PIPE_ACCESS_DUPLEX,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
            PIPE_UNLIMITED_INSTANCES,
            1 << 20, 1 << 20, 0, psa);
        if (p == INVALID_HANDLE_VALUE) {
            LOG_ERROR("CreateNamedPipe failed GLE=%lu", GetLastError());
            Sleep(100); continue;
        }
        BOOL connected = ConnectNamedPipe(p, NULL)
                            ? TRUE
                            : (GetLastError() == ERROR_PIPE_CONNECTED);
        if (g_shutdown.load()) { DisconnectNamedPipe(p); CloseHandle(p); break; }
        if (!connected) { CloseHandle(p); continue; }
        g_pool_pipe->enqueue([p] {
            connection_loop(maestro::Connection::from_pipe(p));
        });
    }

    LOG_INFO("snapshot: %s", build_snapshot_json().c_str());

    g_http_metrics.stop();
    g_tcp_listener.stop();
    g_pool_pipe->shutdown();
    if (watchdog_thread.joinable()) watchdog_thread.join();
    gpu_stop_worker();
    {
        std::unique_lock<std::shared_mutex> wl(g_ram_mtx);
        for (auto& kv : g_ram_by_id) {
            auto& e = kv.second;
            if (e->view)     UnmapViewOfFile(e->view);
            if (e->hMapping) CloseHandle(e->hMapping);
            if (e->hFile != INVALID_HANDLE_VALUE) CloseHandle(e->hFile);
        }
        g_ram_by_id.clear(); g_ram_by_path.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_cpu_mtx);
        g_cpu_cache.clear(); g_cpu_lru.clear(); g_cpu_cache_bytes = 0;
    }
    g_pool_cpu->shutdown();
    LOG_INFO("stopped");
    maestro::RotatingLogger::instance().shutdown();
    return 0;
}
