/*
 * autotune.hpp - hardware detection and self-configuring defaults.
 *
 * On startup the daemon inspects the machine and picks sensible values
 * for thread pool sizes, cache limits, and BLAS thread count. The user
 * can still override everything via config.json or CLI.
 *
 * Two profiles are tuned in particular:
 *   - "server"      : 2x Xeon E5-2630 v2, 224 GB DDR3, 2x Tesla P4
 *   - "workstation" : 2x Xeon Gold 6134,  256 GB DDR4, 2x Quadro RTX 6000
 *
 * but the logic is generic - any reasonable Windows host gets reasonable
 * defaults.
 */
#ifndef MAESTRO_AUTOTUNE_HPP
#define MAESTRO_AUTOTUNE_HPP

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <intrin.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace maestro {

struct HardwareProfile {
    std::string  os_name           = "Windows";
    uint32_t     logical_cores     = 0;
    uint32_t     physical_cores    = 0;
    uint32_t     numa_nodes        = 1;
    uint64_t     total_ram_bytes   = 0;
    uint64_t     avail_ram_bytes   = 0;
    bool         is_workstation    = false;   // heuristic
    std::string  cpu_brand;
};

inline std::string read_cpu_brand_string() {
    // CPUID 0x80000002..04 returns 48 bytes of ASCII brand
    int regs[4] = {0,0,0,0};
    char buf[64]; memset(buf, 0, sizeof(buf));
    __cpuid(regs, 0x80000000);
    if ((uint32_t)regs[0] < 0x80000004) return "";
    int idx = 0;
    for (int func = 0x80000002; func <= 0x80000004; ++func) {
        __cpuid(regs, func);
        memcpy(buf + idx, regs, 16);
        idx += 16;
    }
    // strip trailing nul and spaces
    std::string s(buf);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\0')) s.pop_back();
    return s;
}

inline HardwareProfile detect_hardware() {
    HardwareProfile h;
    SYSTEM_INFO si; GetSystemInfo(&si);
    h.logical_cores = si.dwNumberOfProcessors;

    // Physical / logical core count via GetLogicalProcessorInformation
    DWORD len = 0;
    GetLogicalProcessorInformation(NULL, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        if (GetLogicalProcessorInformation(
                (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION)buf.data(), &len)) {
            auto* arr = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION)buf.data();
            size_t n = len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
            uint32_t pc = 0, nn = 0;
            for (size_t i = 0; i < n; ++i) {
                if (arr[i].Relationship == RelationProcessorCore) pc++;
                else if (arr[i].Relationship == RelationNumaNode)  nn++;
            }
            h.physical_cores = pc > 0 ? pc : h.logical_cores;
            h.numa_nodes     = nn > 0 ? nn : 1;
        }
    }
    if (h.physical_cores == 0) h.physical_cores = h.logical_cores;

    MEMORYSTATUSEX ms; ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        h.total_ram_bytes = ms.ullTotalPhys;
        h.avail_ram_bytes = ms.ullAvailPhys;
    }
    h.cpu_brand      = read_cpu_brand_string();
    h.is_workstation = (h.total_ram_bytes >= 192ull * 1024 * 1024 * 1024)
                    && (h.physical_cores >= 16);
    return h;
}

inline std::string hardware_json(const HardwareProfile& h) {
    char buf[768];
    int n = std::snprintf(buf, sizeof(buf),
        "{"
            "\"os\":\"%s\","
            "\"cpu_brand\":\"%s\","
            "\"logical_cores\":%u,"
            "\"physical_cores\":%u,"
            "\"numa_nodes\":%u,"
            "\"total_ram_gb\":%.1f,"
            "\"available_ram_gb\":%.1f,"
            "\"is_workstation\":%s"
        "}",
        h.os_name.c_str(),
        h.cpu_brand.c_str(),
        h.logical_cores, h.physical_cores, h.numa_nodes,
        h.total_ram_bytes / (1024.0 * 1024.0 * 1024.0),
        h.avail_ram_bytes / (1024.0 * 1024.0 * 1024.0),
        h.is_workstation ? "true" : "false");
    return std::string(buf, std::max(0, n));
}

/* Pick reasonable defaults given the hardware. The caller may overwrite
   any field before the daemon goes live. */
struct AutoTunedDefaults {
    size_t cpu_pool_threads   = 8;
    size_t pipe_pool_threads  = 16;
    size_t cpu_cache_bytes    = 0;        // unlimited unless RAM is small
    size_t tensor_cache_bytes = 0;        // soft limit for eviction
    int    blas_threads       = 0;        // 0 = library default
};

inline AutoTunedDefaults autotune(const HardwareProfile& h) {
    AutoTunedDefaults t;
    // Reserve a few cores for Windows + the GPU worker subprocess; leave
    // hyperthreads for the BLAS layer where they actually help.
    if (h.physical_cores >= 24) {
        t.cpu_pool_threads  = h.physical_cores - 4;
        t.pipe_pool_threads = 32;
        t.blas_threads      = (int)(h.physical_cores / 2);
    } else if (h.physical_cores >= 12) {
        t.cpu_pool_threads  = h.physical_cores - 2;
        t.pipe_pool_threads = 16;
        t.blas_threads      = (int)(h.physical_cores / 2);
    } else {
        t.cpu_pool_threads  = h.physical_cores;
        t.pipe_pool_threads = 8;
        t.blas_threads      = (int)h.physical_cores;
    }
    // Cache size: aim for ~1/3 of available RAM, capped at 96 GB so the
    // OS keeps room for the file system cache.
    uint64_t cap = 96ull * 1024 * 1024 * 1024;
    uint64_t third = h.avail_ram_bytes / 3;
    t.cpu_cache_bytes    = (size_t)std::min<uint64_t>(third, cap);
    t.tensor_cache_bytes = (size_t)std::min<uint64_t>(third, cap);
    return t;
}

} // namespace maestro

#endif // MAESTRO_AUTOTUNE_HPP
