/*
 * numa.hpp - NUMA topology detection and helpers (opt-in).
 *
 * Use this only when:
 *   (a) the host has more than one NUMA node (dual-socket Xeons), and
 *   (b) you are NOT using OpenBLAS - OpenBLAS does NUMA pinning itself
 *       and conflicting affinity masks would hurt performance.
 *
 * What it offers:
 *   - detect_numa_topology(): enumerate nodes, memory, CPU masks
 *   - numa_alloc / numa_free: allocate pages from a specific node
 *   - pin_thread_to_node(): bind the calling thread to a node's CPUs
 *   - pin_pool_round_robin(pool, info): distribute a ThreadPool's
 *     workers across nodes evenly
 *
 * Everything is best-effort: if NUMA APIs fail (single-socket box,
 * older Windows, restricted token) the helpers silently fall back to
 * "no pinning" and the caller gets a workable, non-pinned thread.
 *
 * Why opt-in (config flag numa_pinning):
 *   On a uniformly-loaded box without remote-NUMA penalty the pinning
 *   has no effect. With BLAS active it can hurt. We trust the operator
 *   to know whether their workload benefits.
 */
#ifndef MAESTRO_NUMA_HPP
#define MAESTRO_NUMA_HPP

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "thread_pool.hpp"

namespace maestro {

struct NumaNodeInfo {
    int        node;                 // 0-based node number
    uint64_t   available_bytes = 0;  // memory available on this node at probe time
    DWORD_PTR  cpu_mask        = 0;  // CPUs in this node (within current group)
    USHORT     group           = 0;  // processor group (rarely > 0)
};

struct NumaTopology {
    int                       n_nodes      = 1;     // >=1 always
    bool                      multi_node   = false; // true if real NUMA
    std::vector<NumaNodeInfo> nodes;
};

inline NumaTopology detect_numa_topology() {
    NumaTopology t;
    ULONG highest = 0;
    if (!GetNumaHighestNodeNumber(&highest)) {
        t.nodes.push_back({0, 0, ~(DWORD_PTR)0, 0});
        return t;
    }
    for (ULONG n = 0; n <= highest; ++n) {
        NumaNodeInfo info{};
        info.node = (int)n;

        ULONGLONG avail = 0;
        GetNumaAvailableMemoryNode(n, &avail);
        info.available_bytes = (uint64_t)avail;

        // GetNumaNodeProcessorMaskEx supports processor groups. On a
        // single-group box (Ihre Maschinen mit 24/32 Threads passen rein)
        // group is 0 and the mask is the same as GetNumaNodeProcessorMask
        // would return.
        GROUP_AFFINITY ga{};
        if (GetNumaNodeProcessorMaskEx((USHORT)n, &ga)) {
            info.cpu_mask = (DWORD_PTR)ga.Mask;
            info.group    = ga.Group;
        } else {
            ULONGLONG mask = 0;
            GetNumaNodeProcessorMask(n, &mask);
            info.cpu_mask = (DWORD_PTR)mask;
        }

        if (info.cpu_mask != 0) {
            t.nodes.push_back(info);
        }
    }
    if (t.nodes.empty()) {
        t.nodes.push_back({0, 0, ~(DWORD_PTR)0, 0});
    }
    t.n_nodes    = (int)t.nodes.size();
    t.multi_node = t.n_nodes > 1;
    return t;
}

/*
 * Allocate `bytes` of pages from a specific NUMA node.
 *
 * Returns nullptr on failure (typical reasons: insufficient permission,
 * node has no free pages, requested size is huge). Callers should fall
 * back to a regular `new` / `std::vector` on failure - the daemon never
 * crashes because NUMA pages aren't available.
 */
inline void* numa_alloc(size_t bytes, int node) {
    if (bytes == 0) return nullptr;
    void* p = VirtualAllocExNuma(
        GetCurrentProcess(), nullptr, bytes,
        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE, (DWORD)node);
    return p;
}

inline bool numa_free(void* ptr) {
    if (!ptr) return true;
    return VirtualFree(ptr, 0, MEM_RELEASE) != 0;
}

/*
 * Pin the calling thread to a NUMA node's CPU mask. Returns true on
 * success, false on failure (caller should treat failure as benign).
 *
 * Uses SetThreadGroupAffinity when the topology actually has multiple
 * processor groups (rare; >64 logical processors). Otherwise falls
 * back to SetThreadAffinityMask which is supported everywhere.
 */
inline bool pin_thread_to_node(const NumaTopology& topo, int node) {
    if (node < 0 || node >= (int)topo.nodes.size()) return false;
    const NumaNodeInfo& info = topo.nodes[node];
    if (info.cpu_mask == 0) return false;

    HANDLE th = GetCurrentThread();
    // If processor groups exist, try the group-aware API first.
    if (info.group != 0) {
        GROUP_AFFINITY ga{};
        ga.Mask  = (KAFFINITY)info.cpu_mask;
        ga.Group = info.group;
        if (SetThreadGroupAffinity(th, &ga, nullptr)) return true;
        // fall through to legacy API
    }
    DWORD_PTR prev = SetThreadAffinityMask(th, info.cpu_mask);
    return prev != 0;
}

/*
 * Round-robin assignment of pool workers across NUMA nodes.
 *
 * Each worker thread, on its first iteration, pins itself to the node
 * derived from its slot index. The pinning is a one-time setup task
 * submitted via the pool's enqueue path.
 *
 * Safe to call multiple times; superfluous calls just re-pin, which is
 * cheap (microseconds).
 */
inline void pin_pool_round_robin(ThreadPool& pool, const NumaTopology& topo) {
    if (!topo.multi_node) return;
    size_t n = pool.size();
    if (n == 0) return;
    std::atomic<size_t> done{0};

    // Capture topo by value: pin lambdas may outlive this function's
    // return if pool workers happen to be busy elsewhere.
    NumaTopology topo_copy = topo;
    for (size_t i = 0; i < n; ++i) {
        int node = (int)(i % topo_copy.nodes.size());
        pool.enqueue([topo_copy, node, &done] {
            pin_thread_to_node(topo_copy, node);
            done.fetch_add(1, std::memory_order_release);
        });
    }
    // Best effort wait; if a slot is already busy it will pin on the
    // next available iteration. Don't block forever.
    for (int spin = 0; spin < 1000 && done.load() < n; ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

} // namespace maestro

#endif // MAESTRO_NUMA_HPP
