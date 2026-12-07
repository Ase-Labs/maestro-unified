/*
 * tensor_cache.hpp - persistent tensor store for the Maestro daemon.
 *
 * Why this exists
 * ---------------
 * During training (gist_multi_agent.py / Saho_Gist), every forward pass
 * calls MaestroLinear.forward, which currently sends the full weight
 * tensor across the named pipe on every call. For a 350M parameter model
 * on CPU, that is multiple gigabytes of pipe traffic per training step.
 *
 * With this cache, the client uploads each weight tensor *once* (when
 * its memory address or content hash changes), receives a stable
 * tensor_id, and from then on sends only the input activations plus the
 * id. Bandwidth drops by >90% for typical training shapes.
 *
 * Thread-safety: writes hold an exclusive lock; reads take a shared lock
 * and return a shared_ptr so the tensor remains valid even if another
 * thread drops it concurrently.
 */
#ifndef MAESTRO_TENSOR_CACHE_HPP
#define MAESTRO_TENSOR_CACHE_HPP

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "xxhash.h"
#include "maestro_unified_proto.h"

namespace maestro {

struct StoredTensor {
    uint64_t                              id          = 0;
    uint32_t                              dtype       = MAESTRO_DTYPE_FP32;
    std::vector<uint32_t>                 shape;
    std::vector<uint8_t>                  data;       // raw bytes
    uint64_t                              content_hash = 0;
    std::chrono::system_clock::time_point created_at;
    std::atomic<uint64_t>                 access_count{0};

    StoredTensor() : created_at(std::chrono::system_clock::now()) {}

    size_t bytes() const { return data.size(); }
    size_t elements() const {
        size_t n = 1; for (auto d : shape) n *= d; return n;
    }
};

class TensorCache {
public:
    TensorCache() = default;

    /* Store or look up a tensor by content hash. If a tensor with the same
       content hash already exists, returns its existing id (so identical
       weights aren't duplicated). Returns 0 on failure. */
    uint64_t store(uint32_t dtype, std::vector<uint32_t> shape,
                   std::vector<uint8_t> data) {
        uint64_t h = XXH64(data.data(), data.size(), 0);
        std::unique_lock<std::shared_mutex> wl(mtx_);
        auto it_h = by_hash_.find(h);
        if (it_h != by_hash_.end()) {
            auto sp = it_h->second.lock();
            if (sp) {
                sp->access_count.fetch_add(1);
                return sp->id;
            }
            // expired weak_ptr, fall through
        }
        auto t = std::make_shared<StoredTensor>();
        t->id           = next_id_.fetch_add(1);
        t->dtype        = dtype;
        t->shape        = std::move(shape);
        t->data         = std::move(data);
        t->content_hash = h;
        t->access_count.store(1);
        total_bytes_ += t->bytes();
        by_id_[t->id]      = t;
        by_hash_[h]        = t;
        return t->id;
    }

    std::shared_ptr<StoredTensor> get(uint64_t id) const {
        std::shared_lock<std::shared_mutex> rl(mtx_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return nullptr;
        it->second->access_count.fetch_add(1);
        return it->second;
    }

    bool drop(uint64_t id) {
        std::unique_lock<std::shared_mutex> wl(mtx_);
        auto it = by_id_.find(id);
        if (it == by_id_.end()) return false;
        total_bytes_ -= it->second->bytes();
        by_hash_.erase(it->second->content_hash);
        by_id_.erase(it);
        return true;
    }

    size_t count() const {
        std::shared_lock<std::shared_mutex> rl(mtx_);
        return by_id_.size();
    }
    size_t bytes() const {
        std::shared_lock<std::shared_mutex> rl(mtx_);
        return total_bytes_;
    }

    /* Snapshot of (id, dtype, shape, bytes, access_count) tuples for the
       diagnostics endpoint. Cheap (just metadata, no payload). */
    std::string list_text() const {
        std::shared_lock<std::shared_mutex> rl(mtx_);
        std::string out;
        char buf[512];
        for (auto& kv : by_id_) {
            auto& t = kv.second;
            int n = std::snprintf(buf, sizeof(buf), "%llu\t%u\t",
                                  (unsigned long long)t->id, t->dtype);
            out.append(buf, (size_t)std::max(0, n));
            for (size_t i = 0; i < t->shape.size(); ++i) {
                int m = std::snprintf(buf, sizeof(buf),
                                      i == 0 ? "%u" : "x%u", t->shape[i]);
                out.append(buf, (size_t)std::max(0, m));
            }
            int n2 = std::snprintf(buf, sizeof(buf), "\t%zu\t%016llx\t%llu\n",
                                   t->bytes(),
                                   (unsigned long long)t->content_hash,
                                   (unsigned long long)t->access_count.load());
            out.append(buf, (size_t)std::max(0, n2));
        }
        return out;
    }

    /* Evict tensors that haven't been accessed in a while, in LRU-ish
       fashion. Called when the cache exceeds a soft limit. */
    size_t evict_unused(size_t max_total_bytes) {
        std::unique_lock<std::shared_mutex> wl(mtx_);
        if (total_bytes_ <= max_total_bytes) return 0;
        // Collect candidates sorted by access_count ascending
        std::vector<std::pair<uint64_t, uint64_t>> by_access; // (count, id)
        by_access.reserve(by_id_.size());
        for (auto& kv : by_id_) {
            by_access.emplace_back(kv.second->access_count.load(), kv.first);
        }
        std::sort(by_access.begin(), by_access.end());
        size_t evicted = 0;
        for (auto& p : by_access) {
            if (total_bytes_ <= max_total_bytes) break;
            auto it = by_id_.find(p.second);
            if (it == by_id_.end()) continue;
            total_bytes_ -= it->second->bytes();
            by_hash_.erase(it->second->content_hash);
            by_id_.erase(it);
            ++evicted;
        }
        return evicted;
    }

private:
    mutable std::shared_mutex                                       mtx_;
    std::unordered_map<uint64_t, std::shared_ptr<StoredTensor>>     by_id_;
    std::unordered_map<uint64_t, std::weak_ptr<StoredTensor>>       by_hash_;
    std::atomic<uint64_t>                                           next_id_{1};
    size_t                                                          total_bytes_ = 0;
};

} // namespace maestro

#endif // MAESTRO_TENSOR_CACHE_HPP
