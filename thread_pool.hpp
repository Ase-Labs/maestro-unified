/*
 * thread_pool.hpp - lightweight fixed-size thread pool.
 *
 * Used for:
 *   1) accepting pipe connections without spawning unbounded detached threads
 *   2) parallelising CPU MatMul/Attention across the workstation's many cores
 *
 * Deliberately small (~100 lines) and dependency-free. Comparable to a
 * Boost.Asio or BS::thread_pool implementation but without any external
 * library so MinGW-w64 builds stay self-contained.
 */
#ifndef MAESTRO_THREAD_POOL_HPP
#define MAESTRO_THREAD_POOL_HPP

#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

namespace maestro {

class ThreadPool {
public:
    explicit ThreadPool(size_t n_threads) : stop_(false) {
        if (n_threads == 0) n_threads = 1;
        workers_.reserve(n_threads);
        for (size_t i = 0; i < n_threads; ++i) {
            workers_.emplace_back([this] { worker_loop_(); });
        }
    }

    ~ThreadPool() { shutdown(); }

    ThreadPool(const ThreadPool&)            = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    /* Fire-and-forget job. The pool owns the lifetime. */
    void enqueue(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (stop_) return;
            queue_.push(std::move(job));
        }
        cv_.notify_one();
    }

    /* Run `n_items` units of work in parallel, blocking until done.
       Useful for parallel-for over matrix rows or attention heads. */
    template <typename F>
    void parallel_for(size_t n_items, F&& fn) {
        if (n_items == 0) return;
        const size_t n_threads = workers_.size();
        if (n_threads <= 1 || n_items == 1) {
            for (size_t i = 0; i < n_items; ++i) fn(i);
            return;
        }
        std::atomic<size_t> idx{0};
        std::atomic<size_t> done{0};
        std::mutex done_mtx;
        std::condition_variable done_cv;
        const size_t to_dispatch = std::min(n_threads, n_items);
        for (size_t t = 0; t < to_dispatch; ++t) {
            enqueue([&, n_items, to_dispatch] {
                while (true) {
                    size_t i = idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_items) break;
                    try { fn(i); } catch (...) { /* keep going */ }
                }
                size_t cur = done.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (cur >= to_dispatch) {
                    std::lock_guard<std::mutex> lk(done_mtx);
                    done_cv.notify_all();
                }
            });
        }
        std::unique_lock<std::mutex> lk(done_mtx);
        done_cv.wait(lk, [&] {
            return done.load(std::memory_order_acquire) >= to_dispatch;
        });
    }

    size_t size() const { return workers_.size(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

private:
    void worker_loop_() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                job = std::move(queue_.front());
                queue_.pop();
            }
            try { job(); } catch (...) { /* never propagate out of worker */ }
        }
    }

    std::vector<std::thread>          workers_;
    std::queue<std::function<void()>> queue_;
    std::mutex                        mtx_;
    std::condition_variable           cv_;
    bool                              stop_;
};

} // namespace maestro

#endif // MAESTRO_THREAD_POOL_HPP
