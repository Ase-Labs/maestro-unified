/*
 * log_rotate.hpp - thread-safe logger with size-based file rotation.
 *
 * Replaces the v1 logger that wrote to a single file forever. The rotated
 * format follows nginx/Apache conventions: <name>.log, <name>.log.1, ...
 *
 *   LOG_INFO("worker %s started pid=%lu", name, pid);
 *
 * All levels are formatted with: HH:MM:SS.mmm  LEVEL  message
 * stderr always receives the message; the file (if open) receives a copy.
 */
#ifndef MAESTRO_LOG_ROTATE_HPP
#define MAESTRO_LOG_ROTATE_HPP

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdio>
#include <cstdarg>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

namespace maestro {

class RotatingLogger {
public:
    static RotatingLogger& instance() {
        static RotatingLogger inst;
        return inst;
    }

    /* Open or reopen the log file. max_bytes controls when to rotate.
       backups is the number of historical files to keep. */
    void configure(const std::string& path, uint64_t max_bytes = 64ull * 1024 * 1024,
                   int backups = 5) {
        std::lock_guard<std::mutex> lk(mtx_);
        close_file_();
        path_       = path;
        max_bytes_  = max_bytes;
        backups_    = backups;
        if (!path_.empty()) {
            file_ = std::fopen(path_.c_str(), "ab");
            if (file_) {
                // figure out current size
                std::fseek(file_, 0, SEEK_END);
                current_bytes_ = (uint64_t)std::ftell(file_);
            }
        }
    }

    void log(const char* level, const char* fmt, va_list ap) {
        char body[4096];
        int n = std::vsnprintf(body, sizeof(body), fmt, ap);
        if (n < 0) return;
        if (n >= (int)sizeof(body)) n = (int)sizeof(body) - 1;

        SYSTEMTIME st; GetLocalTime(&st);
        char prefix[64];
        int pn = std::snprintf(prefix, sizeof(prefix),
                               "[%02d:%02d:%02d.%03d %-5s] ",
                               st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, level);
        if (pn < 0) pn = 0;

        std::lock_guard<std::mutex> lk(mtx_);
        std::fwrite(prefix, 1, (size_t)pn, stderr);
        std::fwrite(body,   1, (size_t)n,  stderr);
        std::fputc('\n', stderr);
        std::fflush(stderr);

        if (file_) {
            std::fwrite(prefix, 1, (size_t)pn, file_);
            std::fwrite(body,   1, (size_t)n,  file_);
            std::fputc('\n', file_);
            std::fflush(file_);
            current_bytes_ += (uint64_t)pn + (uint64_t)n + 1u;
            if (max_bytes_ > 0 && current_bytes_ >= max_bytes_) {
                rotate_();
            }
        }
    }

    void shutdown() {
        std::lock_guard<std::mutex> lk(mtx_);
        close_file_();
    }

private:
    RotatingLogger()  = default;
    ~RotatingLogger() { close_file_(); }

    void close_file_() {
        if (file_) { std::fclose(file_); file_ = nullptr; current_bytes_ = 0; }
    }

    void rotate_() {
        if (!file_) return;
        std::fclose(file_); file_ = nullptr;
        // Move .log.(N-1) -> .log.N, etc.
        for (int i = backups_; i >= 1; --i) {
            std::string src = path_ + "." + std::to_string(i - 1);
            std::string dst = path_ + "." + std::to_string(i);
            if (i - 1 == 0) src = path_;
            // remove dst if exists
            std::remove(dst.c_str());
            std::rename(src.c_str(), dst.c_str());
        }
        file_ = std::fopen(path_.c_str(), "wb");
        current_bytes_ = 0;
    }

    std::mutex     mtx_;
    std::FILE*     file_          = nullptr;
    std::string    path_;
    uint64_t       max_bytes_     = 0;
    uint64_t       current_bytes_ = 0;
    int            backups_       = 5;
};

inline void log_line(const char* level, const char* fmt, ...) {
    va_list ap; va_start(ap, fmt);
    RotatingLogger::instance().log(level, fmt, ap);
    va_end(ap);
}

} // namespace maestro

#define LOG_INFO(...)  ::maestro::log_line("INFO",  __VA_ARGS__)
#define LOG_WARN(...)  ::maestro::log_line("WARN",  __VA_ARGS__)
#define LOG_ERROR(...) ::maestro::log_line("ERROR", __VA_ARGS__)
#define LOG_DEBUG(...) ::maestro::log_line("DEBUG", __VA_ARGS__)

#endif // MAESTRO_LOG_ROTATE_HPP
