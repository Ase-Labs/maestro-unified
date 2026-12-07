/*
 * http_metrics.hpp - tiny HTTP/1.1 server for /metrics and /health.
 *
 * Read-only, single-purpose. Implements just enough HTTP to satisfy
 * Prometheus scrapes and basic curl checks. No external dependency -
 * sits on the same Winsock that tcp_server.hpp brings in.
 *
 * Exports the daemon's runtime counters in Prometheus text format:
 *
 *   maestro_ram_models 4
 *   maestro_ram_bytes 9.32e+09
 *   maestro_cpu_cache_entries 17
 *   maestro_cpu_cache_bytes 1.20e+08
 *   maestro_cpu_hits_total 12345
 *   maestro_cpu_misses_total 678
 *   maestro_cpu_evicts_total 23
 *   maestro_gpu_alive 1
 *   maestro_gpu_restarts_total 0
 *   maestro_tensor_cache_entries 312
 *   maestro_tensor_cache_bytes 2.1e+09
 *   maestro_uptime_seconds 14403
 *
 * /health returns 200 OK with body "ok" if the daemon is alive.
 *
 * Intentionally bound to 127.0.0.1 by default. The user can opt into
 * 0.0.0.0 in the config but is warned in the log.
 */
#ifndef MAESTRO_HTTP_METRICS_HPP
#define MAESTRO_HTTP_METRICS_HPP

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <atomic>

#include "log_rotate.hpp"

namespace maestro {

class HttpMetricsServer {
public:
    HttpMetricsServer() = default;
    ~HttpMetricsServer() { stop(); }

    /* `metrics_producer()` should return a Prometheus-formatted body. */
    bool start(const std::string& bind_addr, uint16_t port,
               std::function<std::string()> metrics_producer,
               std::function<bool()>        health_check) {
        listen_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listen_ == INVALID_SOCKET) {
            LOG_ERROR("http: socket() failed: %d", WSAGetLastError());
            return false;
        }
        BOOL yes = TRUE;
        setsockopt(listen_, SOL_SOCKET, SO_REUSEADDR,
                   (const char*)&yes, sizeof(yes));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        inet_pton(AF_INET, bind_addr.c_str(), &addr.sin_addr);
        if (bind(listen_, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
            LOG_ERROR("http: bind(%s:%u) failed: %d", bind_addr.c_str(),
                      (unsigned)port, WSAGetLastError());
            closesocket(listen_); listen_ = INVALID_SOCKET; return false;
        }
        if (listen(listen_, 16) == SOCKET_ERROR) {
            LOG_ERROR("http: listen() failed: %d", WSAGetLastError());
            closesocket(listen_); listen_ = INVALID_SOCKET; return false;
        }
        producer_ = std::move(metrics_producer);
        health_   = std::move(health_check);
        running_.store(true);
        thread_   = std::thread([this] { loop_(); });
        if (bind_addr != "127.0.0.1") {
            LOG_WARN("http: metrics bound on %s (publicly reachable)",
                     bind_addr.c_str());
        }
        LOG_INFO("HTTP metrics on http://%s:%u/metrics",
                 bind_addr.c_str(), (unsigned)port);
        return true;
    }

    void stop() {
        if (!running_.exchange(false)) return;
        if (listen_ != INVALID_SOCKET) {
            shutdown(listen_, SD_BOTH);
            closesocket(listen_);
            listen_ = INVALID_SOCKET;
        }
        if (thread_.joinable()) thread_.join();
    }

private:
    void loop_() {
        while (running_.load()) {
            sockaddr_in cli{}; int clen = sizeof(cli);
            SOCKET s = accept(listen_, (sockaddr*)&cli, &clen);
            if (s == INVALID_SOCKET) {
                if (!running_.load()) break;
                continue;
            }
            handle_client_(s);
            closesocket(s);
        }
    }

    void handle_client_(SOCKET s) {
        char buf[2048]; int total = 0;
        // read until we have CRLF CRLF or the buffer is full
        while (total < (int)sizeof(buf) - 1) {
            int r = recv(s, buf + total, (int)sizeof(buf) - 1 - total, 0);
            if (r <= 0) return;
            total += r;
            buf[total] = 0;
            if (strstr(buf, "\r\n\r\n")) break;
        }
        std::string req(buf, total);
        // very lax parsing: just the path
        std::string path = "/";
        size_t sp1 = req.find(' ');
        if (sp1 != std::string::npos) {
            size_t sp2 = req.find(' ', sp1 + 1);
            if (sp2 != std::string::npos) path = req.substr(sp1 + 1, sp2 - sp1 - 1);
        }
        if (path == "/health" || path == "/healthz") {
            bool ok = health_ ? health_() : true;
            std::string body = ok ? "ok\n" : "down\n";
            const char* status = ok ? "200 OK" : "503 Service Unavailable";
            char hdr[256];
            int n = std::snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 %s\r\nContent-Type: text/plain; charset=utf-8\r\n"
                "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                status, body.size());
            send(s, hdr,           n,             0);
            send(s, body.c_str(),  (int)body.size(), 0);
        } else if (path == "/metrics") {
            std::string body = producer_ ? producer_() : "";
            char hdr[256];
            int n = std::snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\n"
                "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                body.size());
            send(s, hdr,           n,             0);
            send(s, body.c_str(),  (int)body.size(), 0);
        } else {
            const char* msg =
                "HTTP/1.1 404 Not Found\r\nContent-Length: 17\r\n"
                "Connection: close\r\n\r\nendpoint missing\n";
            send(s, msg, (int)strlen(msg), 0);
        }
    }

    SOCKET                          listen_ = INVALID_SOCKET;
    std::atomic<bool>               running_{false};
    std::thread                     thread_;
    std::function<std::string()>    producer_;
    std::function<bool()>           health_;
};

} // namespace maestro

#endif // MAESTRO_HTTP_METRICS_HPP
