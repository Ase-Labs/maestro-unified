/*
 * tcp_server.hpp - optional TCP listener that speaks the same wire
 * protocol as the named pipe.
 *
 * Goal: let two machines pool resources. The Workstation can offload
 * MatMul jobs to the Server (more CPU cores, OpenBLAS-tuned) without
 * extra orchestration. The protocol is the same; only the transport
 * changes.
 *
 * Authentication: every connection must complete a 32-byte challenge/
 * response handshake before any request is honoured. The server picks
 * a random nonce, sends it, and expects HMAC-SHA256(nonce, pre_shared_key)
 * back. BCrypt (Windows native) supplies both random bytes and HMAC -
 * no OpenSSL dependency. The key never travels over the wire.
 *
 * If no auth_token is configured, the listener refuses to start. We do
 * NOT want a network endpoint accidentally bound on a wide-open socket
 * during a "quick test".
 */
#ifndef MAESTRO_TCP_SERVER_HPP
#define MAESTRO_TCP_SERVER_HPP

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <bcrypt.h>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "log_rotate.hpp"
#include "thread_pool.hpp"

#pragma comment(lib, "Ws2_32.lib")
#pragma comment(lib, "Bcrypt.lib")

namespace maestro {

inline bool hmac_sha256(const uint8_t* key, size_t key_len,
                        const uint8_t* msg, size_t msg_len,
                        uint8_t out[32]) {
    BCRYPT_ALG_HANDLE  hAlg  = NULL;
    BCRYPT_HASH_HANDLE hHash = NULL;
    NTSTATUS s;
    bool ok = false;
    s = BCryptOpenAlgorithmProvider(&hAlg, BCRYPT_SHA256_ALGORITHM, NULL,
                                    BCRYPT_ALG_HANDLE_HMAC_FLAG);
    if (s != 0) return false;
    s = BCryptCreateHash(hAlg, &hHash, NULL, 0, (PUCHAR)key, (ULONG)key_len, 0);
    if (s != 0) { BCryptCloseAlgorithmProvider(hAlg, 0); return false; }
    s = BCryptHashData(hHash, (PUCHAR)msg, (ULONG)msg_len, 0);
    if (s != 0) goto done;
    s = BCryptFinishHash(hHash, (PUCHAR)out, 32, 0);
    if (s != 0) goto done;
    ok = true;
done:
    BCryptDestroyHash(hHash);
    BCryptCloseAlgorithmProvider(hAlg, 0);
    return ok;
}

inline bool random_bytes(uint8_t* out, size_t n) {
    NTSTATUS s = BCryptGenRandom(NULL, (PUCHAR)out, (ULONG)n,
                                 BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    return s == 0;
}

class TcpListener {
public:
    TcpListener() = default;
    ~TcpListener() { stop(); }

    /* Each accepted socket triggers `handler(SOCKET)` on the supplied
       thread pool. The handler is responsible for closing the socket. */
    bool start(const std::string& bind_addr, uint16_t port,
               const std::string& auth_token,
               ThreadPool& pool,
               std::function<void(SOCKET)> handler) {
        if (auth_token.empty()) {
            LOG_ERROR("TCP listener refused to start: --auth-token required");
            return false;
        }
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            LOG_ERROR("WSAStartup failed");
            return false;
        }
        listen_ = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listen_ == INVALID_SOCKET) {
            LOG_ERROR("socket() failed: %d", WSAGetLastError());
            return false;
        }
        BOOL yes = TRUE;
        setsockopt(listen_, SOL_SOCKET, SO_REUSEADDR,
                   (const char*)&yes, sizeof(yes));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        if (inet_pton(AF_INET, bind_addr.c_str(), &addr.sin_addr) != 1) {
            LOG_ERROR("invalid bind address: %s", bind_addr.c_str());
            closesocket(listen_); listen_ = INVALID_SOCKET; return false;
        }
        if (bind(listen_, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
            LOG_ERROR("bind(%s:%u) failed: %d", bind_addr.c_str(),
                      (unsigned)port, WSAGetLastError());
            closesocket(listen_); listen_ = INVALID_SOCKET; return false;
        }
        if (listen(listen_, SOMAXCONN) == SOCKET_ERROR) {
            LOG_ERROR("listen() failed: %d", WSAGetLastError());
            closesocket(listen_); listen_ = INVALID_SOCKET; return false;
        }
        auth_token_ = auth_token;
        handler_    = std::move(handler);
        pool_       = &pool;
        running_.store(true);
        accept_thread_ = std::thread([this] { accept_loop_(); });
        LOG_INFO("TCP listener on %s:%u (auth required)",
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
        if (accept_thread_.joinable()) accept_thread_.join();
        WSACleanup();
    }

    /* Handshake helper that the connection worker calls. Returns true if
       the client proved knowledge of the shared key. */
    bool authenticate(SOCKET s) {
        uint8_t nonce[32];
        if (!random_bytes(nonce, 32)) return false;
        if (send(s, (const char*)nonce, 32, 0) != 32) return false;
        uint8_t expected[32];
        if (!hmac_sha256((const uint8_t*)auth_token_.data(), auth_token_.size(),
                         nonce, 32, expected)) return false;
        uint8_t got[32];
        size_t off = 0;
        while (off < 32) {
            int r = recv(s, (char*)got + off, (int)(32 - off), 0);
            if (r <= 0) return false;
            off += (size_t)r;
        }
        // constant-time compare
        uint8_t diff = 0;
        for (int i = 0; i < 32; ++i) diff |= expected[i] ^ got[i];
        uint8_t ack = (diff == 0) ? 1 : 0;
        send(s, (const char*)&ack, 1, 0);
        return ack == 1;
    }

private:
    void accept_loop_() {
        while (running_.load()) {
            sockaddr_in client{}; int clen = sizeof(client);
            SOCKET s = accept(listen_, (sockaddr*)&client, &clen);
            if (s == INVALID_SOCKET) {
                if (!running_.load()) break;
                LOG_WARN("accept failed: %d", WSAGetLastError());
                continue;
            }
            // log the remote endpoint
            char ip[INET_ADDRSTRLEN];
            inet_ntop(AF_INET, &client.sin_addr, ip, sizeof(ip));
            LOG_INFO("TCP connection from %s:%u", ip, (unsigned)ntohs(client.sin_port));
            pool_->enqueue([this, s] {
                if (!authenticate(s)) {
                    LOG_WARN("TCP auth failed - dropping connection");
                    closesocket(s);
                    return;
                }
                handler_(s);
            });
        }
    }

    SOCKET                       listen_  = INVALID_SOCKET;
    std::atomic<bool>            running_{false};
    std::thread                  accept_thread_;
    std::string                  auth_token_;
    std::function<void(SOCKET)>  handler_;
    ThreadPool*                  pool_    = nullptr;
};

/* Blocking send/recv helpers, matching unified_write_full / unified_read_full
   so the same protocol code can run over both transports. */
inline bool tcp_write_full(SOCKET s, const void* buf, size_t len) {
    const char* p = (const char*)buf; size_t off = 0;
    while (off < len) {
        int w = send(s, p + off, (int)(len - off), 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}
inline bool tcp_read_full(SOCKET s, void* buf, size_t len) {
    char* p = (char*)buf; size_t off = 0;
    while (off < len) {
        int r = recv(s, p + off, (int)(len - off), 0);
        if (r <= 0) return false;
        off += (size_t)r;
    }
    return true;
}

} // namespace maestro

#endif // MAESTRO_TCP_SERVER_HPP
