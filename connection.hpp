/*
 * connection.hpp - unified read/write over named pipe or TCP socket.
 *
 * The Maestro wire protocol is identical on both transports; the daemon
 * just needs an abstraction so the same per-request handler can run on
 * either. Worker uses Connection::read_full / write_full.
 */
#ifndef MAESTRO_CONNECTION_HPP
#define MAESTRO_CONNECTION_HPP

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <cstddef>
#include <cstdint>

namespace maestro {

class Connection {
public:
    enum class Kind { Pipe, Tcp };

    static Connection from_pipe(HANDLE h) { return Connection(Kind::Pipe, h, INVALID_SOCKET); }
    static Connection from_tcp(SOCKET s)  { return Connection(Kind::Tcp,  NULL, s); }

    bool read_full(void* buf, size_t len) const {
        char* p = (char*)buf; size_t off = 0;
        while (off < len) {
            if (kind_ == Kind::Pipe) {
                DWORD r = 0;
                if (!ReadFile(h_, p + off, (DWORD)(len - off), &r, NULL) || r == 0) return false;
                off += r;
            } else {
                int r = recv(s_, p + off, (int)(len - off), 0);
                if (r <= 0) return false;
                off += (size_t)r;
            }
        }
        return true;
    }

    bool write_full(const void* buf, size_t len) const {
        const char* p = (const char*)buf; size_t off = 0;
        while (off < len) {
            if (kind_ == Kind::Pipe) {
                DWORD w = 0;
                if (!WriteFile(h_, p + off, (DWORD)(len - off), &w, NULL) || w == 0) return false;
                off += w;
            } else {
                int w = send(s_, p + off, (int)(len - off), 0);
                if (w <= 0) return false;
                off += (size_t)w;
            }
        }
        return true;
    }

    Kind   kind()       const { return kind_;   }
    HANDLE pipe()       const { return h_;      }
    SOCKET socket()     const { return s_;      }
    bool   is_pipe()    const { return kind_ == Kind::Pipe; }
    bool   is_tcp()     const { return kind_ == Kind::Tcp; }

    void close() {
        if (kind_ == Kind::Pipe && h_ && h_ != INVALID_HANDLE_VALUE) {
            FlushFileBuffers(h_); DisconnectNamedPipe(h_); CloseHandle(h_);
            h_ = NULL;
        } else if (kind_ == Kind::Tcp && s_ != INVALID_SOCKET) {
            shutdown(s_, SD_BOTH);
            closesocket(s_);
            s_ = INVALID_SOCKET;
        }
    }

private:
    Connection(Kind k, HANDLE h, SOCKET s) : kind_(k), h_(h), s_(s) {}
    Kind   kind_;
    HANDLE h_;
    SOCKET s_;
};

} // namespace maestro

#endif // MAESTRO_CONNECTION_HPP
