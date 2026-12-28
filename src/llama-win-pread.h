#pragma once

// MSVC stand-ins for the POSIX positional-read API used by the MoE expert streaming code.
// Include this after all other headers: it redefines off_t as a 64-bit type for the including file.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <BaseTsd.h>
#include <cstddef>
#include <cstdint>

typedef SSIZE_T ssize_t;

struct iovec {
    void * iov_base;
    size_t iov_len;
};

// thread-safe positional read: an OVERLAPPED offset does not move a shared file pointer
static inline ssize_t pread(int fd, void * buf, size_t n, int64_t off) {
    HANDLE h = (HANDLE) _get_osfhandle(fd);
    if (h == INVALID_HANDLE_VALUE) {
        return -1;
    }
    OVERLAPPED ov = {};
    ov.Offset     = (DWORD) ((uint64_t) off & 0xFFFFFFFFull);
    ov.OffsetHigh = (DWORD) ((uint64_t) off >> 32);
    const DWORD want = n > 0x40000000u ? 0x40000000u : (DWORD) n;
    DWORD got = 0;
    if (!ReadFile(h, buf, want, &got, &ov)) {
        return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
    }
    return (ssize_t) got;
}

#define off_t int64_t
#endif
