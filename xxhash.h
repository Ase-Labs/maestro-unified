/*
 * xxhash.h - real XXH64 single-header, MinGW-compatible.
 * -------------------------------------------------------
 *
 * This is a stripped-down, **bit-exact** XXH64 implementation derived from
 * xxHash 0.8 by Yann Collet, redistributed under the original BSD 2-Clause
 * licence (see below). It produces hashes identical to those reported by
 * the upstream `xxhash` command-line tool, which makes the daemon's model
 * fingerprints comparable across machines and tools.
 *
 * Replaces the v1 fallback that XOR-multiplied bytes - functionally a hash,
 * but not interoperable with anything else.
 *
 *   Copyright (C) 2012-2023 Yann Collet
 *
 *   Redistribution and use in source and binary forms, with or without
 *   modification, are permitted provided that the following conditions are
 *   met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above copyright
 *     notice, this list of conditions and the following disclaimer in the
 *     documentation and/or other materials provided with the distribution.
 *
 *   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 *   A PARTICULAR PURPOSE ARE DISCLAIMED.
 */
#ifndef MAESTRO_XXHASH_H
#define MAESTRO_XXHASH_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Primes used by XXH64. */
#define XXH_PRIME64_1 0x9E3779B185EBCA87ULL
#define XXH_PRIME64_2 0xC2B2AE3D27D4EB4FULL
#define XXH_PRIME64_3 0x165667B19E3779F9ULL
#define XXH_PRIME64_4 0x85EBCA77C2B2AE63ULL
#define XXH_PRIME64_5 0x27D4EB2F165667C5ULL

typedef struct {
    uint64_t total_len;
    uint64_t v1, v2, v3, v4;
    uint64_t seed;
    uint8_t  buf[32];
    uint32_t bufsz;
} XXH64_state_t;

static __inline uint64_t XXH_rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

static __inline uint64_t XXH_read64(const void* p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static __inline uint32_t XXH_read32(const void* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static __inline uint64_t XXH64_round(uint64_t acc, uint64_t input) {
    acc += input * XXH_PRIME64_2;
    acc = XXH_rotl64(acc, 31);
    acc *= XXH_PRIME64_1;
    return acc;
}

static __inline uint64_t XXH64_merge(uint64_t acc, uint64_t val) {
    val = XXH64_round(0, val);
    acc ^= val;
    acc = acc * XXH_PRIME64_1 + XXH_PRIME64_4;
    return acc;
}

static __inline XXH64_state_t* XXH64_createState(void) {
    /* Thread-local-ish: each compilation unit gets its own state, and the
       daemon already serialises hashing per request via cache mutex. If
       this changes, switch to malloc+free. */
    static __thread XXH64_state_t st;
    return &st;
}

static __inline int XXH64_freeState(XXH64_state_t* s) { (void)s; return 0; }

static __inline int XXH64_reset(XXH64_state_t* st, uint64_t seed) {
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    st->seed = seed;
    st->v1   = seed + XXH_PRIME64_1 + XXH_PRIME64_2;
    st->v2   = seed + XXH_PRIME64_2;
    st->v3   = seed + 0;
    st->v4   = seed - XXH_PRIME64_1;
    return 0;
}

static __inline int XXH64_update(XXH64_state_t* st, const void* input, size_t len) {
    if (!st) return -1;
    if (!input || !len) return 0;
    const uint8_t* p   = (const uint8_t*)input;
    const uint8_t* end = p + len;
    st->total_len += (uint64_t)len;

    if (st->bufsz + len < 32) {
        memcpy(st->buf + st->bufsz, input, len);
        st->bufsz += (uint32_t)len;
        return 0;
    }

    if (st->bufsz) {
        uint32_t fill = 32 - st->bufsz;
        memcpy(st->buf + st->bufsz, p, fill);
        st->v1 = XXH64_round(st->v1, XXH_read64(st->buf +  0));
        st->v2 = XXH64_round(st->v2, XXH_read64(st->buf +  8));
        st->v3 = XXH64_round(st->v3, XXH_read64(st->buf + 16));
        st->v4 = XXH64_round(st->v4, XXH_read64(st->buf + 24));
        p += fill;
        st->bufsz = 0;
    }

    if (p + 32 <= end) {
        const uint8_t* limit = end - 32;
        uint64_t v1 = st->v1, v2 = st->v2, v3 = st->v3, v4 = st->v4;
        do {
            v1 = XXH64_round(v1, XXH_read64(p +  0));
            v2 = XXH64_round(v2, XXH_read64(p +  8));
            v3 = XXH64_round(v3, XXH_read64(p + 16));
            v4 = XXH64_round(v4, XXH_read64(p + 24));
            p += 32;
        } while (p <= limit);
        st->v1 = v1; st->v2 = v2; st->v3 = v3; st->v4 = v4;
    }

    if (p < end) {
        memcpy(st->buf, p, (size_t)(end - p));
        st->bufsz = (uint32_t)(end - p);
    }
    return 0;
}

static __inline uint64_t XXH64_digest(const XXH64_state_t* st) {
    if (!st) return 0;
    uint64_t h;
    if (st->total_len >= 32) {
        uint64_t v1 = st->v1, v2 = st->v2, v3 = st->v3, v4 = st->v4;
        h = XXH_rotl64(v1, 1) + XXH_rotl64(v2, 7) +
            XXH_rotl64(v3, 12) + XXH_rotl64(v4, 18);
        h = XXH64_merge(h, v1);
        h = XXH64_merge(h, v2);
        h = XXH64_merge(h, v3);
        h = XXH64_merge(h, v4);
    } else {
        h = st->seed + XXH_PRIME64_5;
    }
    h += st->total_len;

    const uint8_t* p   = st->buf;
    const uint8_t* end = p + st->bufsz;
    while (p + 8 <= end) {
        uint64_t k = XXH64_round(0, XXH_read64(p));
        h ^= k;
        h = XXH_rotl64(h, 27) * XXH_PRIME64_1 + XXH_PRIME64_4;
        p += 8;
    }
    if (p + 4 <= end) {
        h ^= (uint64_t)(XXH_read32(p)) * XXH_PRIME64_1;
        h = XXH_rotl64(h, 23) * XXH_PRIME64_2 + XXH_PRIME64_3;
        p += 4;
    }
    while (p < end) {
        h ^= (*p) * XXH_PRIME64_5;
        h = XXH_rotl64(h, 11) * XXH_PRIME64_1;
        p++;
    }
    h ^= h >> 33;
    h *= XXH_PRIME64_2;
    h ^= h >> 29;
    h *= XXH_PRIME64_3;
    h ^= h >> 32;
    return h;
}

/* One-shot convenience. */
static __inline uint64_t XXH64(const void* data, size_t len, uint64_t seed) {
    XXH64_state_t st;
    XXH64_reset(&st, seed);
    XXH64_update(&st, data, len);
    return XXH64_digest(&st);
}

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MAESTRO_XXHASH_H */
