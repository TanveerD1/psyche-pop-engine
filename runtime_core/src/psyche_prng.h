#ifndef PSYCHE_PRNG_H
#define PSYCHE_PRNG_H

/*
 * Deterministic Xoshiro256** PRNG with SplitMix64 seeding and paired
 * Box-Muller Gaussian sampling. Pure C99, zero global state, zero allocations.
 */

#include <math.h>
#include <stdint.h>

typedef struct PsycheRng {
    uint64_t s[4];
    float    gauss_spare;
    int      has_spare;
} PsycheRng;

static uint64_t psyche_rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t psyche_splitmix64(uint64_t* state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static void psyche_rng_seed(PsycheRng* rng, uint64_t seed) {
    uint64_t sm = seed ^ UINT64_C(0xA5A5A5A55A5A5A5A);
    rng->s[0] = psyche_splitmix64(&sm);
    rng->s[1] = psyche_splitmix64(&sm);
    rng->s[2] = psyche_splitmix64(&sm);
    rng->s[3] = psyche_splitmix64(&sm);
    rng->gauss_spare = 0.0f;
    rng->has_spare = 0;
}

static uint64_t psyche_rng_next_u64(PsycheRng* rng) {
    const uint64_t result = psyche_rotl64(rng->s[1] * 5u, 7) * 9u;
    const uint64_t t = rng->s[1] << 17;

    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];

    rng->s[2] ^= t;
    rng->s[3] = psyche_rotl64(rng->s[3], 45);
    return result;
}

/* Uniform float in [0, 1). */
static float psyche_rng_uniform(PsycheRng* rng) {
    const uint32_t top24 = (uint32_t)(psyche_rng_next_u64(rng) >> 40);
    return (float)top24 * (1.0f / 16777216.0f);
}

/* Standard normal N(0, 1) via paired Box-Muller transform. */
static float psyche_rng_normal(PsycheRng* rng) {
    if (rng->has_spare) {
        rng->has_spare = 0;
        return rng->gauss_spare;
    }
    float u1 = psyche_rng_uniform(rng);
    float u2 = psyche_rng_uniform(rng);
    if (u1 < 1.17549435e-38f) {
        u1 = 1.17549435e-38f;
    }
    const float mag = sqrtf(-2.0f * logf(u1));
    const float angle = 6.28318530718f * u2;
    rng->gauss_spare = mag * sinf(angle);
    rng->has_spare = 1;
    return mag * cosf(angle);
}

/* Marsaglia-Tsang Gamma sampler for shape alpha >= 1.0, rate = 1.0. */
static float psyche_rng_gamma_ge1(PsycheRng* rng, float alpha) {
    const float d = alpha - (1.0f / 3.0f);
    const float c = 1.0f / sqrtf(9.0f * d);
    for (int iter = 0; iter < 32; ++iter) {
        float x = psyche_rng_normal(rng);
        float v = 1.0f + c * x;
        if (v <= 0.0f) {
            continue;
        }
        v = v * v * v;
        float u = psyche_rng_uniform(rng);
        if (u < 1.0f - 0.0331f * (x * x) * (x * x)) {
            return d * v;
        }
        if (u < 1.17549435e-38f) {
            u = 1.17549435e-38f;
        }
        if (logf(u) < 0.5f * x * x + d * (1.0f - v + logf(v))) {
            return d * v;
        }
    }
    return alpha;
}

/* Gamma(alpha, 1) sampler for any alpha > 0 via Marsaglia-Tsang + boost. */
static float psyche_rng_gamma(PsycheRng* rng, float alpha) {
    if (alpha < 1e-4f) {
        alpha = 1e-4f;
    }
    if (alpha >= 1.0f) {
        return psyche_rng_gamma_ge1(rng, alpha);
    }
    const float g = psyche_rng_gamma_ge1(rng, alpha + 1.0f);
    float u = psyche_rng_uniform(rng);
    if (u < 1e-7f) {
        u = 1e-7f;
    }
    return g * powf(u, 1.0f / alpha);
}

/* Draws a 4-channel Dirichlet(alpha) sample in O(1) with zero heap allocations. */
static void psyche_rng_dirichlet4(PsycheRng* rng, const float alpha[4], float out_p[4]) {
    const float g0 = psyche_rng_gamma(rng, alpha[0]);
    const float g1 = psyche_rng_gamma(rng, alpha[1]);
    const float g2 = psyche_rng_gamma(rng, alpha[2]);
    const float g3 = psyche_rng_gamma(rng, alpha[3]);
    const float sum = g0 + g1 + g2 + g3;
    if (sum > 1e-12f) {
        const float inv = 1.0f / sum;
        out_p[0] = g0 * inv;
        out_p[1] = g1 * inv;
        out_p[2] = g2 * inv;
        out_p[3] = g3 * inv;
    } else {
        out_p[0] = 0.25f;
        out_p[1] = 0.25f;
        out_p[2] = 0.25f;
        out_p[3] = 0.25f;
    }
}

#endif /* PSYCHE_PRNG_H */
