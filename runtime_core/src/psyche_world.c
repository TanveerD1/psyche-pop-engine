/*
 * psyche-pop-engine C99 runtime kernel.
 *
 * 64-byte aligned Structure-of-Arrays (SoA) world simulation with:
 *   - Zero heap allocations inside psyche_world_step / inject_event / spawn.
 *   - Deterministic Xoshiro256** PRNG.
 *   - Multi-rate internal scheduler: Fast (10 Hz), Medium (1 Hz), Slow (0.1 Hz).
 *   - O(1) stamp-tagged fixed-grid spatial hash for linear-time Hawkes contagion.
 *   - Multivariate OU + Jump Diffusion, IO-HMM regimes, and Bayesian ToM.
 *
 * Author: Tanveer (GitHub: TanveerD1)
 * License: MIT
 */

#include "psyche_internal.h"
#include "psyche_prng.h"
#include "psyche_spatial.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #define WIN32_LEAN_AND_MEAN
  #include <windows.h>
  static double psyche_now_ms(void) {
      static LARGE_INTEGER freq = {0};
      LARGE_INTEGER now;
      if (freq.QuadPart == 0) {
          QueryPerformanceFrequency(&freq);
      }
      QueryPerformanceCounter(&now);
      return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
  }
#else
  #if !defined(_POSIX_C_SOURCE)
    #define _POSIX_C_SOURCE 199309L
  #endif
  #include <time.h>
  static double psyche_now_ms(void) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
  }
#endif

#define PSYCHE_EVENT_QUEUE_CAP 256u
#define PSYCHE_FAST_DT         0.1f
#define PSYCHE_MED_DT          1.0f
#define PSYCHE_SLOW_DT         10.0f
#define PSYCHE_TWO_PI_OVER_24  0.261799387799f
#define PSYCHE_GOSSIP_WEIGHT   0.12f  /* strict cap <= 0.15 */
#define PSYCHE_GOSSIP_SALIENCE 0.08f
#define PSYCHE_MAX_ALPHA_SUM   50.0f
#define PSYCHE_SNAP_EVENT_BYTES 20u

typedef struct PsycheQueuedEvent {
    uint8_t type;
    float   x;
    float   y;
    float   radius;
    float   intensity;
} PsycheQueuedEvent;

struct PsycheWorld {
    const PsycheParamPack* pack;
    PsycheRng              rng;
    PsycheSpatialGrid      grid;

    uint32_t max_npcs;
    uint32_t npc_count;
    size_t   allocated_bytes;
    uint8_t* arena_raw;

    /* 64-byte aligned SoA buffers (carved from arena_raw) */
    PsycheGossipCell* gossip_cells;
    float*   pos_x;
    float*   pos_y;
    float*   pleasure;
    float*   arousal;
    float*   dominance;
    float*   base_p;
    float*   base_a;
    float*   base_d;
    float*   eff_base_p;
    float*   eff_base_a;
    float*   eff_base_d;
    float*   inertia_p;
    float*   inertia_a;
    float*   inertia_d;
    float*   decay_p;      /* cached exp(-inertia_p * med_dt_hours) */
    float*   decay_a;
    float*   decay_d;
    float*   contagion_gamma;
    float*   trust_lr_eta;
    float*   hawkes_panic;
    float*   hawkes_outrage;
    float*   peak_arousal;
    float*   dwell_timer;
    float*   trust_alpha;  /* [4 * max_npcs] */
    float*   trust_prior;  /* [4 * max_npcs] */
    float*   traits;       /* [5 * max_npcs] */
    uint8_t* state;
    uint8_t* archetype;
    uint8_t* emergency_flag;

    /* Fixed event queue (zero allocation) */
    PsycheQueuedEvent event_queue[PSYCHE_EVENT_QUEUE_CAP];
    uint32_t          event_head;
    uint32_t          event_count;

    /* Runtime feature toggles (default enabled = 1) */
    int   thompson_sampling_enabled;
    int   gossip_enabled;

    /* Scheduler accumulators & configuration */
    float fast_acc;
    float med_acc;
    float slow_acc;
    float time_scale;
    float area_width;
    float area_height;
    float last_tod_hours;
    float circ_sin;
    float circ_cos;

    /* Cached scaled off-diagonal OU coupling (diagonal dominant) */
    float cached_theta_offdiag[9];

    /* Cached medium-step diffusion factor */
    float cached_sigma_L[9];
    float cached_med_dt_hours;
    float cached_sqrt_med_dt_hours;

    /* Telemetry */
    PsycheWorldStats stats;
};

static size_t align_up(size_t value, size_t alignment) {
    return (value + (alignment - 1u)) & ~(alignment - 1u);
}

static float clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static void clamp_trust_alpha(float alpha[4]) {
    float sum = 0.0f;
    for (uint32_t c = 0u; c < PSYCHE_TRUST_DIM; ++c) {
        if (alpha[c] < 0.20f) {
            alpha[c] = 0.20f;
        }
        sum += alpha[c];
    }
    if (sum > PSYCHE_MAX_ALPHA_SUM) {
        const float scale = PSYCHE_MAX_ALPHA_SUM / sum;
        for (uint32_t c = 0u; c < PSYCHE_TRUST_DIM; ++c) {
            alpha[c] *= scale;
        }
    }
}

/* Little-endian serialization helpers for "PSYS" world snapshots. */
static void snap_write_u32_le(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void snap_write_u64_le(uint8_t* p, uint64_t v) {
    snap_write_u32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    snap_write_u32_le(p + 4, (uint32_t)(v >> 32));
}

static void snap_write_f32_le(uint8_t* p, float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(float));
    snap_write_u32_le(p, u);
}

static uint32_t snap_read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static uint64_t snap_read_u64_le(const uint8_t* p) {
    uint64_t lo = (uint64_t)snap_read_u32_le(p);
    uint64_t hi = (uint64_t)snap_read_u32_le(p + 4);
    return lo | (hi << 32);
}

static float snap_read_f32_le(const uint8_t* p) {
    uint32_t u = snap_read_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static void snap_write_f32_array(uint8_t** cur, const float* src, size_t count) {
    uint8_t* p = *cur;
    for (size_t i = 0; i < count; ++i) {
        snap_write_f32_le(p + i * 4u, src[i]);
    }
    *cur = p + count * 4u;
}

static void snap_read_f32_array(const uint8_t** cur, float* dst, size_t count) {
    const uint8_t* p = *cur;
    for (size_t i = 0; i < count; ++i) {
        dst[i] = snap_read_f32_le(p + i * 4u);
    }
    *cur = p + count * 4u;
}

/* Smooth bounded tanh approximation in (-1, 1) with very low max error. */
static float fast_tanhf(float x) {
    if (x > 3.5f) return 0.9981779f;
    if (x < -3.5f) return -0.9981779f;
    const float x2 = x * x;
    return x * (27.0f + x2) / (27.0f + 9.0f * x2);
}

/* Fast standard normal inverse CDF (Acklam-style rational approx) for Copula mapping. */
static float std_normal_cdf(float z) {
    return 0.5f * (1.0f + erff(z * 0.7071067811865f));
}

static float sample_copula_marginal(const float* icdf_row, float u) {
    const float pos = clampf(u * (float)PSYCHE_COPULA_KNOTS - 0.5f, 0.0f, (float)(PSYCHE_COPULA_KNOTS - 1u));
    const uint32_t idx = (uint32_t)pos;
    const float frac = pos - (float)idx;
    if (idx + 1u >= PSYCHE_COPULA_KNOTS) {
        return icdf_row[PSYCHE_COPULA_KNOTS - 1u];
    }
    return icdf_row[idx] + frac * (icdf_row[idx + 1u] - icdf_row[idx]);
}

static void refresh_time_scale_cache(PsycheWorld* w) {
    const float dt_h = PSYCHE_MED_DT * w->time_scale;
    w->cached_med_dt_hours = dt_h;
    w->cached_sqrt_med_dt_hours = sqrtf(dt_h);
    const uint32_t n = w->npc_count;
    for (uint32_t i = 0u; i < n; ++i) {
        w->decay_p[i] = expf(-w->inertia_p[i] * dt_h);
        w->decay_a[i] = expf(-w->inertia_a[i] * dt_h);
        w->decay_d[i] = expf(-w->inertia_d[i] * dt_h);
    }
}

static void update_circadian_cache(PsycheWorld* w, float tod_hours) {
    float h = fmodf(tod_hours, 24.0f);
    if (h < 0.0f) h += 24.0f;
    w->last_tod_hours = h;
    const float angle = h * PSYCHE_TWO_PI_OVER_24;
    w->circ_sin = sinf(angle);
    w->circ_cos = cosf(angle);
}

static void* carve_aligned(uint8_t** cursor, size_t bytes) {
    uintptr_t addr = (uintptr_t)(*cursor);
    uintptr_t aligned = (addr + (PSYCHE_SOA_ALIGN - 1u)) & ~((uintptr_t)PSYCHE_SOA_ALIGN - 1u);
    *cursor = (uint8_t*)(aligned + bytes);
    return (void*)aligned;
}

PSYCHE_API PsycheWorld* psyche_world_create(
    uint32_t max_npcs,
    const PsycheParamPack* pack,
    uint64_t seed
) {
    if (max_npcs == 0u || pack == NULL) {
        return NULL;
    }

    PsycheWorld* w = (PsycheWorld*)calloc(1u, sizeof(PsycheWorld));
    if (w == NULL) {
        return NULL;
    }

    const uint32_t table_size = psyche_next_pow2_u32(max_npcs * 4u);
    const size_t n = (size_t)max_npcs;

    /* Compute exact single-arena byte requirement with 64-byte alignment padding. */
    size_t total = PSYCHE_SOA_ALIGN;
    total += align_up(n * sizeof(float), PSYCHE_SOA_ALIGN) * 23u; /* 23 scalar float arrays */
    total += align_up(n * PSYCHE_TRUST_DIM * sizeof(float), PSYCHE_SOA_ALIGN) * 2u; /* trust_alpha, trust_prior */
    total += align_up(n * PSYCHE_TRAIT_DIM * sizeof(float), PSYCHE_SOA_ALIGN);      /* traits */
    total += align_up(n * sizeof(uint8_t), PSYCHE_SOA_ALIGN) * 3u;                  /* state, arch, emergency */
    total += align_up((size_t)table_size * sizeof(PsycheSpatialCell), PSYCHE_SOA_ALIGN);
    total += align_up(n * sizeof(PsycheGossipCell), PSYCHE_SOA_ALIGN);
    total += align_up(n * sizeof(uint32_t), PSYCHE_SOA_ALIGN) * 2u;                 /* active_slots, npc_slots */

    w->arena_raw = (uint8_t*)calloc(1u, total);
    if (w->arena_raw == NULL) {
        free(w);
        return NULL;
    }

    uint8_t* cur = w->arena_raw;
    w->pos_x           = (float*)carve_aligned(&cur, n * sizeof(float));
    w->pos_y           = (float*)carve_aligned(&cur, n * sizeof(float));
    w->pleasure        = (float*)carve_aligned(&cur, n * sizeof(float));
    w->arousal         = (float*)carve_aligned(&cur, n * sizeof(float));
    w->dominance       = (float*)carve_aligned(&cur, n * sizeof(float));
    w->base_p          = (float*)carve_aligned(&cur, n * sizeof(float));
    w->base_a          = (float*)carve_aligned(&cur, n * sizeof(float));
    w->base_d          = (float*)carve_aligned(&cur, n * sizeof(float));
    w->eff_base_p      = (float*)carve_aligned(&cur, n * sizeof(float));
    w->eff_base_a      = (float*)carve_aligned(&cur, n * sizeof(float));
    w->eff_base_d      = (float*)carve_aligned(&cur, n * sizeof(float));
    w->inertia_p       = (float*)carve_aligned(&cur, n * sizeof(float));
    w->inertia_a       = (float*)carve_aligned(&cur, n * sizeof(float));
    w->inertia_d       = (float*)carve_aligned(&cur, n * sizeof(float));
    w->decay_p         = (float*)carve_aligned(&cur, n * sizeof(float));
    w->decay_a         = (float*)carve_aligned(&cur, n * sizeof(float));
    w->decay_d         = (float*)carve_aligned(&cur, n * sizeof(float));
    w->contagion_gamma = (float*)carve_aligned(&cur, n * sizeof(float));
    w->trust_lr_eta    = (float*)carve_aligned(&cur, n * sizeof(float));
    w->hawkes_panic    = (float*)carve_aligned(&cur, n * sizeof(float));
    w->hawkes_outrage  = (float*)carve_aligned(&cur, n * sizeof(float));
    w->peak_arousal    = (float*)carve_aligned(&cur, n * sizeof(float));
    w->dwell_timer     = (float*)carve_aligned(&cur, n * sizeof(float));
    w->trust_alpha     = (float*)carve_aligned(&cur, n * PSYCHE_TRUST_DIM * sizeof(float));
    w->trust_prior     = (float*)carve_aligned(&cur, n * PSYCHE_TRUST_DIM * sizeof(float));
    w->traits          = (float*)carve_aligned(&cur, n * PSYCHE_TRAIT_DIM * sizeof(float));
    w->state           = (uint8_t*)carve_aligned(&cur, n * sizeof(uint8_t));
    w->archetype       = (uint8_t*)carve_aligned(&cur, n * sizeof(uint8_t));
    w->emergency_flag  = (uint8_t*)carve_aligned(&cur, n * sizeof(uint8_t));

    w->grid.cells         = (PsycheSpatialCell*)carve_aligned(&cur, (size_t)table_size * sizeof(PsycheSpatialCell));
    w->gossip_cells       = (PsycheGossipCell*)carve_aligned(&cur, n * sizeof(PsycheGossipCell));
    w->grid.active_slots  = (uint32_t*)carve_aligned(&cur, n * sizeof(uint32_t));
    w->grid.npc_slots     = (uint32_t*)carve_aligned(&cur, n * sizeof(uint32_t));
    w->grid.table_size    = table_size;
    w->grid.table_mask    = table_size - 1u;
    w->grid.max_npcs      = max_npcs;
    w->grid.active_count  = 0u;
    w->grid.current_stamp = 1u;
    w->grid.inv_cell_size = 1.0f / pack->hawkes_radius;

    w->pack = pack;
    w->max_npcs = max_npcs;
    w->npc_count = 0u;
    w->allocated_bytes = sizeof(PsycheWorld) + total;
    w->time_scale = pack->ou_hours_per_sim_second;
    w->area_width = 100.0f;
    w->area_height = 100.0f;
    w->thompson_sampling_enabled = 1;
    w->gossip_enabled = 1;

    memcpy(w->cached_theta_offdiag, pack->trait_to_theta_offdiag, sizeof(w->cached_theta_offdiag));
    memcpy(w->cached_sigma_L, pack->ou_sigma_cholesky, sizeof(w->cached_sigma_L));

    psyche_rng_seed(&w->rng, seed);
    update_circadian_cache(w, 12.0f);
    refresh_time_scale_cache(w);

    w->stats.max_npcs = max_npcs;
    w->stats.allocated_bytes = w->allocated_bytes;
    return w;
}

PSYCHE_API void psyche_world_destroy(PsycheWorld* world) {
    if (world == NULL) {
        return;
    }
    free(world->arena_raw);
    free(world);
}

PSYCHE_API PsycheStatus psyche_world_reset(PsycheWorld* world, uint64_t seed) {
    if (world == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    world->npc_count = 0u;
    world->event_head = 0u;
    world->event_count = 0u;
    world->fast_acc = 0.0f;
    world->med_acc = 0.0f;
    world->slow_acc = 0.0f;
    world->grid.active_count = 0u;
    world->grid.current_stamp++;
    if (world->grid.current_stamp == 0u) {
        memset(world->grid.cells, 0, (size_t)world->grid.table_size * sizeof(PsycheSpatialCell));
        world->grid.current_stamp = 1u;
    }
    psyche_rng_seed(&world->rng, seed);
    world->thompson_sampling_enabled = 1;
    world->gossip_enabled = 1;
    memset(&world->stats, 0, sizeof(world->stats));
    world->stats.max_npcs = world->max_npcs;
    world->stats.allocated_bytes = world->allocated_bytes;
    return PSYCHE_OK;
}

PSYCHE_API PsycheStatus psyche_world_set_time_scale(
    PsycheWorld* world,
    float ou_hours_per_sim_second
) {
    if (world == NULL) return PSYCHE_ERR_NULL_ARG;
    if (!isfinite(ou_hours_per_sim_second) || ou_hours_per_sim_second <= 0.0f) {
        return PSYCHE_ERR_INVALID_ARG;
    }
    world->time_scale = ou_hours_per_sim_second;
    refresh_time_scale_cache(world);
    return PSYCHE_OK;
}

PSYCHE_API PsycheStatus psyche_world_set_bounds(
    PsycheWorld* world,
    float area_width,
    float area_height
) {
    if (world == NULL) return PSYCHE_ERR_NULL_ARG;
    if (!isfinite(area_width) || !isfinite(area_height) || area_width <= 0.0f || area_height <= 0.0f) {
        return PSYCHE_ERR_INVALID_ARG;
    }
    world->area_width = area_width;
    world->area_height = area_height;
    return PSYCHE_OK;
}

PSYCHE_API PsycheStatus psyche_world_set_thompson_sampling(
    PsycheWorld* world,
    int enabled
) {
    if (world == NULL) return PSYCHE_ERR_NULL_ARG;
    world->thompson_sampling_enabled = enabled ? 1 : 0;
    return PSYCHE_OK;
}

PSYCHE_API int psyche_world_get_thompson_sampling(const PsycheWorld* world) {
    return (world != NULL) ? world->thompson_sampling_enabled : 0;
}

PSYCHE_API PsycheStatus psyche_world_set_gossip_enabled(
    PsycheWorld* world,
    int enabled
) {
    if (world == NULL) return PSYCHE_ERR_NULL_ARG;
    world->gossip_enabled = enabled ? 1 : 0;
    return PSYCHE_OK;
}

PSYCHE_API int psyche_world_get_gossip_enabled(const PsycheWorld* world) {
    return (world != NULL) ? world->gossip_enabled : 0;
}

PSYCHE_API PsycheStatus psyche_world_spawn_population(
    PsycheWorld* world,
    uint32_t count,
    PsycheArchetype archetype,
    float area_width,
    float area_height
) {
    if (world == NULL) return PSYCHE_ERR_NULL_ARG;
    if ((uint32_t)archetype >= PSYCHE_ARCHETYPE_COUNT) return PSYCHE_ERR_INVALID_ARG;
    if (!isfinite(area_width) || !isfinite(area_height) || area_width <= 0.0f || area_height <= 0.0f) {
        return PSYCHE_ERR_INVALID_ARG;
    }
    if (world->npc_count + count > world->max_npcs) {
        return PSYCHE_ERR_CAPACITY_EXCEEDED;
    }

    const PsycheParamPack* p = world->pack;
    const float* arch_shift = &p->archetype_trait_shift[(uint32_t)archetype * PSYCHE_TRAIT_DIM];
    const float* arch_trust_shift = &p->archetype_trust_prior_shift[(uint32_t)archetype * PSYCHE_TRUST_DIM];
    const float dt_h = world->cached_med_dt_hours;
    const float c_sin = world->circ_sin;
    const float c_cos = world->circ_cos;

    world->area_width = area_width;
    world->area_height = area_height;

    for (uint32_t k = 0u; k < count; ++k) {
        const uint32_t i = world->npc_count++;

        /* Subsystem A: correlated Big Five traits via Cholesky + Gaussian Copula marginal map */
        float eps[PSYCHE_TRAIT_DIM];
        for (uint32_t j = 0u; j < PSYCHE_TRAIT_DIM; ++j) {
            eps[j] = psyche_rng_normal(&world->rng);
        }

        float z[PSYCHE_TRAIT_DIM];
        for (uint32_t r = 0u; r < PSYCHE_TRAIT_DIM; ++r) {
            float dot = 0.0f;
            for (uint32_t c = 0u; c <= r; ++c) {
                dot += p->pop_trait_cholesky[r * PSYCHE_TRAIT_DIM + c] * eps[c];
            }
            const float u = std_normal_cdf(dot);
            const float marg = sample_copula_marginal(&p->copula_icdf_table[r * PSYCHE_COPULA_KNOTS], u);
            z[r] = clampf(p->pop_trait_mean[r] + arch_shift[r] + marg, -3.5f, 3.5f);
            world->traits[i * PSYCHE_TRAIT_DIM + r] = z[r];
        }

        /* Baseline PAD mood in [-0.6, 0.6]^3 */
        float bp[PSYCHE_PAD_DIM];
        for (uint32_t d = 0u; d < PSYCHE_PAD_DIM; ++d) {
            float val = p->trait_to_base_pad_b[d];
            for (uint32_t j = 0u; j < PSYCHE_TRAIT_DIM; ++j) {
                val += p->trait_to_base_pad_W[d * PSYCHE_TRAIT_DIM + j] * z[j];
            }
            bp[d] = clampf(val, -0.6f, 0.6f);
        }
        world->base_p[i] = bp[0];
        world->base_a[i] = bp[1];
        world->base_d[i] = bp[2];

        const float ep = clampf(bp[0] + p->circadian_pad_weights[0] * c_sin + p->circadian_pad_weights[1] * c_cos, -0.75f, 0.75f);
        const float ea = clampf(bp[1] + p->circadian_pad_weights[2] * c_sin + p->circadian_pad_weights[3] * c_cos, -0.75f, 0.75f);
        const float ed = clampf(bp[2] + p->circadian_pad_weights[4] * c_sin + p->circadian_pad_weights[5] * c_cos, -0.75f, 0.75f);
        world->eff_base_p[i] = ep;
        world->eff_base_a[i] = ea;
        world->eff_base_d[i] = ed;

        world->pleasure[i]  = clampf(ep + 0.04f * psyche_rng_normal(&world->rng), -1.0f, 1.0f);
        world->arousal[i]   = clampf(ea + 0.04f * psyche_rng_normal(&world->rng), -1.0f, 1.0f);
        world->dominance[i] = clampf(ed + 0.04f * psyche_rng_normal(&world->rng), -1.0f, 1.0f);

        /* Emotional inertia / mean-reversion rate (positive diagonal dominance guaranteed) */
        float th[PSYCHE_PAD_DIM];
        for (uint32_t d = 0u; d < PSYCHE_PAD_DIM; ++d) {
            float log_th = p->trait_to_theta_diag_b[d];
            for (uint32_t j = 0u; j < PSYCHE_TRAIT_DIM; ++j) {
                log_th += p->trait_to_theta_diag_W[d * PSYCHE_TRAIT_DIM + j] * z[j];
            }
            th[d] = clampf(expf(clampf(log_th, -3.0f, 2.0f)), p->theta_diag_min, p->theta_diag_max);
        }
        world->inertia_p[i] = th[0];
        world->inertia_a[i] = th[1];
        world->inertia_d[i] = th[2];
        world->decay_p[i]   = expf(-th[0] * dt_h);
        world->decay_a[i]   = expf(-th[1] * dt_h);
        world->decay_d[i]   = expf(-th[2] * dt_h);

        /* Contagion susceptibility gamma_i > 0 */
        float log_g = p->trait_to_contagion_b;
        for (uint32_t j = 0u; j < PSYCHE_TRAIT_DIM; ++j) {
            log_g += p->trait_to_contagion_W[j] * z[j];
        }
        world->contagion_gamma[i] = clampf(expf(clampf(log_g, -2.0f, 1.5f)), 0.15f, 3.5f);

        /* Bayesian trust learning rate eta_i > 0 */
        float log_eta = p->trait_to_trust_lr_b;
        for (uint32_t j = 0u; j < PSYCHE_TRAIT_DIM; ++j) {
            log_eta += p->trait_to_trust_lr_W[j] * z[j];
        }
        world->trust_lr_eta[i] = clampf(expf(clampf(log_eta, -2.5f, 1.5f)), 0.08f, 3.0f);

        /* Trait- and archetype-conditioned Dirichlet prior alpha_{0,i} */
        for (uint32_t c = 0u; c < PSYCHE_TRUST_DIM; ++c) {
            float log_a = p->trait_to_trust_prior_b[c] + arch_trust_shift[c];
            for (uint32_t j = 0u; j < PSYCHE_TRAIT_DIM; ++j) {
                log_a += p->trait_to_trust_prior_W[c * PSYCHE_TRAIT_DIM + j] * z[j];
            }
            const float a0 = clampf(expf(clampf(log_a, -2.0f, 3.0f)), 0.25f, 12.0f);
            world->trust_prior[i * PSYCHE_TRUST_DIM + c] = a0;
            world->trust_alpha[i * PSYCHE_TRUST_DIM + c] = a0;
        }

        world->pos_x[i] = psyche_rng_uniform(&world->rng) * area_width;
        world->pos_y[i] = psyche_rng_uniform(&world->rng) * area_height;
        world->hawkes_panic[i] = 0.0f;
        world->hawkes_outrage[i] = 0.0f;
        world->peak_arousal[i] = 0.0f;
        world->dwell_timer[i] = p->hmm_min_dwell_seconds[0];
        world->state[i] = (uint8_t)PSYCHE_STATE_ROUTINE_IDLE;
        world->archetype[i] = (uint8_t)archetype;
        world->emergency_flag[i] = 0u;
    }

    world->stats.npc_count = world->npc_count;
    return PSYCHE_OK;
}

PSYCHE_API PsycheStatus psyche_world_inject_event(
    PsycheWorld* world,
    PsycheEventType type,
    float x,
    float y,
    float radius,
    float intensity
) {
    if (world == NULL) return PSYCHE_ERR_NULL_ARG;
    if ((uint32_t)type >= PSYCHE_EVENT_COUNT) return PSYCHE_ERR_INVALID_ARG;
    if (!isfinite(x) || !isfinite(y) || !isfinite(radius) || !isfinite(intensity) || intensity < 0.0f) {
        return PSYCHE_ERR_INVALID_ARG;
    }
    if (world->event_count >= PSYCHE_EVENT_QUEUE_CAP) {
        return PSYCHE_ERR_CAPACITY_EXCEEDED;
    }

    const float eff_radius = (radius > 0.0f) ? radius : world->pack->event_default_radius[(uint32_t)type];
    const uint32_t tail = (world->event_head + world->event_count) & (PSYCHE_EVENT_QUEUE_CAP - 1u);
    world->event_queue[tail].type = (uint8_t)type;
    world->event_queue[tail].x = x;
    world->event_queue[tail].y = y;
    world->event_queue[tail].radius = eff_radius;
    world->event_queue[tail].intensity = intensity;
    world->event_count++;
    world->stats.pending_events = world->event_count;
    return PSYCHE_OK;
}

/* Fast loop (10 Hz): event absorption + O(1) spatial hash Hawkes contagion. */
static void step_fast_loop(PsycheWorld* w) {
    const PsycheParamPack* p = w->pack;
    const uint32_t n = w->npc_count;
    const float clamp_s = p->pad_soft_clamp_scale;
    const float inv_clamp_s = 1.0f / clamp_s;

    /* 1. Absorb queued world events */
    while (w->event_count > 0u) {
        const PsycheQueuedEvent ev = w->event_queue[w->event_head];
        w->event_head = (w->event_head + 1u) & (PSYCHE_EVENT_QUEUE_CAP - 1u);
        w->event_count--;

        const uint32_t et = (uint32_t)ev.type;
        const float inv_r2 = 1.0f / (ev.radius * ev.radius);
        const float cutoff_r2 = (ev.radius * 4.0f) * (ev.radius * 4.0f);
        const float emerg_thr = p->event_emergency_threshold[et];
        const float* base_j = &p->event_base_jump[et * PSYCHE_PAD_DIM];
        const float* tmod = &p->event_trait_mod[et * PSYCHE_PAD_DIM * PSYCHE_TRAIT_DIM];
        const float h_inj_p = p->event_hawkes_inject[et * PSYCHE_HAWKES_CHANNELS + 0u];
        const float h_inj_o = p->event_hawkes_inject[et * PSYCHE_HAWKES_CHANNELS + 1u];
        const float* ev_trust = &p->event_trust_evidence[et * PSYCHE_TRUST_DIM];

        for (uint32_t i = 0u; i < n; ++i) {
            const float dx = w->pos_x[i] - ev.x;
            const float dy = w->pos_y[i] - ev.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 > cutoff_r2) {
                continue;
            }
            const float att = ev.intensity / (1.0f + d2 * inv_r2);
            if (att < 0.01f) {
                continue;
            }

            const float* z = &w->traits[i * PSYCHE_TRAIT_DIM];
            float jp = base_j[0];
            float ja = base_j[1];
            float jd = base_j[2];
            for (uint32_t j = 0u; j < PSYCHE_TRAIT_DIM; ++j) {
                jp += tmod[0u * PSYCHE_TRAIT_DIM + j] * z[j];
                ja += tmod[1u * PSYCHE_TRAIT_DIM + j] * z[j];
                jd += tmod[2u * PSYCHE_TRAIT_DIM + j] * z[j];
            }

            const float np = clamp_s * fast_tanhf((w->pleasure[i] + jp * att) * inv_clamp_s);
            const float na = clamp_s * fast_tanhf((w->arousal[i] + ja * att) * inv_clamp_s);
            const float nd = clamp_s * fast_tanhf((w->dominance[i] + jd * att) * inv_clamp_s);
            w->pleasure[i] = np;
            w->arousal[i] = na;
            w->dominance[i] = nd;

            if (na > w->peak_arousal[i]) {
                w->peak_arousal[i] = na;
            }

            /* Direct Hawkes shock */
            const float gamma = w->contagion_gamma[i];
            w->hawkes_panic[i] = clampf(w->hawkes_panic[i] + h_inj_p * att * gamma, 0.0f, p->hawkes_max_intensity);
            w->hawkes_outrage[i] = clampf(w->hawkes_outrage[i] + h_inj_o * att * gamma, 0.0f, p->hawkes_max_intensity);

            /* Closed-form Dirichlet ToM belief update (bounded concentration <= 50.0) */
            const float lr = w->trust_lr_eta[i] * att;
            float* alpha = &w->trust_alpha[i * PSYCHE_TRUST_DIM];
            alpha[0] += lr * ev_trust[0];
            alpha[1] += lr * ev_trust[1];
            alpha[2] += lr * ev_trust[2];
            alpha[3] += lr * ev_trust[3];
            clamp_trust_alpha(alpha);

            if (att >= emerg_thr) {
                w->emergency_flag[i] = 1u;
            }
        }
    }
    w->stats.pending_events = w->event_count;

    if (n == 0u) {
        return;
    }

    /* 2. Rebuild O(1) stamp-tagged spatial hash and accumulate per-cell emissions */
    PsycheSpatialGrid* g = &w->grid;
    psyche_spatial_clear(g);
    const float inv_cs = g->inv_cell_size;
    const float* st_emit = p->hawkes_state_emission;
    const float k_eff = p->hawkes_ref_neighbor_density;

    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t st = (uint32_t)w->state[i];
        const float emit_fac_p = 0.20f + 0.80f * st_emit[st * PSYCHE_HAWKES_CHANNELS + 0u];
        const float emit_fac_o = 0.20f + 0.80f * st_emit[st * PSYCHE_HAWKES_CHANNELS + 1u];
        const float ep = emit_fac_p * w->hawkes_panic[i];
        const float eo = emit_fac_o * w->hawkes_outrage[i];
        const int32_t cx = (int32_t)floorf(w->pos_x[i] * inv_cs);
        const int32_t cy = (int32_t)floorf(w->pos_y[i] * inv_cs);
        g->npc_slots[i] = psyche_spatial_insert(g, cx, cy, ep, eo);
    }

    /* 3. Aggregate 3x3 Moore neighborhood over active cells only */
    psyche_spatial_aggregate_neighbors(g, k_eff);

    /* 4. Linear O(N) Markovian Hawkes decay + neighbor excitation update */
    const float dec_p = expf(-p->hawkes_decay_beta[0] * PSYCHE_FAST_DT);
    const float dec_o = expf(-p->hawkes_decay_beta[1] * PSYCHE_FAST_DT);
    const float a00 = p->hawkes_alpha_exc[0] * PSYCHE_FAST_DT;
    const float a01 = p->hawkes_alpha_exc[1] * PSYCHE_FAST_DT;
    const float a10 = p->hawkes_alpha_exc[2] * PSYCHE_FAST_DT;
    const float a11 = p->hawkes_alpha_exc[3] * PSYCHE_FAST_DT;
    const float max_h = p->hawkes_max_intensity;
    const PsycheSpatialCell* cells = g->cells;
    const uint32_t* npc_slots = g->npc_slots;

    for (uint32_t i = 0u; i < n; ++i) {
        const PsycheSpatialCell* cell = &cells[npc_slots[i]];
        const uint32_t st = (uint32_t)w->state[i];
        const float self_norm = k_eff / (k_eff + (float)cell->count);
        const float self_ep = (0.20f + 0.80f * st_emit[st * PSYCHE_HAWKES_CHANNELS + 0u]) * w->hawkes_panic[i];
        const float self_eo = (0.20f + 0.80f * st_emit[st * PSYCHE_HAWKES_CHANNELS + 1u]) * w->hawkes_outrage[i];
        float in_p = cell->nb_panic - self_ep * self_norm;
        float in_o = cell->nb_outrage - self_eo * self_norm;
        if (in_p < 0.0f) in_p = 0.0f;
        if (in_o < 0.0f) in_o = 0.0f;

        const float gamma = w->contagion_gamma[i];
        float rp = w->hawkes_panic[i] * dec_p + gamma * (a00 * in_p + a01 * in_o);
        float ro = w->hawkes_outrage[i] * dec_o + gamma * (a10 * in_p + a11 * in_o);
        w->hawkes_panic[i] = (rp > max_h) ? max_h : rp;
        w->hawkes_outrage[i] = (ro > max_h) ? max_h : ro;
    }

    w->stats.fast_ticks++;
}

/*
 * Damped spatial faction gossip propagation (O(N) via active spatial hash cells).
 * Salient non-fleeing NPCs propagate shifted player-intent posteriors to nearby
 * same-faction and allied neighbors, strictly capped at w_gossip <= 0.15 and
 * total Dirichlet concentration sum(alpha) <= 50.0.
 */
static void step_gossip_propagation(PsycheWorld* w) {
    /* Faction affinity w_faction[src_faction][dst_faction]:
     * 0: CIVILIAN, 1: GUARD, 2: MERCHANT, 3: OUTLAW
     */
    static const float k_fac_aff[4][4] = {
        { 1.00f, 0.55f, 0.65f, 0.15f }, /* CIVILIAN -> dst */
        { 0.45f, 1.00f, 0.50f, 0.10f }, /* GUARD    -> dst */
        { 0.55f, 0.50f, 1.00f, 0.20f }, /* MERCHANT -> dst */
        { 0.15f, 0.10f, 0.20f, 1.00f }  /* OUTLAW   -> dst */
    };

    const uint32_t n = w->npc_count;
    if (n == 0u) {
        return;
    }

    PsycheSpatialGrid* g = &w->grid;
    if (g->active_count == 0u) {
        psyche_spatial_clear(g);
        const float inv_cs = g->inv_cell_size;
        for (uint32_t i = 0u; i < n; ++i) {
            const int32_t cx = (int32_t)floorf(w->pos_x[i] * inv_cs);
            const int32_t cy = (int32_t)floorf(w->pos_y[i] * inv_cs);
            g->npc_slots[i] = psyche_spatial_insert(g, cx, cy, 0.0f, 0.0f);
        }
    }

    const uint32_t n_active = g->active_count;
    if (n_active == 0u) {
        return;
    }
    memset(w->gossip_cells, 0, (size_t)n_active * sizeof(PsycheGossipCell));

    /* Pass 1: accumulate salient non-fleeing emitter posteriors per occupied cell */
    uint32_t any_emitter = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if ((uint32_t)w->state[i] == PSYCHE_STATE_FLEE_DEFENSIVE) {
            continue;
        }
        const float* a = &w->trust_alpha[i * PSYCHE_TRUST_DIM];
        const float* a0 = &w->trust_prior[i * PSYCHE_TRUST_DIM];
        const float asum = a[0] + a[1] + a[2] + a[3];
        const float a0sum = a0[0] + a0[1] + a0[2] + a0[3];
        const float inv_a = (asum > 1e-6f) ? (1.0f / asum) : 0.25f;
        const float inv_a0 = (a0sum > 1e-6f) ? (1.0f / a0sum) : 0.25f;

        const float ph0 = a[0] * inv_a;
        const float ph1 = a[1] * inv_a;
        const float ph2 = a[2] * inv_a;
        const float ph3 = a[3] * inv_a;

        const float d0 = fabsf(ph0 - a0[0] * inv_a0);
        const float d1 = fabsf(ph1 - a0[1] * inv_a0);
        const float d2 = fabsf(ph2 - a0[2] * inv_a0);
        const float d3 = fabsf(ph3 - a0[3] * inv_a0);
        const float max_d = (d0 > d1 ? d0 : d1);
        const float max_d2 = (d2 > d3 ? d2 : d3);
        if ((max_d > max_d2 ? max_d : max_d2) < PSYCHE_GOSSIP_SALIENCE) {
            continue;
        }

        const PsycheSpatialCell* cell = &g->cells[g->npc_slots[i]];
        PsycheGossipCell* gc = &w->gossip_cells[cell->active_idx];
        const uint32_t f = (uint32_t)w->archetype[i];
        gc->emitters[f] += 1.0f;
        gc->sum_p[f][0] += ph0;
        gc->sum_p[f][1] += ph1;
        gc->sum_p[f][2] += ph2;
        gc->sum_p[f][3] += ph3;
        any_emitter = 1u;
    }

    if (!any_emitter) {
        return;
    }

    /* Pass 2: aggregate 3x3 Moore neighborhood gossip per occupied cell */
    psyche_spatial_aggregate_gossip(g, w->gossip_cells);

    /* Pass 3: apply damped Bayesian pseudo-count updates to listeners */
    for (uint32_t j = 0u; j < n; ++j) {
        const PsycheSpatialCell* cell = &g->cells[g->npc_slots[j]];
        const PsycheGossipCell* gc = &w->gossip_cells[cell->active_idx];
        const uint32_t dst_f = (uint32_t)w->archetype[j];
        const float* a0 = &w->trust_prior[j * PSYCHE_TRUST_DIM];
        const float a0sum = a0[0] + a0[1] + a0[2] + a0[3];
        const float inv_a0 = (a0sum > 1e-6f) ? (1.0f / a0sum) : 0.25f;
        const float p0_0 = a0[0] * inv_a0;
        const float p0_1 = a0[1] * inv_a0;
        const float p0_2 = a0[2] * inv_a0;
        const float p0_3 = a0[3] * inv_a0;

        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        for (uint32_t src_f = 0u; src_f < 4u; ++src_f) {
            const float nb_w = gc->nb_weight[src_f];
            if (nb_w <= 1e-6f) {
                continue;
            }
            const float eff_strength = nb_w / (1.0f + nb_w);
            const float k = PSYCHE_GOSSIP_WEIGHT * k_fac_aff[src_f][dst_f] * eff_strength;
            da0 += k * (gc->nb_mean_p[src_f][0] - p0_0);
            da1 += k * (gc->nb_mean_p[src_f][1] - p0_1);
            da2 += k * (gc->nb_mean_p[src_f][2] - p0_2);
            da3 += k * (gc->nb_mean_p[src_f][3] - p0_3);
        }

        if (fabsf(da0) + fabsf(da1) + fabsf(da2) + fabsf(da3) > 1e-6f) {
            float* a = &w->trust_alpha[j * PSYCHE_TRUST_DIM];
            a[0] += da0;
            a[1] += da1;
            a[2] += da2;
            a[3] += da3;
            clamp_trust_alpha(a);
        }
    }
}

/* Medium loop (1 Hz): Multivariate OU SDE step + IO-HMM behavioral regime sampling. */
static void step_medium_loop(PsycheWorld* w) {
    const PsycheParamPack* p = w->pack;
    const uint32_t n = w->npc_count;
    if (n == 0u) {
        return;
    }

    /* Propagate salient player-trust shifts to nearby same-faction/neutral neighbors */
    if (w->gossip_enabled) {
        step_gossip_propagation(w);
    }

    const float dt_h = w->cached_med_dt_hours;
    const float sq_dt = w->cached_sqrt_med_dt_hours;
    const float clamp_s = p->pad_soft_clamp_scale;
    const float inv_clamp_s = 1.0f / clamp_s;
    const float inv_temp = 1.0f / p->hmm_temperature;
    const float c_sin = w->circ_sin;
    const float c_cos = w->circ_cos;

    const float* off = w->cached_theta_offdiag;
    const float* sigL = w->cached_sigma_L;
    const float* hfb = p->hawkes_pad_feedback;

    /* Precompute circadian logit contributions once per tick for all 5 states */
    float circ_logit[PSYCHE_STATE_COUNT];
    for (uint32_t s = 0u; s < PSYCHE_STATE_COUNT; ++s) {
        circ_logit[s] = p->hmm_circadian_weights[s * 2u + 0u] * c_sin
                      + p->hmm_circadian_weights[s * 2u + 1u] * c_cos;
    }

    uint32_t counts[PSYCHE_STATE_COUNT] = {0u, 0u, 0u, 0u, 0u};
    float sum_p = 0.0f, sum_a = 0.0f, sum_d = 0.0f;
    float sum_hp = 0.0f, sum_ho = 0.0f;

    for (uint32_t i = 0u; i < n; ++i) {
        /* --- Subsystem B: Exact diagonal OU + off-diag coupling + Hawkes feedback + Wiener --- */
        const float xp = w->pleasure[i];
        const float xa = w->arousal[i];
        const float xd = w->dominance[i];
        const float mp = w->eff_base_p[i];
        const float ma = w->eff_base_a[i];
        const float md = w->eff_base_d[i];
        const float hp = w->hawkes_panic[i];
        const float ho = w->hawkes_outrage[i];

        const float ep = mp - xp;
        const float ea = ma - xa;
        const float ed = md - xd;

        /* Diagonal-dominant off-diagonal coupling clamped to 0.5 * theta_kk */
        const float raw_off_p = off[1] * ea + off[2] * ed;
        const float raw_off_a = off[3] * ep + off[5] * ed;
        const float raw_off_d = off[6] * ep + off[7] * ea;

        const float n0 = psyche_rng_normal(&w->rng);
        const float n1 = psyche_rng_normal(&w->rng);
        const float n2 = psyche_rng_normal(&w->rng);

        const float wp = sigL[0] * n0 * sq_dt;
        const float wa = (sigL[3] * n0 + sigL[4] * n1) * sq_dt;
        const float wd = (sigL[6] * n0 + sigL[7] * n1 + sigL[8] * n2) * sq_dt;

        const float fb_p = (hfb[0] * hp + hfb[3] * ho) * PSYCHE_MED_DT * 0.25f;
        const float fb_a = (hfb[1] * hp + hfb[4] * ho) * PSYCHE_MED_DT * 0.25f;
        const float fb_d = (hfb[2] * hp + hfb[5] * ho) * PSYCHE_MED_DT * 0.25f;

        const float np = clamp_s * fast_tanhf((mp + (xp - mp) * w->decay_p[i] + raw_off_p * dt_h + fb_p + wp) * inv_clamp_s);
        const float na = clamp_s * fast_tanhf((ma + (xa - ma) * w->decay_a[i] + raw_off_a * dt_h + fb_a + wa) * inv_clamp_s);
        const float nd = clamp_s * fast_tanhf((md + (xd - md) * w->decay_d[i] + raw_off_d * dt_h + fb_d + wd) * inv_clamp_s);

        w->pleasure[i] = np;
        w->arousal[i] = na;
        w->dominance[i] = nd;
        if (na > w->peak_arousal[i]) {
            w->peak_arousal[i] = na;
        }

        /* --- Subsystem C: IO-HMM behavioral regime transition --- */
        uint32_t cur_state = (uint32_t)w->state[i];
        float dwell = w->dwell_timer[i] - PSYCHE_MED_DT;
        const uint8_t is_emerg = w->emergency_flag[i];
        w->emergency_flag[i] = 0u;

        if (dwell <= 0.0f || is_emerg) {
            const float* alpha = &w->trust_alpha[i * PSYCHE_TRUST_DIM];
            float tp0, tp1, tp2, tp3;
            if (w->thompson_sampling_enabled) {
                float tp_sample[4];
                psyche_rng_dirichlet4(&w->rng, alpha, tp_sample);
                tp0 = tp_sample[0];
                tp1 = tp_sample[1];
                tp2 = tp_sample[2];
                tp3 = tp_sample[3];
            } else {
                const float a_sum = alpha[0] + alpha[1] + alpha[2] + alpha[3];
                const float inv_asum = (a_sum > 1e-6f) ? (1.0f / a_sum) : 0.25f;
                tp0 = alpha[0] * inv_asum;
                tp1 = alpha[1] * inv_asum;
                tp2 = alpha[2] * inv_asum;
                tp3 = alpha[3] * inv_asum;
            }
            const float* z = &w->traits[i * PSYCHE_TRAIT_DIM];
            const uint32_t arch = (uint32_t)w->archetype[i];
            const float* arch_bias = &p->hmm_archetype_bias[arch * PSYCHE_STATE_COUNT];
            const float* trans_row = &p->hmm_transition_bias[cur_state * PSYCHE_STATE_COUNT];

            float logits[PSYCHE_STATE_COUNT];
            float max_l = -1e30f;
            for (uint32_t s = 0u; s < PSYCHE_STATE_COUNT; ++s) {
                float l = (is_emerg ? 0.0f : trans_row[s]) + circ_logit[s] + arch_bias[s];
                l += p->hmm_pad_weights[s * 3u + 0u] * np
                   + p->hmm_pad_weights[s * 3u + 1u] * na
                   + p->hmm_pad_weights[s * 3u + 2u] * nd;
                l += p->hmm_hawkes_weights[s * 2u + 0u] * hp
                   + p->hmm_hawkes_weights[s * 2u + 1u] * ho;
                l += p->hmm_trust_weights[s * 4u + 0u] * tp0
                   + p->hmm_trust_weights[s * 4u + 1u] * tp1
                   + p->hmm_trust_weights[s * 4u + 2u] * tp2
                   + p->hmm_trust_weights[s * 4u + 3u] * tp3;
                l += p->hmm_trait_weights[s * 5u + 0u] * z[0]
                   + p->hmm_trait_weights[s * 5u + 1u] * z[1]
                   + p->hmm_trait_weights[s * 5u + 2u] * z[2]
                   + p->hmm_trait_weights[s * 5u + 3u] * z[3]
                   + p->hmm_trait_weights[s * 5u + 4u] * z[4];
                l *= inv_temp;
                logits[s] = l;
                if (l > max_l) max_l = l;
            }

            float probs[PSYCHE_STATE_COUNT];
            float p_sum = 0.0f;
            for (uint32_t s = 0u; s < PSYCHE_STATE_COUNT; ++s) {
                const float e = expf(logits[s] - max_l);
                probs[s] = e;
                p_sum += e;
            }

            const float u = psyche_rng_uniform(&w->rng) * p_sum;
            float cdf = 0.0f;
            uint32_t next_state = PSYCHE_STATE_COUNT - 1u;
            for (uint32_t s = 0u; s < PSYCHE_STATE_COUNT; ++s) {
                cdf += probs[s];
                if (u <= cdf) {
                    next_state = s;
                    break;
                }
            }

            if (next_state != cur_state) {
                cur_state = next_state;
                w->state[i] = (uint8_t)cur_state;
                dwell = p->hmm_min_dwell_seconds[cur_state];
            } else if (dwell < 0.0f) {
                dwell = 0.0f;
            }
        }
        w->dwell_timer[i] = dwell;

        counts[cur_state]++;
        sum_p += np;
        sum_a += na;
        sum_d += nd;
        sum_hp += hp;
        sum_ho += ho;
    }

    const float inv_n = 1.0f / (float)n;
    for (uint32_t s = 0u; s < PSYCHE_STATE_COUNT; ++s) {
        w->stats.state_counts[s] = counts[s];
    }
    w->stats.mean_pleasure = sum_p * inv_n;
    w->stats.mean_arousal = sum_a * inv_n;
    w->stats.mean_dominance = sum_d * inv_n;
    w->stats.mean_hawkes_panic = sum_hp * inv_n;
    w->stats.mean_hawkes_outrage = sum_ho * inv_n;
    w->stats.medium_ticks++;
}

/* Slow loop (0.1 Hz): Ebbinghaus Dirichlet memory decay + circadian baseline shift. */
static void step_slow_loop(PsycheWorld* w) {
    const PsycheParamPack* p = w->pack;
    const uint32_t n = w->npc_count;
    if (n == 0u) {
        return;
    }

    const float slow_dt_h = PSYCHE_SLOW_DT * w->time_scale;
    const float base_mem_rate = p->memory_decay_rate * slow_dt_h;
    const float c_arousal = p->memory_arousal_retention;
    const float peak_dec = expf(-p->peak_arousal_decay_rate * slow_dt_h);
    const float dp_c = p->circadian_pad_weights[0] * w->circ_sin + p->circadian_pad_weights[1] * w->circ_cos;
    const float da_c = p->circadian_pad_weights[2] * w->circ_sin + p->circadian_pad_weights[3] * w->circ_cos;
    const float dd_c = p->circadian_pad_weights[4] * w->circ_sin + p->circadian_pad_weights[5] * w->circ_cos;

    for (uint32_t i = 0u; i < n; ++i) {
        /* Peak-arousal-modulated Ebbinghaus decay: traumatic events fade slower */
        const float pa = (w->peak_arousal[i] > 0.0f) ? w->peak_arousal[i] : 0.0f;
        const float eff_rate = base_mem_rate / (1.0f + c_arousal * pa);
        const float keep = expf(-eff_rate);
        const float* a0 = &w->trust_prior[i * PSYCHE_TRUST_DIM];
        float* a = &w->trust_alpha[i * PSYCHE_TRUST_DIM];
        a[0] = a0[0] + (a[0] - a0[0]) * keep;
        a[1] = a0[1] + (a[1] - a0[1]) * keep;
        a[2] = a0[2] + (a[2] - a0[2]) * keep;
        a[3] = a0[3] + (a[3] - a0[3]) * keep;

        w->peak_arousal[i] *= peak_dec;

        /* Circadian baseline shift */
        w->eff_base_p[i] = clampf(w->base_p[i] + dp_c, -0.75f, 0.75f);
        w->eff_base_a[i] = clampf(w->base_a[i] + da_c, -0.75f, 0.75f);
        w->eff_base_d[i] = clampf(w->base_d[i] + dd_c, -0.75f, 0.75f);
    }

    w->stats.slow_ticks++;
}

PSYCHE_API PsycheStatus psyche_world_step(
    PsycheWorld* world,
    float dt_seconds,
    float time_of_day_hours
) {
    if (world == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    if (!isfinite(dt_seconds) || !isfinite(time_of_day_hours) || dt_seconds < 0.0f) {
        return PSYCHE_ERR_INVALID_ARG;
    }

    const double t0 = psyche_now_ms();
    update_circadian_cache(world, time_of_day_hours);

    world->fast_acc += dt_seconds;
    world->med_acc  += dt_seconds;
    world->slow_acc += dt_seconds;

    /* Guard against spiral-of-death on huge hitch frames */
    int fast_guard = 0;
    while (world->fast_acc >= PSYCHE_FAST_DT - 1e-6f && fast_guard < 20) {
        world->fast_acc -= PSYCHE_FAST_DT;
        if (world->fast_acc < 0.0f) world->fast_acc = 0.0f;
        step_fast_loop(world);
        fast_guard++;
    }

    int med_guard = 0;
    while (world->med_acc >= PSYCHE_MED_DT - 1e-6f && med_guard < 5) {
        world->med_acc -= PSYCHE_MED_DT;
        if (world->med_acc < 0.0f) world->med_acc = 0.0f;
        step_medium_loop(world);
        med_guard++;
    }

    int slow_guard = 0;
    while (world->slow_acc >= PSYCHE_SLOW_DT - 1e-6f && slow_guard < 2) {
        world->slow_acc -= PSYCHE_SLOW_DT;
        if (world->slow_acc < 0.0f) world->slow_acc = 0.0f;
        step_slow_loop(world);
        slow_guard++;
    }

    world->stats.npc_count = world->npc_count;
    world->stats.last_step_ms = (float)(psyche_now_ms() - t0);
    return PSYCHE_OK;
}

PSYCHE_API PsycheStatus psyche_world_step_kinematics(
    PsycheWorld* world,
    float dt_seconds
) {
    if (world == NULL) return PSYCHE_ERR_NULL_ARG;
    if (!isfinite(dt_seconds) || dt_seconds < 0.0f) return PSYCHE_ERR_INVALID_ARG;

    static const float k_speed[PSYCHE_STATE_COUNT] = {
        0.55f, /* ROUTINE_IDLE */
        0.95f, /* ALERT_SUSPICIOUS */
        3.40f, /* FLEE_DEFENSIVE */
        1.85f, /* HOSTILE_CONFRONT */
        0.85f  /* SOCIAL_ALTRUISTIC */
    };

    const uint32_t n = world->npc_count;
    const float w_max = world->area_width;
    const float h_max = world->area_height;
    const float cx = w_max * 0.5f;
    const float cy = h_max * 0.5f;

    for (uint32_t i = 0u; i < n; ++i) {
        const uint32_t st = (uint32_t)world->state[i];
        const float spd = k_speed[st] * dt_seconds;
        float vx = 0.0f, vy = 0.0f;

        if (st == PSYCHE_STATE_FLEE_DEFENSIVE) {
            /* Move away from arena center / crowd disturbance */
            float dx = world->pos_x[i] - cx;
            float dy = world->pos_y[i] - cy;
            float len = sqrtf(dx * dx + dy * dy) + 1e-4f;
            vx = (dx / len) * spd;
            vy = (dy / len) * spd;
        } else if (st == PSYCHE_STATE_HOSTILE_CONFRONT) {
            /* Drift inward with slight jitter */
            float dx = cx - world->pos_x[i];
            float dy = cy - world->pos_y[i];
            float len = sqrtf(dx * dx + dy * dy) + 1e-4f;
            vx = (dx / len) * spd * 0.6f + (psyche_rng_uniform(&world->rng) - 0.5f) * spd;
            vy = (dy / len) * spd * 0.6f + (psyche_rng_uniform(&world->rng) - 0.5f) * spd;
        } else {
            const float ang = psyche_rng_uniform(&world->rng) * 6.28318530718f;
            vx = cosf(ang) * spd;
            vy = sinf(ang) * spd;
        }

        world->pos_x[i] = clampf(world->pos_x[i] + vx, 0.5f, w_max - 0.5f);
        world->pos_y[i] = clampf(world->pos_y[i] + vy, 0.5f, h_max - 0.5f);
    }
    return PSYCHE_OK;
}

/* -------------------------------------------------------------------------
 * Binary world snapshot serialization ("PSYS" v1, little-endian + CRC-32)
 * ------------------------------------------------------------------------- */
PSYCHE_API size_t psyche_world_snapshot_size(const PsycheWorld* world) {
    if (world == NULL) {
        return 0u;
    }
    const size_t n = (size_t)world->npc_count;
    const size_t payload = (size_t)(36u * 4u + 3u) * n
                         + (size_t)world->event_count * PSYCHE_SNAP_EVENT_BYTES;
    return (size_t)PSYCHE_SNAP_HEADER_BYTES + payload;
}

PSYCHE_API int psyche_world_save_buffer(
    const PsycheWorld* world,
    uint8_t* out_buf,
    size_t buf_size
) {
    if (world == NULL || out_buf == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    const size_t needed = psyche_world_snapshot_size(world);
    if (buf_size < needed) {
        return PSYCHE_ERR_BAD_SIZE;
    }

    const size_t n = (size_t)world->npc_count;
    const size_t payload_size = needed - (size_t)PSYCHE_SNAP_HEADER_BYTES;
    uint8_t* cur = out_buf + PSYCHE_SNAP_HEADER_BYTES;

    snap_write_f32_array(&cur, world->pos_x, n);
    snap_write_f32_array(&cur, world->pos_y, n);
    snap_write_f32_array(&cur, world->pleasure, n);
    snap_write_f32_array(&cur, world->arousal, n);
    snap_write_f32_array(&cur, world->dominance, n);
    snap_write_f32_array(&cur, world->base_p, n);
    snap_write_f32_array(&cur, world->base_a, n);
    snap_write_f32_array(&cur, world->base_d, n);
    snap_write_f32_array(&cur, world->eff_base_p, n);
    snap_write_f32_array(&cur, world->eff_base_a, n);
    snap_write_f32_array(&cur, world->eff_base_d, n);
    snap_write_f32_array(&cur, world->inertia_p, n);
    snap_write_f32_array(&cur, world->inertia_a, n);
    snap_write_f32_array(&cur, world->inertia_d, n);
    snap_write_f32_array(&cur, world->decay_p, n);
    snap_write_f32_array(&cur, world->decay_a, n);
    snap_write_f32_array(&cur, world->decay_d, n);
    snap_write_f32_array(&cur, world->contagion_gamma, n);
    snap_write_f32_array(&cur, world->trust_lr_eta, n);
    snap_write_f32_array(&cur, world->hawkes_panic, n);
    snap_write_f32_array(&cur, world->hawkes_outrage, n);
    snap_write_f32_array(&cur, world->peak_arousal, n);
    snap_write_f32_array(&cur, world->dwell_timer, n);
    snap_write_f32_array(&cur, world->trust_alpha, n * PSYCHE_TRUST_DIM);
    snap_write_f32_array(&cur, world->trust_prior, n * PSYCHE_TRUST_DIM);
    snap_write_f32_array(&cur, world->traits, n * PSYCHE_TRAIT_DIM);

    if (n > 0u) {
        memcpy(cur, world->state, n);
        cur += n;
        memcpy(cur, world->archetype, n);
        cur += n;
        memcpy(cur, world->emergency_flag, n);
        cur += n;
    }

    for (uint32_t k = 0u; k < world->event_count; ++k) {
        const uint32_t idx = (world->event_head + k) & (PSYCHE_EVENT_QUEUE_CAP - 1u);
        const PsycheQueuedEvent* ev = &world->event_queue[idx];
        cur[0] = ev->type;
        cur[1] = 0u;
        cur[2] = 0u;
        cur[3] = 0u;
        snap_write_f32_le(cur + 4, ev->x);
        snap_write_f32_le(cur + 8, ev->y);
        snap_write_f32_le(cur + 12, ev->radius);
        snap_write_f32_le(cur + 16, ev->intensity);
        cur += PSYCHE_SNAP_EVENT_BYTES;
    }

    const uint32_t crc = psyche_crc32(out_buf + PSYCHE_SNAP_HEADER_BYTES, payload_size);
    const uint32_t flags = (world->thompson_sampling_enabled ? 1u : 0u)
                         | (world->gossip_enabled ? 2u : 0u);

    memset(out_buf, 0, PSYCHE_SNAP_HEADER_BYTES);
    out_buf[0] = PSYCHE_SNAP_MAGIC_0;
    out_buf[1] = PSYCHE_SNAP_MAGIC_1;
    out_buf[2] = PSYCHE_SNAP_MAGIC_2;
    out_buf[3] = PSYCHE_SNAP_MAGIC_3;
    snap_write_u32_le(out_buf + 0x04, PSYCHE_SNAP_VERSION);
    snap_write_u32_le(out_buf + 0x08, world->max_npcs);
    snap_write_u32_le(out_buf + 0x0C, world->npc_count);
    snap_write_u64_le(out_buf + 0x10, (uint64_t)payload_size);
    snap_write_u32_le(out_buf + 0x18, crc);
    snap_write_u32_le(out_buf + 0x1C, world->pack->info.payload_crc32);
    snap_write_u32_le(out_buf + 0x20, flags);
    snap_write_u32_le(out_buf + 0x24, (uint32_t)(world->rng.has_spare ? 1u : 0u));
    for (uint32_t k = 0u; k < 4u; ++k) {
        snap_write_u64_le(out_buf + 0x28 + k * 8u, world->rng.s[k]);
    }
    snap_write_f32_le(out_buf + 0x48, world->rng.gauss_spare);
    snap_write_f32_le(out_buf + 0x4C, world->fast_acc);
    snap_write_f32_le(out_buf + 0x50, world->med_acc);
    snap_write_f32_le(out_buf + 0x54, world->slow_acc);
    snap_write_f32_le(out_buf + 0x58, world->time_scale);
    snap_write_f32_le(out_buf + 0x5C, world->area_width);
    snap_write_f32_le(out_buf + 0x60, world->area_height);
    snap_write_f32_le(out_buf + 0x64, world->last_tod_hours);
    snap_write_u32_le(out_buf + 0x68, world->event_count);
    snap_write_u32_le(out_buf + 0x6C, world->stats.fast_ticks);
    snap_write_u32_le(out_buf + 0x70, world->stats.medium_ticks);
    snap_write_u32_le(out_buf + 0x74, world->stats.slow_ticks);
    return PSYCHE_OK;
}

PSYCHE_API int psyche_world_load_buffer(
    PsycheWorld* world,
    const uint8_t* in_buf,
    size_t buf_size
) {
    if (world == NULL || in_buf == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    if (buf_size < PSYCHE_SNAP_HEADER_BYTES) {
        return PSYCHE_ERR_BAD_SIZE;
    }
    if (in_buf[0] != PSYCHE_SNAP_MAGIC_0 ||
        in_buf[1] != PSYCHE_SNAP_MAGIC_1 ||
        in_buf[2] != PSYCHE_SNAP_MAGIC_2 ||
        in_buf[3] != PSYCHE_SNAP_MAGIC_3) {
        return PSYCHE_ERR_BAD_MAGIC;
    }

    const uint32_t ver = snap_read_u32_le(in_buf + 0x04);
    const uint32_t active_npcs = snap_read_u32_le(in_buf + 0x0C);
    const uint64_t payload_size = snap_read_u64_le(in_buf + 0x10);
    const uint32_t expected_crc = snap_read_u32_le(in_buf + 0x18);
    const uint32_t flags = snap_read_u32_le(in_buf + 0x20);
    const uint32_t has_spare = snap_read_u32_le(in_buf + 0x24);
    const uint32_t ev_count = snap_read_u32_le(in_buf + 0x68);

    if (ver != PSYCHE_SNAP_VERSION) {
        return PSYCHE_ERR_BAD_VERSION;
    }
    if (active_npcs > world->max_npcs || ev_count > PSYCHE_EVENT_QUEUE_CAP) {
        return PSYCHE_ERR_CAPACITY_EXCEEDED;
    }
    const size_t expected_payload = (size_t)(36u * 4u + 3u) * (size_t)active_npcs
                                  + (size_t)ev_count * PSYCHE_SNAP_EVENT_BYTES;
    if (payload_size != (uint64_t)expected_payload ||
        buf_size != (size_t)PSYCHE_SNAP_HEADER_BYTES + expected_payload) {
        return PSYCHE_ERR_BAD_SIZE;
    }
    const uint32_t actual_crc = psyche_crc32(in_buf + PSYCHE_SNAP_HEADER_BYTES, expected_payload);
    if (actual_crc != expected_crc) {
        return PSYCHE_ERR_BAD_CRC;
    }

    const uint8_t* cur = in_buf + PSYCHE_SNAP_HEADER_BYTES;
    const size_t n = (size_t)active_npcs;

    snap_read_f32_array(&cur, world->pos_x, n);
    snap_read_f32_array(&cur, world->pos_y, n);
    snap_read_f32_array(&cur, world->pleasure, n);
    snap_read_f32_array(&cur, world->arousal, n);
    snap_read_f32_array(&cur, world->dominance, n);
    snap_read_f32_array(&cur, world->base_p, n);
    snap_read_f32_array(&cur, world->base_a, n);
    snap_read_f32_array(&cur, world->base_d, n);
    snap_read_f32_array(&cur, world->eff_base_p, n);
    snap_read_f32_array(&cur, world->eff_base_a, n);
    snap_read_f32_array(&cur, world->eff_base_d, n);
    snap_read_f32_array(&cur, world->inertia_p, n);
    snap_read_f32_array(&cur, world->inertia_a, n);
    snap_read_f32_array(&cur, world->inertia_d, n);
    snap_read_f32_array(&cur, world->decay_p, n);
    snap_read_f32_array(&cur, world->decay_a, n);
    snap_read_f32_array(&cur, world->decay_d, n);
    snap_read_f32_array(&cur, world->contagion_gamma, n);
    snap_read_f32_array(&cur, world->trust_lr_eta, n);
    snap_read_f32_array(&cur, world->hawkes_panic, n);
    snap_read_f32_array(&cur, world->hawkes_outrage, n);
    snap_read_f32_array(&cur, world->peak_arousal, n);
    snap_read_f32_array(&cur, world->dwell_timer, n);
    snap_read_f32_array(&cur, world->trust_alpha, n * PSYCHE_TRUST_DIM);
    snap_read_f32_array(&cur, world->trust_prior, n * PSYCHE_TRUST_DIM);
    snap_read_f32_array(&cur, world->traits, n * PSYCHE_TRAIT_DIM);

    if (n > 0u) {
        memcpy(world->state, cur, n);
        cur += n;
        memcpy(world->archetype, cur, n);
        cur += n;
        memcpy(world->emergency_flag, cur, n);
        cur += n;
    }

    world->event_head = 0u;
    world->event_count = ev_count;
    for (uint32_t k = 0u; k < ev_count; ++k) {
        world->event_queue[k].type = cur[0];
        world->event_queue[k].x = snap_read_f32_le(cur + 4);
        world->event_queue[k].y = snap_read_f32_le(cur + 8);
        world->event_queue[k].radius = snap_read_f32_le(cur + 12);
        world->event_queue[k].intensity = snap_read_f32_le(cur + 16);
        cur += PSYCHE_SNAP_EVENT_BYTES;
    }

    world->npc_count = active_npcs;
    world->thompson_sampling_enabled = (flags & 1u) ? 1 : 0;
    world->gossip_enabled = (flags & 2u) ? 1 : 0;
    world->rng.has_spare = has_spare ? 1 : 0;
    for (uint32_t k = 0u; k < 4u; ++k) {
        world->rng.s[k] = snap_read_u64_le(in_buf + 0x28 + k * 8u);
    }
    world->rng.gauss_spare = snap_read_f32_le(in_buf + 0x48);
    world->fast_acc = snap_read_f32_le(in_buf + 0x4C);
    world->med_acc = snap_read_f32_le(in_buf + 0x50);
    world->slow_acc = snap_read_f32_le(in_buf + 0x54);
    world->time_scale = snap_read_f32_le(in_buf + 0x58);
    world->area_width = snap_read_f32_le(in_buf + 0x5C);
    world->area_height = snap_read_f32_le(in_buf + 0x60);
    world->last_tod_hours = snap_read_f32_le(in_buf + 0x64);

    world->cached_med_dt_hours = PSYCHE_MED_DT * world->time_scale;
    world->cached_sqrt_med_dt_hours = sqrtf(world->cached_med_dt_hours);
    update_circadian_cache(world, world->last_tod_hours);
    psyche_spatial_clear(&world->grid);

    world->stats.npc_count = active_npcs;
    world->stats.pending_events = ev_count;
    world->stats.fast_ticks = snap_read_u32_le(in_buf + 0x6C);
    world->stats.medium_ticks = snap_read_u32_le(in_buf + 0x70);
    world->stats.slow_ticks = snap_read_u32_le(in_buf + 0x74);
    memset(world->stats.state_counts, 0, sizeof(world->stats.state_counts));
    float sp = 0.0f, sa = 0.0f, sd = 0.0f, shp = 0.0f, sho = 0.0f;
    for (uint32_t i = 0u; i < active_npcs; ++i) {
        const uint32_t st = (uint32_t)world->state[i];
        if (st < PSYCHE_STATE_COUNT) {
            world->stats.state_counts[st]++;
        }
        sp += world->pleasure[i];
        sa += world->arousal[i];
        sd += world->dominance[i];
        shp += world->hawkes_panic[i];
        sho += world->hawkes_outrage[i];
    }
    if (active_npcs > 0u) {
        const float inv = 1.0f / (float)active_npcs;
        world->stats.mean_pleasure = sp * inv;
        world->stats.mean_arousal = sa * inv;
        world->stats.mean_dominance = sd * inv;
        world->stats.mean_hawkes_panic = shp * inv;
        world->stats.mean_hawkes_outrage = sho * inv;
    }
    return PSYCHE_OK;
}

PSYCHE_API int psyche_world_save_file(const PsycheWorld* world, const char* path) {
    if (world == NULL || path == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    const size_t sz = psyche_world_snapshot_size(world);
    uint8_t* buf = (uint8_t*)malloc(sz);
    if (buf == NULL) {
        return PSYCHE_ERR_OUT_OF_MEMORY;
    }
    const int rc = psyche_world_save_buffer(world, buf, sz);
    if (rc != PSYCHE_OK) {
        free(buf);
        return rc;
    }
    FILE* fp = fopen(path, "wb");
    if (fp == NULL) {
        free(buf);
        return PSYCHE_ERR_IO;
    }
    const size_t wrote = fwrite(buf, 1u, sz, fp);
    fclose(fp);
    free(buf);
    return (wrote == sz) ? PSYCHE_OK : PSYCHE_ERR_IO;
}

PSYCHE_API int psyche_world_load_file(PsycheWorld* world, const char* path) {
    if (world == NULL || path == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    FILE* fp = fopen(path, "rb");
    if (fp == NULL) {
        return PSYCHE_ERR_IO;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return PSYCHE_ERR_IO;
    }
    long fsz = ftell(fp);
    if (fsz <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return PSYCHE_ERR_BAD_SIZE;
    }
    uint8_t* buf = (uint8_t*)malloc((size_t)fsz);
    if (buf == NULL) {
        fclose(fp);
        return PSYCHE_ERR_OUT_OF_MEMORY;
    }
    const size_t nread = fread(buf, 1u, (size_t)fsz, fp);
    fclose(fp);
    if (nread != (size_t)fsz) {
        free(buf);
        return PSYCHE_ERR_IO;
    }
    const int rc = psyche_world_load_buffer(world, buf, (size_t)fsz);
    free(buf);
    return rc;
}

/* Zero-copy SoA getters */
PSYCHE_API uint32_t psyche_world_get_count(const PsycheWorld* world) {
    return (world != NULL) ? world->npc_count : 0u;
}

PSYCHE_API PsycheStatus psyche_world_get_pad_buffers(
    const PsycheWorld* world,
    PsychePadBuffers* out_buffers
) {
    if (world == NULL || out_buffers == NULL) return PSYCHE_ERR_NULL_ARG;
    out_buffers->pleasure = world->pleasure;
    out_buffers->arousal = world->arousal;
    out_buffers->dominance = world->dominance;
    return PSYCHE_OK;
}

PSYCHE_API PsycheStatus psyche_world_get_positions(
    PsycheWorld* world,
    PsychePositionBuffers* out_buffers
) {
    if (world == NULL || out_buffers == NULL) return PSYCHE_ERR_NULL_ARG;
    out_buffers->pos_x = world->pos_x;
    out_buffers->pos_y = world->pos_y;
    return PSYCHE_OK;
}

PSYCHE_API const uint8_t* psyche_world_get_states(const PsycheWorld* world) {
    return (world != NULL) ? world->state : NULL;
}

PSYCHE_API const uint8_t* psyche_world_get_archetypes(const PsycheWorld* world) {
    return (world != NULL) ? world->archetype : NULL;
}

PSYCHE_API const float* psyche_world_get_trust(const PsycheWorld* world) {
    return (world != NULL) ? world->trust_alpha : NULL;
}

PSYCHE_API const float* psyche_world_get_traits(const PsycheWorld* world) {
    return (world != NULL) ? world->traits : NULL;
}

PSYCHE_API PsycheStatus psyche_world_get_hawkes_buffers(
    const PsycheWorld* world,
    PsycheHawkesBuffers* out_buffers
) {
    if (world == NULL || out_buffers == NULL) return PSYCHE_ERR_NULL_ARG;
    out_buffers->panic = world->hawkes_panic;
    out_buffers->outrage = world->hawkes_outrage;
    return PSYCHE_OK;
}

PSYCHE_API const float* psyche_world_get_dwell_timers(const PsycheWorld* world) {
    return (world != NULL) ? world->dwell_timer : NULL;
}

PSYCHE_API PsycheStatus psyche_world_get_stats(
    const PsycheWorld* world,
    PsycheWorldStats* out_stats
) {
    if (world == NULL || out_stats == NULL) return PSYCHE_ERR_NULL_ARG;
    *out_stats = world->stats;
    return PSYCHE_OK;
}

/* Human-readable label helpers */
PSYCHE_API const char* psyche_status_string(PsycheStatus status) {
    switch (status) {
        case PSYCHE_OK:                    return "OK";
        case PSYCHE_ERR_NULL_ARG:          return "Null argument";
        case PSYCHE_ERR_INVALID_ARG:       return "Invalid argument";
        case PSYCHE_ERR_IO:                return "I/O error";
        case PSYCHE_ERR_OUT_OF_MEMORY:     return "Out of memory";
        case PSYCHE_ERR_BAD_MAGIC:         return "Bad pack magic";
        case PSYCHE_ERR_BAD_VERSION:       return "Unsupported pack version";
        case PSYCHE_ERR_BAD_SIZE:          return "Unexpected pack size";
        case PSYCHE_ERR_BAD_CRC:           return "CRC-32 mismatch";
        case PSYCHE_ERR_BAD_DIMS:          return "Dimension signature mismatch";
        case PSYCHE_ERR_BAD_SECTION:       return "Invalid section header";
        case PSYCHE_ERR_NON_FINITE:        return "Non-finite parameter value";
        case PSYCHE_ERR_INVALID_PARAM:     return "Parameter constraint violation";
        case PSYCHE_ERR_HAWKES_UNSTABLE:   return "Hawkes spectral radius >= 0.85";
        case PSYCHE_ERR_CAPACITY_EXCEEDED: return "Capacity exceeded";
        default:                           return "Unknown error";
    }
}

PSYCHE_API const char* psyche_state_name(PsycheBehaviorState state) {
    switch (state) {
        case PSYCHE_STATE_ROUTINE_IDLE:      return "ROUTINE_IDLE";
        case PSYCHE_STATE_ALERT_SUSPICIOUS:  return "ALERT_SUSPICIOUS";
        case PSYCHE_STATE_FLEE_DEFENSIVE:    return "FLEE_DEFENSIVE";
        case PSYCHE_STATE_HOSTILE_CONFRONT:  return "HOSTILE_CONFRONT";
        case PSYCHE_STATE_SOCIAL_ALTRUISTIC: return "SOCIAL_ALTRUISTIC";
        default:                             return "UNKNOWN_STATE";
    }
}

PSYCHE_API const char* psyche_archetype_name(PsycheArchetype archetype) {
    switch (archetype) {
        case PSYCHE_ARCHETYPE_CIVILIAN: return "CIVILIAN";
        case PSYCHE_ARCHETYPE_GUARD:    return "GUARD";
        case PSYCHE_ARCHETYPE_MERCHANT: return "MERCHANT";
        case PSYCHE_ARCHETYPE_OUTLAW:   return "OUTLAW";
        default:                        return "UNKNOWN_ARCHETYPE";
    }
}

PSYCHE_API const char* psyche_event_name(PsycheEventType event_type) {
    switch (event_type) {
        case PSYCHE_EVENT_THEFT:        return "THEFT";
        case PSYCHE_EVENT_VIOLENCE:     return "VIOLENCE";
        case PSYCHE_EVENT_GIFT:         return "GIFT";
        case PSYCHE_EVENT_EXPLOSION:    return "EXPLOSION";
        case PSYCHE_EVENT_RUMOR:        return "RUMOR";
        case PSYCHE_EVENT_GREETING:     return "GREETING";
        case PSYCHE_EVENT_WEAPON_DRAWN: return "WEAPON_DRAWN";
        default:                        return "UNKNOWN_EVENT";
    }
}
