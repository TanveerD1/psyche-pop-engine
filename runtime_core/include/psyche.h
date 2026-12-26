#ifndef PSYCHE_H
#define PSYCHE_H

/*
 * psyche-pop-engine public C99 ABI (single source of truth).
 * Matches schema/param_pack_v1.md byte-for-byte.
 *
 * Author: Tanveer (GitHub: TanveerD1)
 * License: MIT
 */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Shared library visibility macro
 * ------------------------------------------------------------------------- */
#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(PSYCHE_BUILD_SHARED)
    #define PSYCHE_API __declspec(dllexport)
  #elif defined(PSYCHE_USE_SHARED)
    #define PSYCHE_API __declspec(dllimport)
  #else
    #define PSYCHE_API
  #endif
#elif defined(__GNUC__) && __GNUC__ >= 4
  #define PSYCHE_API __attribute__((visibility("default")))
#else
  #define PSYCHE_API
#endif

/* -------------------------------------------------------------------------
 * Binary contract constants (must match schema/param_pack_v1.md)
 * ------------------------------------------------------------------------- */
#define PSYCHE_PACK_MAGIC_0 0x50u /* 'P' */
#define PSYCHE_PACK_MAGIC_1 0x53u /* 'S' */
#define PSYCHE_PACK_MAGIC_2 0x59u /* 'Y' */
#define PSYCHE_PACK_MAGIC_3 0x43u /* 'C' */

#define PSYCHE_PACK_VERSION_MAJOR 1u
#define PSYCHE_PACK_VERSION_MINOR 0u

#define PSYCHE_PACK_HEADER_BYTES   64u
#define PSYCHE_PACK_SEC_HDR_BYTES  8u
#define PSYCHE_PACK_SEC_COUNT      4u

#define PSYCHE_PACK_SEC1_ID        1u
#define PSYCHE_PACK_SEC2_ID        2u
#define PSYCHE_PACK_SEC3_ID        3u
#define PSYCHE_PACK_SEC4_ID        4u

#define PSYCHE_PACK_SEC1_BYTES     5708u /* 1427 float32 */
#define PSYCHE_PACK_SEC2_BYTES     804u  /* 201  float32 */
#define PSYCHE_PACK_SEC3_BYTES     524u  /* 131  float32 */
#define PSYCHE_PACK_SEC4_BYTES     120u  /* 30   float32 */

#define PSYCHE_PACK_SEC1_FLOATS    1427u
#define PSYCHE_PACK_SEC2_FLOATS    201u
#define PSYCHE_PACK_SEC3_FLOATS    131u
#define PSYCHE_PACK_SEC4_FLOATS    30u

#define PSYCHE_PACK_PAYLOAD_BYTES  7188u /* 4 * 8 + 5708 + 804 + 524 + 120 */
#define PSYCHE_PACK_TOTAL_BYTES    7252u /* 64 + 7188 */

#define PSYCHE_TRAIT_DIM           5u /* O, C, E, A, N */
#define PSYCHE_PAD_DIM             3u /* P, A, D */
#define PSYCHE_ARCHETYPE_COUNT     4u /* CIVILIAN, GUARD, MERCHANT, OUTLAW */
#define PSYCHE_STATE_COUNT         5u /* IDLE, ALERT, FLEE, HOSTILE, SOCIAL */
#define PSYCHE_EVENT_COUNT         7u /* THEFT..WEAPON_DRAWN */
#define PSYCHE_TRUST_DIM           4u /* COOP, NEUTRAL, DECEP, HOSTILE */
#define PSYCHE_HAWKES_CHANNELS     2u /* PANIC, OUTRAGE */
#define PSYCHE_CIRCADIAN_DIM       2u /* sin, cos */
#define PSYCHE_COPULA_KNOTS        256u

#define PSYCHE_DIMS_SIG_1          0x07050305u
#define PSYCHE_DIMS_SIG_2          0x00020404u

#define PSYCHE_SOA_ALIGN           64u
#define PSYCHE_MAX_HAWKES_SPECTRAL_RADIUS 0.85f

/* World snapshot binary format v1.0 ("PSYS") */
#define PSYCHE_SNAP_MAGIC_0        0x50u /* 'P' */
#define PSYCHE_SNAP_MAGIC_1        0x53u /* 'S' */
#define PSYCHE_SNAP_MAGIC_2        0x59u /* 'Y' */
#define PSYCHE_SNAP_MAGIC_3        0x53u /* 'S' */
#define PSYCHE_SNAP_VERSION        1u
#define PSYCHE_SNAP_HEADER_BYTES   128u

/* Multi-rate internal scheduler frequencies (Hz) */
#define PSYCHE_FAST_LOOP_HZ        10.0f
#define PSYCHE_MEDIUM_LOOP_HZ      1.0f
#define PSYCHE_SLOW_LOOP_HZ        0.1f

/* -------------------------------------------------------------------------
 * Enumerations
 * ------------------------------------------------------------------------- */
typedef enum PsycheStatus {
    PSYCHE_OK                     = 0,
    PSYCHE_ERR_NULL_ARG           = -1,
    PSYCHE_ERR_INVALID_ARG        = -2,
    PSYCHE_ERR_IO                 = -3,
    PSYCHE_ERR_OUT_OF_MEMORY      = -4,
    PSYCHE_ERR_BAD_MAGIC          = -5,
    PSYCHE_ERR_BAD_VERSION        = -6,
    PSYCHE_ERR_BAD_SIZE           = -7,
    PSYCHE_ERR_BAD_CRC            = -8,
    PSYCHE_ERR_BAD_DIMS           = -9,
    PSYCHE_ERR_BAD_SECTION        = -10,
    PSYCHE_ERR_NON_FINITE         = -11,
    PSYCHE_ERR_INVALID_PARAM      = -12,
    PSYCHE_ERR_HAWKES_UNSTABLE    = -13,
    PSYCHE_ERR_CAPACITY_EXCEEDED  = -14
} PsycheStatus;

typedef enum PsycheArchetype {
    PSYCHE_ARCHETYPE_CIVILIAN = 0,
    PSYCHE_ARCHETYPE_GUARD    = 1,
    PSYCHE_ARCHETYPE_MERCHANT = 2,
    PSYCHE_ARCHETYPE_OUTLAW   = 3
} PsycheArchetype;

typedef enum PsycheBehaviorState {
    PSYCHE_STATE_ROUTINE_IDLE      = 0,
    PSYCHE_STATE_ALERT_SUSPICIOUS  = 1,
    PSYCHE_STATE_FLEE_DEFENSIVE    = 2,
    PSYCHE_STATE_HOSTILE_CONFRONT  = 3,
    PSYCHE_STATE_SOCIAL_ALTRUISTIC = 4
} PsycheBehaviorState;

typedef enum PsycheEventType {
    PSYCHE_EVENT_THEFT        = 0,
    PSYCHE_EVENT_VIOLENCE     = 1,
    PSYCHE_EVENT_GIFT         = 2,
    PSYCHE_EVENT_EXPLOSION    = 3,
    PSYCHE_EVENT_RUMOR        = 4,
    PSYCHE_EVENT_GREETING     = 5,
    PSYCHE_EVENT_WEAPON_DRAWN = 6
} PsycheEventType;

typedef enum PsycheTrustChannel {
    PSYCHE_TRUST_COOP    = 0,
    PSYCHE_TRUST_NEUTRAL = 1,
    PSYCHE_TRUST_DECEP   = 2,
    PSYCHE_TRUST_HOSTILE = 3
} PsycheTrustChannel;

typedef enum PsycheHawkesChannel {
    PSYCHE_HAWKES_PANIC   = 0,
    PSYCHE_HAWKES_OUTRAGE = 1
} PsycheHawkesChannel;

typedef enum PsychePackFlags {
    PSYCHE_FLAG_BIG5_FALLBACK    = (1u << 0),
    PSYCHE_FLAG_EMOBANK_FALLBACK = (1u << 1),
    PSYCHE_FLAG_ESM_FALLBACK     = (1u << 2),
    PSYCHE_FLAG_VALID_MASK       = 0x7u
} PsychePackFlags;

/* -------------------------------------------------------------------------
 * Opaque handles
 * ------------------------------------------------------------------------- */
typedef struct PsycheParamPack PsycheParamPack;
typedef struct PsycheWorld     PsycheWorld;

/* -------------------------------------------------------------------------
 * Plain-old-data view and telemetry structs
 * ------------------------------------------------------------------------- */
typedef struct PsychePackInfo {
    uint16_t version_major;
    uint16_t version_minor;
    uint32_t payload_crc32;
    uint32_t flags;
    uint32_t total_bytes;
    float    hawkes_spectral_radius;
    uint64_t build_timestamp_utc;
    char     pack_name[16];
} PsychePackInfo;

typedef struct PsychePadBuffers {
    const float* pleasure;  /* length: npc_count, range [-1, 1] */
    const float* arousal;   /* length: npc_count, range [-1, 1] */
    const float* dominance; /* length: npc_count, range [-1, 1] */
} PsychePadBuffers;

typedef struct PsychePositionBuffers {
    float* pos_x; /* writable so host engines can sync NPC transforms with zero copies */
    float* pos_y;
} PsychePositionBuffers;

typedef struct PsycheHawkesBuffers {
    const float* panic;   /* length: npc_count */
    const float* outrage; /* length: npc_count */
} PsycheHawkesBuffers;

typedef struct PsycheWorldStats {
    uint32_t npc_count;
    uint32_t max_npcs;
    uint32_t fast_ticks;
    uint32_t medium_ticks;
    uint32_t slow_ticks;
    uint32_t pending_events;
    uint32_t state_counts[PSYCHE_STATE_COUNT];
    float    mean_pleasure;
    float    mean_arousal;
    float    mean_dominance;
    float    mean_hawkes_panic;
    float    mean_hawkes_outrage;
    float    last_step_ms;
    size_t   allocated_bytes;
} PsycheWorldStats;

/* -------------------------------------------------------------------------
 * Parameter pack API
 * ------------------------------------------------------------------------- */

/* Computes standard IEEE 802.3 CRC-32 (reflected polynomial 0xEDB88320). */
PSYCHE_API uint32_t psyche_crc32(const uint8_t* data, size_t len);

/* Loads and validates a binary parameter pack from a file path. */
PSYCHE_API PsycheStatus psyche_pack_load_file(
    const char* path,
    PsycheParamPack** out_pack
);

/* Loads and validates a binary parameter pack from an in-memory buffer. */
PSYCHE_API PsycheStatus psyche_pack_load_memory(
    const uint8_t* buffer,
    size_t size_bytes,
    PsycheParamPack** out_pack
);

/* Frees a parameter pack loaded by psyche_pack_load_file or psyche_pack_load_memory. */
PSYCHE_API void psyche_pack_destroy(PsycheParamPack* pack);

/* Copies header metadata from a loaded parameter pack into out_info. */
PSYCHE_API PsycheStatus psyche_pack_get_info(
    const PsycheParamPack* pack,
    PsychePackInfo* out_info
);

/* -------------------------------------------------------------------------
 * World lifecycle API
 * ------------------------------------------------------------------------- */

/*
 * Allocates all SoA buffers, spatial hash tables, and event queues up front.
 * psyche_world_step performs zero heap allocations after this returns.
 */
PSYCHE_API PsycheWorld* psyche_world_create(
    uint32_t max_npcs,
    const PsycheParamPack* pack,
    uint64_t seed
);

/* Releases all memory owned by world. Safe to call with NULL. */
PSYCHE_API void psyche_world_destroy(PsycheWorld* world);

/* Clears all spawned NPCs, queued events, accumulators, and reseeds the PRNG. */
PSYCHE_API PsycheStatus psyche_world_reset(PsycheWorld* world, uint64_t seed);

/*
 * Overrides how many calibrated OU hours pass per simulated second.
 * Pass a value > 0; defaults to pack->ou_hours_per_sim_second.
 */
PSYCHE_API PsycheStatus psyche_world_set_time_scale(
    PsycheWorld* world,
    float ou_hours_per_sim_second
);

/* Sets the world arena size used by the optional kinematics helper. */
PSYCHE_API PsycheStatus psyche_world_set_bounds(
    PsycheWorld* world,
    float area_width,
    float area_height
);

/*
 * Toggles Thompson sampling for Dirichlet player-intent beliefs inside the
 * 1 Hz IO-HMM transition loop. Defaults to 1 (enabled).
 */
PSYCHE_API PsycheStatus psyche_world_set_thompson_sampling(
    PsycheWorld* world,
    int enabled
);

PSYCHE_API int psyche_world_get_thompson_sampling(const PsycheWorld* world);

/*
 * Toggles damped spatial faction gossip propagation for player-trust shifts.
 * Defaults to 1 (enabled).
 */
PSYCHE_API PsycheStatus psyche_world_set_gossip_enabled(
    PsycheWorld* world,
    int enabled
);

PSYCHE_API int psyche_world_get_gossip_enabled(const PsycheWorld* world);

/* -------------------------------------------------------------------------
 * Binary world snapshot serialization ("PSYS" v1, little-endian + CRC-32)
 * Zero heap allocations inside save_buffer / load_buffer.
 * ------------------------------------------------------------------------- */

/* Returns the exact byte size needed to serialize world's current state. */
PSYCHE_API size_t psyche_world_snapshot_size(const PsycheWorld* world);

/* Serializes world into out_buf (size >= psyche_world_snapshot_size). Returns PsycheStatus. */
PSYCHE_API int psyche_world_save_buffer(
    const PsycheWorld* world,
    uint8_t* out_buf,
    size_t buf_size
);

/* Restores world from a validated "PSYS" snapshot buffer. Returns PsycheStatus. */
PSYCHE_API int psyche_world_load_buffer(
    PsycheWorld* world,
    const uint8_t* in_buf,
    size_t buf_size
);

/* Convenience file wrappers around save_buffer / load_buffer. Returns PsycheStatus. */
PSYCHE_API int psyche_world_save_file(const PsycheWorld* world, const char* path);
PSYCHE_API int psyche_world_load_file(PsycheWorld* world, const char* path);

/* -------------------------------------------------------------------------
 * Population, event injection, and simulation stepping
 * ------------------------------------------------------------------------- */

/*
 * Spawns count NPCs uniformly across [0, area_width] x [0, area_height]
 * using the archetype's trait shift and the pack's Cholesky/Copula prior.
 */
PSYCHE_API PsycheStatus psyche_world_spawn_population(
    PsycheWorld* world,
    uint32_t count,
    PsycheArchetype archetype,
    float area_width,
    float area_height
);

/*
 * Queues a world event to be absorbed on the next fast-loop tick.
 * radius <= 0 uses the pack's default radius for that event type.
 * Zero heap allocations; drops silently with PSYCHE_ERR_CAPACITY_EXCEEDED if full.
 */
PSYCHE_API PsycheStatus psyche_world_inject_event(
    PsycheWorld* world,
    PsycheEventType type,
    float x,
    float y,
    float radius,
    float intensity
);

/*
 * Advances the simulation using internal multi-rate accumulators:
 *   - Fast loop (10 Hz): spatial hash rebuild, Hawkes contagion, event shocks.
 *   - Medium loop (1 Hz): multivariate OU SDE step and IO-HMM state sampling.
 *   - Slow loop (0.1 Hz): Ebbinghaus Dirichlet decay and circadian shift.
 *
 * Guarantees zero heap allocations during execution.
 * time_of_day_hours is wrapped into [0, 24).
 */
PSYCHE_API PsycheStatus psyche_world_step(
    PsycheWorld* world,
    float dt_seconds,
    float time_of_day_hours
);

/*
 * Optional 2D crowd movement helper for standalone demos and Population Lab.
 * Updates pos_x / pos_y based on each NPC's current behavior state.
 * Game engines managing their own physics/navmesh should skip this and write
 * directly into the buffers returned by psyche_world_get_positions.
 */
PSYCHE_API PsycheStatus psyche_world_step_kinematics(
    PsycheWorld* world,
    float dt_seconds
);

/* -------------------------------------------------------------------------
 * Zero-copy SoA buffer getters
 * Pointers remain valid until psyche_world_destroy is called.
 * ------------------------------------------------------------------------- */

PSYCHE_API uint32_t psyche_world_get_count(const PsycheWorld* world);

PSYCHE_API PsycheStatus psyche_world_get_pad_buffers(
    const PsycheWorld* world,
    PsychePadBuffers* out_buffers
);

PSYCHE_API PsycheStatus psyche_world_get_positions(
    PsycheWorld* world,
    PsychePositionBuffers* out_buffers
);

/* Returns read-only pointer to state[npc_count] (values in 0..PSYCHE_STATE_COUNT-1). */
PSYCHE_API const uint8_t* psyche_world_get_states(const PsycheWorld* world);

/* Returns read-only pointer to archetype[npc_count]. */
PSYCHE_API const uint8_t* psyche_world_get_archetypes(const PsycheWorld* world);

/*
 * Returns read-only pointer to Dirichlet trust buffer of length 4 * npc_count.
 * Layout is NPC-major: trust[i * 4 + channel].
 */
PSYCHE_API const float* psyche_world_get_trust(const PsycheWorld* world);

/*
 * Returns read-only pointer to standardized Big Five traits of length 5 * npc_count.
 * Layout is NPC-major: traits[i * 5 + trait_idx] (O, C, E, A, N).
 */
PSYCHE_API const float* psyche_world_get_traits(const PsycheWorld* world);

PSYCHE_API PsycheStatus psyche_world_get_hawkes_buffers(
    const PsycheWorld* world,
    PsycheHawkesBuffers* out_buffers
);

/* Returns read-only pointer to remaining dwell timers in seconds, length npc_count. */
PSYCHE_API const float* psyche_world_get_dwell_timers(const PsycheWorld* world);

/* Populates summary telemetry and allocation size for profilers and dashboards. */
PSYCHE_API PsycheStatus psyche_world_get_stats(
    const PsycheWorld* world,
    PsycheWorldStats* out_stats
);

/* -------------------------------------------------------------------------
 * Human-readable label helpers
 * ------------------------------------------------------------------------- */

PSYCHE_API const char* psyche_status_string(PsycheStatus status);
PSYCHE_API const char* psyche_state_name(PsycheBehaviorState state);
PSYCHE_API const char* psyche_archetype_name(PsycheArchetype archetype);
PSYCHE_API const char* psyche_event_name(PsycheEventType event_type);

#ifdef __cplusplus
}
#endif

#endif /* PSYCHE_H */
