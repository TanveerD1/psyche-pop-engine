/*
 * Safe little-endian binary parser and validator for param_pack_v1 (.bin).
 * Implements all validation rules in schema/param_pack_v1.md.
 */

#include "psyche_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t read_u16_le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t* p) {
    uint64_t lo = (uint64_t)read_u32_le(p);
    uint64_t hi = (uint64_t)read_u32_le(p + 4);
    return lo | (hi << 32);
}

static float read_f32_le(const uint8_t* p) {
    uint32_t u = read_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

static int is_finite_f32(float x) {
    return isfinite(x);
}

static int read_f32_array(const uint8_t** cursor, float* dst, size_t count) {
    const uint8_t* p = *cursor;
    for (size_t i = 0; i < count; ++i) {
        float v = read_f32_le(p + i * 4u);
        if (!is_finite_f32(v)) {
            return 0;
        }
        dst[i] = v;
    }
    *cursor = p + count * 4u;
    return 1;
}

PSYCHE_API uint32_t psyche_crc32(const uint8_t* data, size_t len) {
    if (data == NULL && len > 0u) {
        return 0u;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static PsycheStatus validate_pack_semantics(const PsycheParamPack* pack) {
    /* Lower-triangular + positive diagonal checks for Cholesky factors */
    for (uint32_t r = 0; r < PSYCHE_TRAIT_DIM; ++r) {
        if (pack->pop_trait_cholesky[r * PSYCHE_TRAIT_DIM + r] <= 0.0f) {
            return PSYCHE_ERR_INVALID_PARAM;
        }
        for (uint32_t c = r + 1u; c < PSYCHE_TRAIT_DIM; ++c) {
            if (pack->pop_trait_cholesky[r * PSYCHE_TRAIT_DIM + c] != 0.0f) {
                return PSYCHE_ERR_INVALID_PARAM;
            }
        }
    }
    for (uint32_t r = 0; r < PSYCHE_PAD_DIM; ++r) {
        if (pack->ou_sigma_cholesky[r * PSYCHE_PAD_DIM + r] <= 0.0f) {
            return PSYCHE_ERR_INVALID_PARAM;
        }
        if (pack->trait_to_theta_offdiag[r * PSYCHE_PAD_DIM + r] != 0.0f) {
            return PSYCHE_ERR_INVALID_PARAM;
        }
        for (uint32_t c = r + 1u; c < PSYCHE_PAD_DIM; ++c) {
            if (pack->ou_sigma_cholesky[r * PSYCHE_PAD_DIM + c] != 0.0f) {
                return PSYCHE_ERR_INVALID_PARAM;
            }
        }
    }

    if (pack->ou_hours_per_sim_second <= 0.0f ||
        pack->theta_diag_min <= 0.0f ||
        pack->theta_diag_max < pack->theta_diag_min ||
        pack->pad_soft_clamp_scale <= 0.0f) {
        return PSYCHE_ERR_INVALID_PARAM;
    }

    for (uint32_t e = 0; e < PSYCHE_EVENT_COUNT; ++e) {
        if (pack->event_default_radius[e] <= 0.0f) {
            return PSYCHE_ERR_INVALID_PARAM;
        }
        for (uint32_t j = 0; j < PSYCHE_TRUST_DIM; ++j) {
            if (pack->event_trust_evidence[e * PSYCHE_TRUST_DIM + j] < 0.0f) {
                return PSYCHE_ERR_INVALID_PARAM;
            }
        }
    }

    for (uint32_t s = 0; s < PSYCHE_STATE_COUNT; ++s) {
        if (pack->hmm_min_dwell_seconds[s] < 0.0f) {
            return PSYCHE_ERR_INVALID_PARAM;
        }
        for (uint32_t c = 0; c < PSYCHE_HAWKES_CHANNELS; ++c) {
            if (pack->hawkes_state_emission[s * PSYCHE_HAWKES_CHANNELS + c] < 0.0f) {
                return PSYCHE_ERR_INVALID_PARAM;
            }
        }
    }
    if (pack->hmm_temperature <= 0.05f) {
        return PSYCHE_ERR_INVALID_PARAM;
    }

    for (uint32_t c = 0; c < PSYCHE_HAWKES_CHANNELS; ++c) {
        if (pack->hawkes_decay_beta[c] <= 0.0f) {
            return PSYCHE_ERR_INVALID_PARAM;
        }
        for (uint32_t d = 0; d < PSYCHE_HAWKES_CHANNELS; ++d) {
            if (pack->hawkes_alpha_exc[c * PSYCHE_HAWKES_CHANNELS + d] < 0.0f) {
                return PSYCHE_ERR_INVALID_PARAM;
            }
        }
    }

    if (pack->hawkes_radius <= 0.0f ||
        pack->hawkes_max_intensity <= 0.0f ||
        pack->hawkes_ref_neighbor_density <= 0.0f ||
        pack->memory_decay_rate < 0.0f ||
        pack->memory_arousal_retention < 0.0f ||
        pack->peak_arousal_decay_rate < 0.0f ||
        pack->reserved_0 != 0.0f) {
        return PSYCHE_ERR_INVALID_PARAM;
    }

    if (fabsf(pack->hawkes_spectral_radius_cap - PSYCHE_MAX_HAWKES_SPECTRAL_RADIUS) > 1e-5f) {
        return PSYCHE_ERR_HAWKES_UNSTABLE;
    }
    if (pack->info.hawkes_spectral_radius < 0.0f ||
        pack->info.hawkes_spectral_radius >= PSYCHE_MAX_HAWKES_SPECTRAL_RADIUS) {
        return PSYCHE_ERR_HAWKES_UNSTABLE;
    }

    return PSYCHE_OK;
}

PSYCHE_API PsycheStatus psyche_pack_load_memory(
    const uint8_t* buffer,
    size_t size_bytes,
    PsycheParamPack** out_pack
) {
    if (buffer == NULL || out_pack == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    *out_pack = NULL;

    if (size_bytes != PSYCHE_PACK_TOTAL_BYTES) {
        return PSYCHE_ERR_BAD_SIZE;
    }

    if (buffer[0] != PSYCHE_PACK_MAGIC_0 ||
        buffer[1] != PSYCHE_PACK_MAGIC_1 ||
        buffer[2] != PSYCHE_PACK_MAGIC_2 ||
        buffer[3] != PSYCHE_PACK_MAGIC_3) {
        return PSYCHE_ERR_BAD_MAGIC;
    }

    const uint16_t ver_major = read_u16_le(buffer + 0x04);
    const uint16_t ver_minor = read_u16_le(buffer + 0x06);
    const uint32_t hdr_size = read_u32_le(buffer + 0x08);
    const uint32_t pay_size = read_u32_le(buffer + 0x0C);
    const uint32_t pay_crc = read_u32_le(buffer + 0x10);
    const uint32_t flags = read_u32_le(buffer + 0x14);
    const uint32_t sec_count = read_u32_le(buffer + 0x18);
    const uint32_t sig1 = read_u32_le(buffer + 0x1C);
    const float rho = read_f32_le(buffer + 0x20);
    const uint32_t sig2 = read_u32_le(buffer + 0x24);
    const uint64_t ts_utc = read_u64_le(buffer + 0x28);

    if (ver_major != PSYCHE_PACK_VERSION_MAJOR) {
        return PSYCHE_ERR_BAD_VERSION;
    }
    if (hdr_size != PSYCHE_PACK_HEADER_BYTES || pay_size != PSYCHE_PACK_PAYLOAD_BYTES) {
        return PSYCHE_ERR_BAD_SIZE;
    }
    if (sec_count != PSYCHE_PACK_SEC_COUNT) {
        return PSYCHE_ERR_BAD_SECTION;
    }
    if (sig1 != PSYCHE_DIMS_SIG_1 || sig2 != PSYCHE_DIMS_SIG_2) {
        return PSYCHE_ERR_BAD_DIMS;
    }
    if ((flags & ~(uint32_t)PSYCHE_FLAG_VALID_MASK) != 0u) {
        return PSYCHE_ERR_INVALID_PARAM;
    }
    if (!is_finite_f32(rho)) {
        return PSYCHE_ERR_NON_FINITE;
    }
    if (rho < 0.0f || rho >= PSYCHE_MAX_HAWKES_SPECTRAL_RADIUS) {
        return PSYCHE_ERR_HAWKES_UNSTABLE;
    }

    const uint32_t computed_crc = psyche_crc32(buffer + PSYCHE_PACK_HEADER_BYTES, pay_size);
    if (computed_crc != pay_crc) {
        return PSYCHE_ERR_BAD_CRC;
    }

    PsycheParamPack* pack = (PsycheParamPack*)calloc(1u, sizeof(PsycheParamPack));
    if (pack == NULL) {
        return PSYCHE_ERR_OUT_OF_MEMORY;
    }

    pack->info.version_major = ver_major;
    pack->info.version_minor = ver_minor;
    pack->info.payload_crc32 = pay_crc;
    pack->info.flags = flags;
    pack->info.total_bytes = (uint32_t)size_bytes;
    pack->info.hawkes_spectral_radius = rho;
    pack->info.build_timestamp_utc = ts_utc;
    memcpy(pack->info.pack_name, buffer + 0x30, 16u);
    pack->info.pack_name[15] = '\0';

    const uint8_t* cur = buffer + PSYCHE_PACK_HEADER_BYTES;

    /* Section 1 */
    if (read_u32_le(cur) != PSYCHE_PACK_SEC1_ID ||
        read_u32_le(cur + 4) != PSYCHE_PACK_SEC1_BYTES) {
        free(pack);
        return PSYCHE_ERR_BAD_SECTION;
    }
    cur += PSYCHE_PACK_SEC_HDR_BYTES;

    int ok = 1;
    ok &= read_f32_array(&cur, pack->pop_trait_mean, 5u);
    ok &= read_f32_array(&cur, pack->pop_trait_cholesky, 25u);
    ok &= read_f32_array(&cur, pack->copula_icdf_table, 1280u);
    ok &= read_f32_array(&cur, pack->archetype_trait_shift, 20u);
    ok &= read_f32_array(&cur, pack->trait_to_base_pad_W, 15u);
    ok &= read_f32_array(&cur, pack->trait_to_base_pad_b, 3u);
    ok &= read_f32_array(&cur, pack->trait_to_theta_diag_W, 15u);
    ok &= read_f32_array(&cur, pack->trait_to_theta_diag_b, 3u);
    ok &= read_f32_array(&cur, pack->trait_to_theta_offdiag, 9u);
    ok &= read_f32_array(&cur, pack->trait_to_contagion_W, 5u);
    ok &= read_f32_array(&cur, &pack->trait_to_contagion_b, 1u);
    ok &= read_f32_array(&cur, pack->trait_to_trust_lr_W, 5u);
    ok &= read_f32_array(&cur, &pack->trait_to_trust_lr_b, 1u);
    ok &= read_f32_array(&cur, pack->trait_to_trust_prior_W, 20u);
    ok &= read_f32_array(&cur, pack->trait_to_trust_prior_b, 4u);
    ok &= read_f32_array(&cur, pack->archetype_trust_prior_shift, 16u);
    if (!ok) {
        free(pack);
        return PSYCHE_ERR_NON_FINITE;
    }

    /* Section 2 */
    if (read_u32_le(cur) != PSYCHE_PACK_SEC2_ID ||
        read_u32_le(cur + 4) != PSYCHE_PACK_SEC2_BYTES) {
        free(pack);
        return PSYCHE_ERR_BAD_SECTION;
    }
    cur += PSYCHE_PACK_SEC_HDR_BYTES;

    ok &= read_f32_array(&cur, pack->ou_sigma_cholesky, 9u);
    ok &= read_f32_array(&cur, &pack->ou_hours_per_sim_second, 1u);
    ok &= read_f32_array(&cur, &pack->theta_diag_min, 1u);
    ok &= read_f32_array(&cur, &pack->theta_diag_max, 1u);
    ok &= read_f32_array(&cur, &pack->pad_soft_clamp_scale, 1u);
    ok &= read_f32_array(&cur, pack->circadian_pad_weights, 6u);
    ok &= read_f32_array(&cur, pack->event_base_jump, 21u);
    ok &= read_f32_array(&cur, pack->event_trait_mod, 105u);
    ok &= read_f32_array(&cur, pack->event_default_radius, 7u);
    ok &= read_f32_array(&cur, pack->event_emergency_threshold, 7u);
    ok &= read_f32_array(&cur, pack->event_hawkes_inject, 14u);
    ok &= read_f32_array(&cur, pack->event_trust_evidence, 28u);
    if (!ok) {
        free(pack);
        return PSYCHE_ERR_NON_FINITE;
    }

    /* Section 3 */
    if (read_u32_le(cur) != PSYCHE_PACK_SEC3_ID ||
        read_u32_le(cur + 4) != PSYCHE_PACK_SEC3_BYTES) {
        free(pack);
        return PSYCHE_ERR_BAD_SECTION;
    }
    cur += PSYCHE_PACK_SEC_HDR_BYTES;

    ok &= read_f32_array(&cur, pack->hmm_transition_bias, 25u);
    ok &= read_f32_array(&cur, pack->hmm_pad_weights, 15u);
    ok &= read_f32_array(&cur, pack->hmm_circadian_weights, 10u);
    ok &= read_f32_array(&cur, pack->hmm_hawkes_weights, 10u);
    ok &= read_f32_array(&cur, pack->hmm_trust_weights, 20u);
    ok &= read_f32_array(&cur, pack->hmm_trait_weights, 25u);
    ok &= read_f32_array(&cur, pack->hmm_archetype_bias, 20u);
    ok &= read_f32_array(&cur, pack->hmm_min_dwell_seconds, 5u);
    ok &= read_f32_array(&cur, &pack->hmm_temperature, 1u);
    if (!ok) {
        free(pack);
        return PSYCHE_ERR_NON_FINITE;
    }

    /* Section 4 */
    if (read_u32_le(cur) != PSYCHE_PACK_SEC4_ID ||
        read_u32_le(cur + 4) != PSYCHE_PACK_SEC4_BYTES) {
        free(pack);
        return PSYCHE_ERR_BAD_SECTION;
    }
    cur += PSYCHE_PACK_SEC_HDR_BYTES;

    ok &= read_f32_array(&cur, pack->hawkes_decay_beta, 2u);
    ok &= read_f32_array(&cur, pack->hawkes_alpha_exc, 4u);
    ok &= read_f32_array(&cur, &pack->hawkes_radius, 1u);
    ok &= read_f32_array(&cur, &pack->hawkes_max_intensity, 1u);
    ok &= read_f32_array(&cur, pack->hawkes_state_emission, 10u);
    ok &= read_f32_array(&cur, pack->hawkes_pad_feedback, 6u);
    ok &= read_f32_array(&cur, &pack->hawkes_spectral_radius_cap, 1u);
    ok &= read_f32_array(&cur, &pack->hawkes_ref_neighbor_density, 1u);
    ok &= read_f32_array(&cur, &pack->memory_decay_rate, 1u);
    ok &= read_f32_array(&cur, &pack->memory_arousal_retention, 1u);
    ok &= read_f32_array(&cur, &pack->peak_arousal_decay_rate, 1u);
    ok &= read_f32_array(&cur, &pack->reserved_0, 1u);
    if (!ok) {
        free(pack);
        return PSYCHE_ERR_NON_FINITE;
    }

    if ((size_t)(cur - buffer) != PSYCHE_PACK_TOTAL_BYTES) {
        free(pack);
        return PSYCHE_ERR_BAD_SIZE;
    }

    const PsycheStatus sem = validate_pack_semantics(pack);
    if (sem != PSYCHE_OK) {
        free(pack);
        return sem;
    }

    *out_pack = pack;
    return PSYCHE_OK;
}

PSYCHE_API PsycheStatus psyche_pack_load_file(
    const char* path,
    PsycheParamPack** out_pack
) {
    if (path == NULL || out_pack == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    *out_pack = NULL;

    FILE* fp = fopen(path, "rb");
    if (fp == NULL) {
        return PSYCHE_ERR_IO;
    }

    uint8_t stack_buf[PSYCHE_PACK_TOTAL_BYTES];
    size_t n_read = fread(stack_buf, 1u, PSYCHE_PACK_TOTAL_BYTES, fp);
    int extra_byte = fgetc(fp);
    fclose(fp);

    if (n_read != PSYCHE_PACK_TOTAL_BYTES || extra_byte != EOF) {
        return PSYCHE_ERR_BAD_SIZE;
    }

    return psyche_pack_load_memory(stack_buf, n_read, out_pack);
}

PSYCHE_API void psyche_pack_destroy(PsycheParamPack* pack) {
    free(pack);
}

PSYCHE_API PsycheStatus psyche_pack_get_info(
    const PsycheParamPack* pack,
    PsychePackInfo* out_info
) {
    if (pack == NULL || out_info == NULL) {
        return PSYCHE_ERR_NULL_ARG;
    }
    *out_info = pack->info;
    return PSYCHE_OK;
}
