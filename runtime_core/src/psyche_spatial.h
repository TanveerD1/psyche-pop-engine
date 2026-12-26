#ifndef PSYCHE_SPATIAL_H
#define PSYCHE_SPATIAL_H

/*
 * O(1) stamp-tagged fixed-grid spatial hash table for linear-time crowd
 * contagion. Zero per-tick heap allocations and zero full-table clears.
 */

#include <stdint.h>
#include <string.h>

typedef struct PsycheSpatialCell {
    int32_t  key_x;
    int32_t  key_y;
    uint32_t stamp;
    uint32_t count;
    uint32_t active_idx;
    float    emit_panic;
    float    emit_outrage;
    float    nb_panic;
    float    nb_outrage;
} PsycheSpatialCell;

/* Per-occupied-cell accumulator for damped faction-aware gossip propagation. */
typedef struct PsycheGossipCell {
    float sum_p[4][4];     /* [src_faction][trust_channel] */
    float emitters[4];     /* [src_faction] salient emitter count */
    float nb_mean_p[4][4]; /* [src_faction][trust_channel] 3x3 weighted mean */
    float nb_weight[4];    /* [src_faction] 3x3 weighted salient emitter total */
} PsycheGossipCell;

typedef struct PsycheSpatialGrid {
    PsycheSpatialCell* cells;
    uint32_t*          active_slots;
    uint32_t*          npc_slots;
    uint32_t           table_mask;
    uint32_t           table_size;
    uint32_t           max_npcs;
    uint32_t           active_count;
    uint32_t           current_stamp;
    float              inv_cell_size;
} PsycheSpatialGrid;

static uint32_t psyche_next_pow2_u32(uint32_t x) {
    if (x <= 64u) return 64u;
    x--;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1u;
}

static uint32_t psyche_hash_cell(int32_t cx, int32_t cy) {
    uint32_t ux = (uint32_t)cx * 0x8DA6B343u;
    uint32_t uy = (uint32_t)cy * 0xD8163841u;
    uint32_t h = ux ^ uy;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    return h;
}

static void psyche_spatial_clear(PsycheSpatialGrid* grid) {
    grid->active_count = 0u;
    grid->current_stamp++;
    if (grid->current_stamp == 0u) {
        memset(grid->cells, 0, (size_t)grid->table_size * sizeof(PsycheSpatialCell));
        grid->current_stamp = 1u;
    }
}

/* Finds or inserts cell (cx, cy) and returns its slot index. */
static uint32_t psyche_spatial_insert(
    PsycheSpatialGrid* grid,
    int32_t cx,
    int32_t cy,
    float emit_p,
    float emit_o
) {
    const uint32_t mask = grid->table_mask;
    const uint32_t stamp = grid->current_stamp;
    uint32_t slot = psyche_hash_cell(cx, cy) & mask;

    for (uint32_t probe = 0u; probe <= mask; ++probe) {
        PsycheSpatialCell* c = &grid->cells[slot];
        if (c->stamp != stamp) {
            c->key_x = cx;
            c->key_y = cy;
            c->stamp = stamp;
            c->count = 1u;
            c->active_idx = grid->active_count;
            c->emit_panic = emit_p;
            c->emit_outrage = emit_o;
            c->nb_panic = 0.0f;
            c->nb_outrage = 0.0f;
            if (grid->active_count < grid->max_npcs) {
                grid->active_slots[grid->active_count++] = slot;
            }
            return slot;
        }
        if (c->key_x == cx && c->key_y == cy) {
            c->count++;
            c->emit_panic += emit_p;
            c->emit_outrage += emit_o;
            return slot;
        }
        slot = (slot + 1u) & mask;
    }
    return 0u;
}

/* Read-only O(1) lookup for neighboring cell; returns NULL if empty this tick. */
static const PsycheSpatialCell* psyche_spatial_find(
    const PsycheSpatialGrid* grid,
    int32_t cx,
    int32_t cy
) {
    const uint32_t mask = grid->table_mask;
    const uint32_t stamp = grid->current_stamp;
    uint32_t slot = psyche_hash_cell(cx, cy) & mask;

    for (uint32_t probe = 0u; probe <= mask; ++probe) {
        const PsycheSpatialCell* c = &grid->cells[slot];
        if (c->stamp != stamp) {
            return NULL;
        }
        if (c->key_x == cx && c->key_y == cy) {
            return c;
        }
        slot = (slot + 1u) & mask;
    }
    return NULL;
}

/*
 * Aggregates 3x3 Moore neighborhood emissions for every occupied cell.
 * Runs in O(num_active_cells), which is tiny for crowded game arenas.
 */
static void psyche_spatial_aggregate_neighbors(PsycheSpatialGrid* grid, float k_eff) {
    static const float k_weights[3][3] = {
        { 0.25f, 0.50f, 0.25f },
        { 0.50f, 1.00f, 0.50f },
        { 0.25f, 0.50f, 0.25f }
    };

    const uint32_t n_active = grid->active_count;
    for (uint32_t a = 0u; a < n_active; ++a) {
        const uint32_t slot = grid->active_slots[a];
        PsycheSpatialCell* self = &grid->cells[slot];
        const int32_t cx = self->key_x;
        const int32_t cy = self->key_y;

        float sum_p = 0.0f;
        float sum_o = 0.0f;
        float sum_cnt = 0.0f;

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const float w = k_weights[dy + 1][dx + 1];
                if (dx == 0 && dy == 0) {
                    sum_p += self->emit_panic * w;
                    sum_o += self->emit_outrage * w;
                    sum_cnt += (float)self->count * w;
                } else {
                    const PsycheSpatialCell* nb = psyche_spatial_find(grid, cx + dx, cy + dy);
                    if (nb != NULL) {
                        sum_p += nb->emit_panic * w;
                        sum_o += nb->emit_outrage * w;
                        sum_cnt += (float)nb->count * w;
                    }
                }
            }
        }

        /* Holling Type-II saturation bounded strictly by calibrated k_eff. */
        const float norm = (sum_cnt > 0.0f) ? (k_eff / (k_eff + sum_cnt)) : 0.0f;
        self->nb_panic = sum_p * norm;
        self->nb_outrage = sum_o * norm;
    }
}

/*
 * Aggregates 3x3 Moore neighborhood salient gossip beliefs per source faction.
 * Operates strictly over occupied cells (active_count).
 */
static void psyche_spatial_aggregate_gossip(
    const PsycheSpatialGrid* grid,
    PsycheGossipCell* gcells
) {
    static const float k_weights[3][3] = {
        { 0.25f, 0.50f, 0.25f },
        { 0.50f, 1.00f, 0.50f },
        { 0.25f, 0.50f, 0.25f }
    };

    const uint32_t n_active = grid->active_count;
    for (uint32_t a = 0u; a < n_active; ++a) {
        const uint32_t slot = grid->active_slots[a];
        const PsycheSpatialCell* self = &grid->cells[slot];
        PsycheGossipCell* dst = &gcells[self->active_idx];
        const int32_t cx = self->key_x;
        const int32_t cy = self->key_y;

        float acc_p[4][4];
        float acc_w[4];
        memset(acc_p, 0, sizeof(acc_p));
        memset(acc_w, 0, sizeof(acc_w));

        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const float w = k_weights[dy + 1][dx + 1];
                const PsycheSpatialCell* nb = (dx == 0 && dy == 0)
                    ? self
                    : psyche_spatial_find(grid, cx + dx, cy + dy);
                if (nb == NULL) {
                    continue;
                }
                const PsycheGossipCell* src = &gcells[nb->active_idx];
                for (uint32_t f = 0u; f < 4u; ++f) {
                    if (src->emitters[f] <= 0.0f) {
                        continue;
                    }
                    acc_w[f] += src->emitters[f] * w;
                    acc_p[f][0] += src->sum_p[f][0] * w;
                    acc_p[f][1] += src->sum_p[f][1] * w;
                    acc_p[f][2] += src->sum_p[f][2] * w;
                    acc_p[f][3] += src->sum_p[f][3] * w;
                }
            }
        }

        for (uint32_t f = 0u; f < 4u; ++f) {
            dst->nb_weight[f] = acc_w[f];
            if (acc_w[f] > 1e-6f) {
                const float inv = 1.0f / acc_w[f];
                dst->nb_mean_p[f][0] = acc_p[f][0] * inv;
                dst->nb_mean_p[f][1] = acc_p[f][1] * inv;
                dst->nb_mean_p[f][2] = acc_p[f][2] * inv;
                dst->nb_mean_p[f][3] = acc_p[f][3] * inv;
            } else {
                dst->nb_mean_p[f][0] = 0.0f;
                dst->nb_mean_p[f][1] = 0.0f;
                dst->nb_mean_p[f][2] = 0.0f;
                dst->nb_mean_p[f][3] = 0.0f;
            }
        }
    }
}

#endif /* PSYCHE_SPATIAL_H */
