#ifndef PSYCHE_INTERNAL_H
#define PSYCHE_INTERNAL_H

#include "psyche.h"

/* Unpacked runtime representation of a validated param_pack_v1 binary. */
struct PsycheParamPack {
    PsychePackInfo info;

    /* Section 1: Population Traits & Projection */
    float pop_trait_mean[PSYCHE_TRAIT_DIM];
    float pop_trait_cholesky[PSYCHE_TRAIT_DIM * PSYCHE_TRAIT_DIM];
    float copula_icdf_table[PSYCHE_TRAIT_DIM * PSYCHE_COPULA_KNOTS];
    float archetype_trait_shift[PSYCHE_ARCHETYPE_COUNT * PSYCHE_TRAIT_DIM];
    float trait_to_base_pad_W[PSYCHE_PAD_DIM * PSYCHE_TRAIT_DIM];
    float trait_to_base_pad_b[PSYCHE_PAD_DIM];
    float trait_to_theta_diag_W[PSYCHE_PAD_DIM * PSYCHE_TRAIT_DIM];
    float trait_to_theta_diag_b[PSYCHE_PAD_DIM];
    float trait_to_theta_offdiag[PSYCHE_PAD_DIM * PSYCHE_PAD_DIM];
    float trait_to_contagion_W[PSYCHE_TRAIT_DIM];
    float trait_to_contagion_b;
    float trait_to_trust_lr_W[PSYCHE_TRAIT_DIM];
    float trait_to_trust_lr_b;
    float trait_to_trust_prior_W[PSYCHE_TRUST_DIM * PSYCHE_TRAIT_DIM];
    float trait_to_trust_prior_b[PSYCHE_TRUST_DIM];
    float archetype_trust_prior_shift[PSYCHE_ARCHETYPE_COUNT * PSYCHE_TRUST_DIM];

    /* Section 2: Multivariate OU + Jump Diffusion */
    float ou_sigma_cholesky[PSYCHE_PAD_DIM * PSYCHE_PAD_DIM];
    float ou_hours_per_sim_second;
    float theta_diag_min;
    float theta_diag_max;
    float pad_soft_clamp_scale;
    float circadian_pad_weights[PSYCHE_PAD_DIM * PSYCHE_CIRCADIAN_DIM];
    float event_base_jump[PSYCHE_EVENT_COUNT * PSYCHE_PAD_DIM];
    float event_trait_mod[PSYCHE_EVENT_COUNT * PSYCHE_PAD_DIM * PSYCHE_TRAIT_DIM];
    float event_default_radius[PSYCHE_EVENT_COUNT];
    float event_emergency_threshold[PSYCHE_EVENT_COUNT];
    float event_hawkes_inject[PSYCHE_EVENT_COUNT * PSYCHE_HAWKES_CHANNELS];
    float event_trust_evidence[PSYCHE_EVENT_COUNT * PSYCHE_TRUST_DIM];

    /* Section 3: IO-HMM Behavioral Regimes */
    float hmm_transition_bias[PSYCHE_STATE_COUNT * PSYCHE_STATE_COUNT];
    float hmm_pad_weights[PSYCHE_STATE_COUNT * PSYCHE_PAD_DIM];
    float hmm_circadian_weights[PSYCHE_STATE_COUNT * PSYCHE_CIRCADIAN_DIM];
    float hmm_hawkes_weights[PSYCHE_STATE_COUNT * PSYCHE_HAWKES_CHANNELS];
    float hmm_trust_weights[PSYCHE_STATE_COUNT * PSYCHE_TRUST_DIM];
    float hmm_trait_weights[PSYCHE_STATE_COUNT * PSYCHE_TRAIT_DIM];
    float hmm_archetype_bias[PSYCHE_ARCHETYPE_COUNT * PSYCHE_STATE_COUNT];
    float hmm_min_dwell_seconds[PSYCHE_STATE_COUNT];
    float hmm_temperature;

    /* Section 4: Spatial Hawkes Contagion & Bayesian ToM */
    float hawkes_decay_beta[PSYCHE_HAWKES_CHANNELS];
    float hawkes_alpha_exc[PSYCHE_HAWKES_CHANNELS * PSYCHE_HAWKES_CHANNELS];
    float hawkes_radius;
    float hawkes_max_intensity;
    float hawkes_state_emission[PSYCHE_STATE_COUNT * PSYCHE_HAWKES_CHANNELS];
    float hawkes_pad_feedback[PSYCHE_HAWKES_CHANNELS * PSYCHE_PAD_DIM];
    float hawkes_spectral_radius_cap;
    float hawkes_ref_neighbor_density;
    float memory_decay_rate;
    float memory_arousal_retention;
    float peak_arousal_decay_rate;
    float reserved_0;
};

#endif /* PSYCHE_INTERNAL_H */
