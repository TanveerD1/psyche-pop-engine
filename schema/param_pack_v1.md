# Parameter Pack Binary Specification (`param_pack_v1`)

Format version: **1.0**  
File extension: `.bin` (default artifact: `artifacts/default_human_prior.bin`)  
Author: Tanveer (`TanveerD1`)  
License: MIT

This document defines the exact byte layout shared between the Python offline calibration compiler (`offline_calibration/compile_pack.py`) and the C99 runtime loader (`runtime_core/src/psyche_pack.c`). Both sides must match every offset, type, dimension, and validation rule listed here.

---

## 1. Encoding Rules

- **Byte order:** Little-endian (`<`) for every multi-byte integer and float.
- **Floating-point format:** IEEE-754 binary32 (`float32`), 4 bytes per value.
- **Integer format:** Fixed-width unsigned integers (`uint16`, `uint32`, `uint64`).
- **Array order:** Row-major (C order). For example, `A[3][5]` stores row 0 (`A[0][0..4]`), then row 1, then row 2.
- **Padding:** Zero implicit struct padding. Every field sits immediately after the previous field.
- **Exact size:** **7,252 bytes** total (~7.08 KB). This is well under the 500 KB budget and fits comfortably inside L1 CPU cache.

---

## 2. File Layout Overview

| Region | Offset (dec) | Offset (hex) | Framing | Body Bytes | Total Bytes | `float32` Count |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| File Header | `0` | `0x0000` | none | `64` | `64` | n/a |
| Section 1: Traits & Projection | `64` | `0x0040` | `8` B | `5,708` | `5,716` | `1,427` |
| Section 2: OU + Jump Diffusion | `5,780` | `0x1694` | `8` B | `804` | `812` | `201` |
| Section 3: IO-HMM Regimes | `6,592` | `0x19C0` | `8` B | `524` | `532` | `131` |
| Section 4: Hawkes & Bayesian ToM | `7,124` | `0x1BD4` | `8` B | `120` | `128` | `30` |
| **Total Payload** | `64` | `0x0040` | `32` B | `7,156` | **`7,188`** | **`1,789`** |
| **Total File** | `0` | `0x0000` | `32` B | `7,220` | **`7,252`** | **`1,789`** |

---

## 3. Fixed Dimensions & Enum Indices

Dimension signatures stored in the header prevent mismatched packs from loading silently:

- `dims_sig_1 = 0x07050305` = `traits (5) | (pad (3) << 8) | (states (5) << 16) | (events (7) << 24)`
- `dims_sig_2 = 0x00020404` = `archetypes (4) | (trust (4) << 8) | (hawkes (2) << 16)`

Index orderings:

- **Big Five traits (`5`):** `0: Openness (O)`, `1: Conscientiousness (C)`, `2: Extraversion (E)`, `3: Agreeableness (A)`, `4: Neuroticism (N)`.
- **PAD affect (`3`):** `0: Pleasure (P)`, `1: Arousal (A)`, `2: Dominance (D)`.
- **Archetypes (`4`):** `0: CIVILIAN`, `1: GUARD`, `2: MERCHANT`, `3: OUTLAW`.
- **Behavioral states (`5`):** `0: ROUTINE_IDLE`, `1: ALERT_SUSPICIOUS`, `2: FLEE_DEFENSIVE`, `3: HOSTILE_CONFRONT`, `4: SOCIAL_ALTRUISTIC`.
- **World events (`7`):** `0: EVENT_THEFT`, `1: EVENT_VIOLENCE`, `2: EVENT_GIFT`, `3: EVENT_EXPLOSION`, `4: EVENT_RUMOR`, `5: EVENT_GREETING`, `6: EVENT_WEAPON_DRAWN`.
- **Trust Dirichlet channels (`4`):** `0: COOP`, `1: NEUTRAL`, `2: DECEP`, `3: HOSTILE`.
- **Hawkes channels (`2`):** `0: PANIC`, `1: OUTRAGE`.
- **Circadian harmonics (`2`):** `0: sin(2*pi*t/24)`, `1: cos(2*pi*t/24)`.
- **Copula inverse-CDF knots (`256`):** Uniform quantile grid `u_j = (j + 0.5) / 256` for `j = 0..255`.

---

## 4. File Header (64 bytes, offset `0x0000`..`0x003F`)

Python `struct` format: `<4sHHIIIIIIfIQ16s` (no spaces).

| Offset (hex) | Offset (dec) | Size (B) | Type | Field | Description / Required Value |
| --- | ---: | ---: | --- | --- | --- |
| `0x00` | `0` | `4` | `char[4]` | `magic` | ASCII `"PSYC"` (`50 53 59 43`) |
| `0x04` | `4` | `2` | `uint16` | `version_major` | `1` (breaking layout version) |
| `0x06` | `6` | `2` | `uint16` | `version_minor` | `0` (backward-compatible revision) |
| `0x08` | `8` | `4` | `uint32` | `header_size` | `64` |
| `0x0C` | `12` | `4` | `uint32` | `payload_size` | `7188` |
| `0x10` | `16` | `4` | `uint32` | `payload_crc32` | IEEE 802.3 CRC-32 (reflected poly `0xEDB88320`) over bytes `[64 .. 7252)` |
| `0x14` | `20` | `4` | `uint32` | `flags` | Bit 0: Big5 fallback, Bit 1: EmoBank fallback, Bit 2: ESM/Trust fallback, Bits 3..31: `0` |
| `0x18` | `24` | `4` | `uint32` | `section_count` | `4` |
| `0x1C` | `28` | `4` | `uint32` | `dims_sig_1` | `0x07050305` |
| `0x20` | `32` | `4` | `float32` | `hawkes_spectral_radius` | Calibrated spectral radius `rho(G)`; must satisfy `0.0 <= rho < 0.85` |
| `0x24` | `36` | `4` | `uint32` | `dims_sig_2` | `0x00020404` |
| `0x28` | `40` | `8` | `uint64` | `build_timestamp_utc` | Unix epoch timestamp in seconds when compiled |
| `0x30` | `48` | `16` | `char[16]` | `pack_name` | Null-terminated ASCII identifier, zero-padded (e.g. `"human_prior_v1\0\0"`) |

---

## 5. Section Framing Header (8 bytes)

Every payload section starts with an 8-byte header (`struct` format `<II`):

| Rel Offset | Size (B) | Type | Field | Description |
| ---: | ---: | --- | --- | --- |
| `0` | `4` | `uint32` | `section_id` | `1`, `2`, `3`, or `4` (must appear in strict ascending order) |
| `4` | `4` | `uint32` | `section_bytes` | Byte length of the section body that immediately follows |

---

## 6. Section 1: Population Traits & Projection

- Section header at file offset `64` (`0x0040`): `section_id = 1`, `section_bytes = 5708`
- Body starts at file offset `72` (`0x0048`), length **5,708 bytes** (`1,427` `float32` values)
- Python `struct` format for body: `<1427f`

| Rel Offset (B) | File Offset (B) | Shape | Bytes | Field | Meaning |
| ---: | ---: | --- | ---: | --- | --- |
| `0` | `72` | `[5]` | `20` | `pop_trait_mean` | Empirical Big Five population mean `[O, C, E, A, N]` |
| `20` | `92` | `[5][5]` | `100` | `pop_trait_cholesky` | Lower-triangular Cholesky factor `L_pop` (strict upper triangle = `0`, diag > `0`) |
| `120` | `192` | `[5][256]` | `5,120` | `copula_icdf_table` | Empirical Gaussian Copula marginal inverse-CDF knots at `u_j = (j + 0.5) / 256` |
| `5,240` | `5,312` | `[4][5]` | `80` | `archetype_trait_shift` | Archetype mean shift `mu_archetype` in standardized trait units |
| `5,320` | `5,392` | `[3][5]` | `60` | `trait_to_base_pad_W` | Weight matrix mapping trait vector `z_i` to baseline PAD `mu_i` |
| `5,380` | `5,452` | `[3]` | `12` | `trait_to_base_pad_b` | Bias vector for baseline PAD `mu_i` (runtime clamped to `[-0.6, 0.6]^3`) |
| `5,392` | `5,464` | `[3][5]` | `60` | `trait_to_theta_diag_W` | Weight matrix mapping `z_i` to `log(theta_i,kk)` (hours^-1) |
| `5,452` | `5,524` | `[3]` | `12` | `trait_to_theta_diag_b` | Bias vector for `log(theta_i,kk)` (hours^-1) |
| `5,464` | `5,536` | `[3][3]` | `36` | `trait_to_theta_offdiag` | Off-diagonal OU coupling matrix (diag must be `0`; runtime enforces `sum_{l!=k} |Theta_kl| <= 0.5 * Theta_kk`) |
| `5,500` | `5,572` | `[5]` | `20` | `trait_to_contagion_W` | Weight vector mapping `z_i` to `log(gamma_i)` |
| `5,520` | `5,592` | `[1]` | `4` | `trait_to_contagion_b` | Bias scalar for `log(gamma_i)` (contagion susceptibility `gamma_i > 0`) |
| `5,524` | `5,596` | `[5]` | `20` | `trait_to_trust_lr_W` | Weight vector mapping `z_i` to `log(eta_i)` |
| `5,544` | `5,616` | `[1]` | `4` | `trait_to_trust_lr_b` | Bias scalar for `log(eta_i)` (Bayesian trust learning rate `eta_i > 0`) |
| `5,548` | `5,620` | `[4][5]` | `80` | `trait_to_trust_prior_W` | Weight matrix mapping `z_i` to `log(alpha_0,i)` Dirichlet prior |
| `5,628` | `5,700` | `[4]` | `16` | `trait_to_trust_prior_b` | Bias vector for `log(alpha_0,i)` |
| `5,644` | `5,716` | `[4][4]` | `64` | `archetype_trust_prior_shift` | Per-archetype additive shift on `log(alpha_0,i)` |

Section 1 body ends at file offset `5,780` (`0x1694`).

---

## 7. Section 2: Multivariate OU + Jump Diffusion

- Section header at file offset `5,780` (`0x1694`): `section_id = 2`, `section_bytes = 804`
- Body starts at file offset `5,788` (`0x169C`), length **804 bytes** (`201` `float32` values)
- Python `struct` format for body: `<201f`

| Rel Offset (B) | File Offset (B) | Shape | Bytes | Field | Meaning |
| ---: | ---: | --- | ---: | --- | --- |
| `0` | `5,788` | `[3][3]` | `36` | `ou_sigma_cholesky` | Lower-triangular diffusion factor `Sigma` (hours^-1/2; strict upper triangle = `0`, diag > `0`) |
| `36` | `5,824` | `[1]` | `4` | `ou_hours_per_sim_second` | Conversion factor from `dt_seconds` to calibrated OU hours (e.g. `1/60`) |
| `40` | `5,828` | `[1]` | `4` | `theta_diag_min` | Lower clamp on diagonal mean-reversion rate `theta_i,kk` (`> 0`) |
| `44` | `5,832` | `[1]` | `4` | `theta_diag_max` | Upper clamp on `theta_i,kk` (`>= theta_diag_min`) |
| `48` | `5,836` | `[1]` | `4` | `pad_soft_clamp_scale` | Smooth clamping scale keeping PAD strictly inside `[-1, 1]` (`> 0`) |
| `52` | `5,840` | `[3][2]` | `24` | `circadian_pad_weights` | Baseline PAD shift weights on `[sin(2*pi*t/24), cos(2*pi*t/24)]` |
| `76` | `5,864` | `[7][3]` | `84` | `event_base_jump` | Base PAD appraisal jump `J_k` for each of the 7 event types |
| `160` | `5,948` | `[7][3][5]` | `420` | `event_trait_mod` | Trait-conditioned appraisal modulation tensor multiplying `z_i` |
| `580` | `6,368` | `[7]` | `28` | `event_default_radius` | Default attenuation length scale `r_0` per event (`> 0`) |
| `608` | `6,396` | `[7]` | `28` | `event_emergency_threshold` | Attenuated intensity threshold that overrides HMM dwell cooldown |
| `636` | `6,424` | `[7][2]` | `56` | `event_hawkes_inject` | Direct `[panic, outrage]` Hawkes accumulator injection per event |
| `692` | `6,480` | `[7][4]` | `112` | `event_trust_evidence` | Non-negative Dirichlet evidence weights `[coop, neutral, decep, hostile]` per event |

Section 2 body ends at file offset `6,592` (`0x19C0`).

---

## 8. Section 3: IO-HMM Behavioral Regimes

- Section header at file offset `6,592` (`0x19C0`): `section_id = 3`, `section_bytes = 524`
- Body starts at file offset `6,600` (`0x19C8`), length **524 bytes** (`131` `float32` values)
- Python `struct` format for body: `<131f`

| Rel Offset (B) | File Offset (B) | Shape | Bytes | Field | Meaning |
| ---: | ---: | --- | ---: | --- | --- |
| `0` | `6,600` | `[5][5]` | `100` | `hmm_transition_bias` | Base logits `L_{a->b}` with strong diagonal hysteresis `H_aa` |
| `100` | `6,700` | `[5][3]` | `60` | `hmm_pad_weights` | Target-state logit weights on `[P, A, D]` |
| `160` | `6,760` | `[5][2]` | `40` | `hmm_circadian_weights` | Target-state logit weights on `[sin(2*pi*t/24), cos(2*pi*t/24)]` |
| `200` | `6,800` | `[5][2]` | `40` | `hmm_hawkes_weights` | Target-state logit weights on `[R_panic, R_outrage]` |
| `240` | `6,840` | `[5][4]` | `80` | `hmm_trust_weights` | Target-state logit weights on posterior mean `E[p_i] = alpha_i / sum(alpha_i)` |
| `320` | `6,920` | `[5][5]` | `100` | `hmm_trait_weights` | Target-state logit weights on Big Five vector `z_i` |
| `420` | `7,020` | `[4][5]` | `80` | `hmm_archetype_bias` | Per-archetype additive logit bias on target state |
| `500` | `7,100` | `[5]` | `20` | `hmm_min_dwell_seconds` | Minimum dwell cooldown in seconds per state (`>= 0`) |
| `520` | `7,120` | `[1]` | `4` | `hmm_temperature` | Softmax sampling temperature (`> 0.05`) |

Section 3 body ends at file offset `7,124` (`0x1BD4`).

---

## 9. Section 4: Spatial Hawkes Contagion & Bayesian ToM

- Section header at file offset `7,124` (`0x1BD4`): `section_id = 4`, `section_bytes = 120`
- Body starts at file offset `7,132` (`0x1BDC`), length **120 bytes** (`30` `float32` values)
- Python `struct` format for body: `<30f`

| Rel Offset (B) | File Offset (B) | Shape | Bytes | Field | Meaning |
| ---: | ---: | --- | ---: | --- | --- |
| `0` | `7,132` | `[2]` | `8` | `hawkes_decay_beta` | Exponential decay rates `[beta_panic, beta_outrage]` in s^-1 (`> 0`) |
| `8` | `7,140` | `[2][2]` | `16` | `hawkes_alpha_exc` | 2x2 cross-channel excitation matrix `alpha_exc` (`>= 0`) |
| `24` | `7,156` | `[1]` | `4` | `hawkes_radius` | Spatial hash cell size and contagion radius in world units (`> 0`) |
| `28` | `7,160` | `[1]` | `4` | `hawkes_max_intensity` | Saturation cap on each channel of `R_i` (`> 0`) |
| `32` | `7,164` | `[5][2]` | `40` | `hawkes_state_emission` | Per-state `[panic, outrage]` contagion emission rate (`>= 0`) |
| `72` | `7,204` | `[2][3]` | `24` | `hawkes_pad_feedback` | Linear coupling from `[R_panic, R_outrage]` onto PAD drift per step |
| `96` | `7,228` | `[1]` | `4` | `hawkes_spectral_radius_cap` | Hard stability ceiling stored with pack (must be `0.85`) |
| `100` | `7,232` | `[1]` | `4` | `hawkes_ref_neighbor_density` | Reference effective neighbor count `k_eff` used to compute `rho(G)` (`> 0`) |
| `104` | `7,236` | `[1]` | `4` | `memory_decay_rate` | Base Ebbinghaus Dirichlet decay rate in hours^-1 (`>= 0`) |
| `108` | `7,240` | `[1]` | `4` | `memory_arousal_retention` | Peak-arousal inverse scaling factor `c_A` (`>= 0`) |
| `112` | `7,244` | `[1]` | `4` | `peak_arousal_decay_rate` | Slow exponential decay rate of per-NPC `peak_arousal` trace in hours^-1 (`>= 0`) |
| `116` | `7,248` | `[1]` | `4` | `reserved_0` | Reserved for future minor revisions; must be `0.0` |

Section 4 body ends at file offset `7,252` (`0x1C54`).

---

## 10. Validation Rules (Writer & C99 Loader)

Both `compile_pack.py` and `psyche_pack.c` must enforce every rule below. If any check fails, the loader returns a non-zero `PsycheStatus` error code and allocates no dangling state.

1. **Exact size:** Input buffer length must equal `7252` bytes (and `header_size == 64`, `payload_size == 7188`).
2. **Magic & version:** `magic == "PSYC"`, `version_major == 1`, `section_count == 4`.
3. **Dimension signatures:** `dims_sig_1 == 0x07050305` and `dims_sig_2 == 0x00020404`.
4. **Integrity:** Computed IEEE 802.3 CRC-32 over bytes `[64 .. 7252)` must equal `payload_crc32`.
5. **Section framing:** Sections must appear in order with IDs `(1, 2, 3, 4)` and exact body byte counts `(5708, 804, 524, 120)`.
6. **Finite floats:** Every `float32` in the header and all four sections must be finite (no `NaN`, no `Inf`).
7. **Positivity & structural checks:**
   - `pop_trait_cholesky` and `ou_sigma_cholesky`: diagonal elements `> 0`, strictly upper triangle `== 0`.
   - `trait_to_theta_offdiag`: diagonal elements `== 0`.
   - `ou_hours_per_sim_second > 0`, `theta_diag_min > 0`, `theta_diag_max >= theta_diag_min`, `pad_soft_clamp_scale > 0`.
   - `event_default_radius[k] > 0`, `event_trust_evidence[k][j] >= 0`.
   - `hmm_min_dwell_seconds[s] >= 0`, `hmm_temperature > 0.05`.
   - `hawkes_decay_beta[c] > 0`, `hawkes_alpha_exc[c][d] >= 0`, `hawkes_state_emission[s][c] >= 0`, `hawkes_radius > 0`, `hawkes_max_intensity > 0`, `hawkes_ref_neighbor_density > 0`.
   - `memory_decay_rate >= 0`, `memory_arousal_retention >= 0`, `peak_arousal_decay_rate >= 0`.
   - `reserved_0 == 0.0`.
8. **Hawkes subcriticality gate:** `hawkes_spectral_radius` must satisfy `0.0 <= hawkes_spectral_radius < 0.85` and `hawkes_spectral_radius_cap == 0.85`.
9. **Flag mask:** Only bits `0..2` may be set (`flags & ~0x7u == 0`).

---

## 11. Full Python `struct` Summary

```python
HEADER_FMT = "<4sHHIIIIIIfIQ16s"  # 64 bytes
SEC_HDR_FMT = "<II"                # 8 bytes
SEC1_FMT = "<1427f"                # 5,708 bytes
SEC2_FMT = "<201f"                 # 804 bytes
SEC3_FMT = "<131f"                 # 524 bytes
SEC4_FMT = "<30f"                  # 120 bytes
TOTAL_BYTES = 7252
```
