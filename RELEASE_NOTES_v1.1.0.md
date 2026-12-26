# Release Notes: `psyche-pop-engine` v1.1.0

MIT-licensed, zero-LLM NPC psychology and crowd-behavior engine written in pure C99, calibrated on real OpenPsychometrics IPIP-FFM Big Five (`n = 50,000`) and JULIELab EmoBank (`n = 10,062`) datasets.

Author: Tanveer (`TanveerD1`)

## What Is Included in v1.1.0

- **Thompson Sampling for Uncertain Decisions:** Zero-allocation Marsaglia-Tsang Gamma/Dirichlet sampler driven by `Xoshiro256**` inside the 1 Hz IO-HMM transition loop. Toggle via `psyche_world_set_thompson_sampling(world, 0/1)`.
- **O(1) Gossip & Faction Reputation Propagation:** Reuses the stamp-tagged fixed-grid spatial hash to propagate sharp player-trust shifts to nearby same-faction and allied neighbors (`w_gossip = 0.12 <= 0.15`, bounded total concentration `sum(alpha) <= 50.0`). Toggle via `psyche_world_set_gossip_enabled(world, 0/1)`.
- **Bit-Exact Binary Save / Load Snapshots (`"PSYS"` v1):** Little-endian, CRC-32 verified serialization covering all SoA arrays, PRNG state, accumulators, toggles, and queued events. Loading a snapshot into a fresh world and stepping 100 ticks produces bit-identical PAD, trust, Hawkes, and HMM states.
- **`PSIS-LOO` & `WAIC` Validation:** Hierarchical Bayesian OU model beats the naive static baseline by `+2,800 ELPD_LOO` (`1670.0` vs `-1120.0`, `WAIC -3344.9` vs `2246.7`, `max_rhat = 1.00262`, `min_ess = 497.8`, `0` divergences).
- **Executed Empirical Walkthrough Notebook:** `notebooks/empirical_walkthrough.ipynb` ships pre-executed with 5 embedded figures (Big Five correlation check, NUTS traces/ranks, `PSIS-LOO`/`WAIC` comparison, PAD ACF PPC, and a live 500-NPC robbery demo).
- **Optional Micro-Bark Router (2.28 KB ONNX):** Strictly decoupled int8-quantized ONNX MLP in `examples/micro_bark_router/` routing 32 lore-safe RPG barks in ~18 microseconds per query with a pure-NumPy fallback.

## Measured Single-Thread Benchmarks (This Machine)

| NPCs | 60 Hz frame tick | 10 Hz fast tick | Arena RAM | Process RSS | Per-tick alloc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.0032 ms (309.1M/s) | 0.0198 ms (50.5M/s) | 0.45 MB | 4.30 MB | 0 B |
| **5,000** | **0.0150 ms (333.4M/s)** | **0.0922 ms (54.3M/s)** | **2.63 MB** | **5.41 MB** | **0 B** |
| 10,000 | 0.0283 ms (353.2M/s) | 0.1877 ms (53.3M/s) | 5.26 MB | 6.17 MB | 0 B |

## Verification

- `pytest tests/ -v`: **20/20 passed**
- C99 compile flags: `-std=c99 -Wall -Wextra -Wpedantic -O3` (zero warnings)
- Hawkes stability gate: `rho(G) = 0.75508 < 0.85`

## Attached Prebuilt Assets

- `psyche.dll` (120.50 KB, Windows x64 C99 shared library)
- `default_human_prior.bin` (7.08 KB, CRC-32 `0x34DD9BD9`, empirical parameter pack v1.0)
- `bark_router.onnx` (2.28 KB, optional int8-quantized ONNX micro-bark router)
