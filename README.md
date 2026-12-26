# psyche-pop-engine (v1.1)

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Core: C99](https://img.shields.io/badge/Core-Pure%20C99-00599C.svg)
![Release: v1.1.0](https://img.shields.io/badge/Release-v1.1.0-10b981.svg)

`psyche-pop-engine` is a tiny, zero-LLM C99 psychology and crowd brain for video game NPCs. It ships with a 7.08 KB calibrated parameter pack and simulates 5,000 NPCs in 0.015 ms per 60 Hz frame on a single CPU thread with zero per-tick heap allocations, ready to drop into Unity, Godot, Unreal, or Python.

![psyche-pop-engine live crowd contagion demo](docs/assets/contagion_demo.gif)

### What It Does
- **Personality and moods:** Generates correlated Big Five traits per archetype and updates continuous Pleasure, Arousal, and Dominance states over time.
- **Trust and memory:** Tracks each NPC's belief about the player as a Dirichlet distribution, with emotional spikes fading slower than minor events.
- **Crowd panic and gossip:** Spreads panic, outrage, and sharp reputation shifts across nearby same-faction neighbors in linear `O(N)` time, then calms back down.
- **Zero-LLM bark routing:** Pairs cleanly with the optional 2.28 KB int8 ONNX micro-bark router to pick pre-written RPG lines in ~18 microseconds.

### Where It Fits
- **Open-world RPGs:** Towns where crimes, gifts, and rumors ripple across civilians, guards, merchants, and outlaws.
- **Stealth games:** Guard suspicion, dwell cooldowns, and alert states that react to witnessed threats and word of mouth.
- **City builders and colony sims:** Thousands of autonomous agents with circadian moods and stable CPU cost.
- **Handheld and indie games:** Ships as a 120.5 KB C99 library with no heavy dependencies or GPU requirements.
- **Behavioral crowd simulations:** Seed-deterministic runs and bit-exact binary save/load snapshots for repeatable experiments.

Author: Tanveer (`TanveerD1`)  
License: MIT

---

## Measured Benchmarks (v1.1, This Machine)

Measured single-threaded with `tests/benchmark_c_kernel.c` against `runtime_core/build/psyche.dll` (C99, `-std=c99 -Wall -Wextra -Wpedantic -O3`, zero warnings) and `artifacts/default_human_prior.bin`:

| Artifact | Size | Budget |
| --- | ---: | ---: |
| `runtime_core/build/psyche.dll` | **120.50 KB** (123,392 B) | < 150 KB |
| `artifacts/default_human_prior.bin` | **7.08 KB** (7,252 B) | < 500 KB |
| `examples/micro_bark_router/artifacts/bark_router.onnx` (optional) | **2.28 KB** (int8 quantized) | < 2 MB |

| NPCs | 60 Hz frame tick | 10 Hz fast tick | 1 Hz burst call | Arena RAM | Process RSS | Per-tick alloc |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.0032 ms (309.1M/s) | 0.0198 ms (50.5M/s) | 0.2190 ms | 0.45 MB | 4.30 MB | 0 B |
| **5,000** | **0.0150 ms (333.4M/s)** | **0.0922 ms (54.3M/s)** | 0.9002 ms | **2.63 MB** | **5.41 MB** | **0 B** |
| 10,000 | 0.0283 ms (353.2M/s) | 0.1877 ms (53.3M/s) | 1.7736 ms | 5.26 MB | 6.17 MB | 0 B |

- Even with Thompson sampling, spatial faction gossip, and binary snapshot support active, 5,000 NPCs step in **0.0150 ms** on a 60 Hz game loop and **0.0922 ms** on a full 10 Hz tick (more than 5x faster than the 0.5 ms budget).
- Scaling from 1,000 to 10,000 NPCs is linear (`O(N)`).

---

## What Is New in v1.1

1. **Thompson Sampling for Uncertain Decisions:** Zero-allocation Marsaglia-Tsang Gamma/Dirichlet sampler driven by `Xoshiro256**`. NPCs draw $\tilde{\mathbf{p}}_i \sim \text{Dirichlet}(\boldsymbol{\alpha}_i)$ inside the 1 Hz IO-HMM loop so uncertain NPCs act cautiously while experienced NPCs converge decisively. Toggle via `psyche_world_set_thompson_sampling(world, 0/1)`.
2. **Gossip & Faction Reputation Propagation:** Reuses the `O(1)` spatial hash to pass damped player-trust pseudo-counts (`w_gossip = 0.12 <= 0.15`, concentration capped at `sum(alpha) <= 50.0`) from salient non-fleeing NPCs to nearby same-faction and allied neighbors. Toggle via `psyche_world_set_gossip_enabled(world, 0/1)`.
3. **Binary World Save / Load Snapshots (`"PSYS"` v1):** Little-endian, CRC-32 verified snapshots capturing all SoA arrays, PRNG state, accumulators, feature toggles, and queued events. Saving mid-sim, loading into a fresh world, and stepping 100 ticks produces bit-identical states.
4. **`PSIS-LOO` & `WAIC` Model Comparison:** `offline_calibration/02_fit_ou_dynamics.py` fits both the Hierarchical OU model and a Naive Static baseline on the same ESM panel and logs `az.compare(...)` + WAIC into `artifacts/calibration_report.json`.
5. **Executed Walkthrough Notebook:** [notebooks/empirical_walkthrough.ipynb](notebooks/empirical_walkthrough.ipynb) ships pre-executed with embedded plots (Big Five heatmaps, NUTS trace and rank plots, `PSIS-LOO`/`WAIC` comparison, PPC ACF curves, and a live 500-NPC C99 robbery demo).
6. **Optional Micro-Bark Router:** [examples/micro_bark_router/](examples/micro_bark_router/) trains and exports a **2.28 KB** int8-quantized ONNX MLP that selects lore-safe RPG barks in ~18 microseconds per query (with a pure-NumPy fallback). Completely decoupled from `runtime_core/`.

---

## 10-Line Python Quickstart

```python
from psyche_py import Archetype, EventType, ParamPack, PsycheWorld

pack = ParamPack.from_file("artifacts/default_human_prior.bin")
world = PsycheWorld(max_npcs=5000, pack=pack, seed=42)
world.spawn_population(4000, Archetype.CIVILIAN, 100.0, 100.0)
world.spawn_population(1000, Archetype.GUARD, 100.0, 100.0)
world.inject_event(EventType.EXPLOSION, x=50.0, y=50.0, radius=30.0, intensity=1.5)
world.step(dt_seconds=0.1, time_of_day_hours=14.0)
snapshot = world.save_state()                  # bit-exact "PSYS" snapshot
world.load_state(snapshot)                     # restore into any world
```

---

## Engine Integration Snippets

### C99
```c
#include "psyche.h"

PsycheParamPack* pack = NULL;
psyche_pack_load_file("default_human_prior.bin", &pack);
PsycheWorld* world = psyche_world_create(5000, pack, 42);
psyche_world_set_thompson_sampling(world, 1);
psyche_world_set_gossip_enabled(world, 1);
psyche_world_spawn_population(world, 5000, PSYCHE_ARCHETYPE_CIVILIAN, 100.0f, 100.0f);
psyche_world_inject_event(world, PSYCHE_EVENT_EXPLOSION, 50.0f, 50.0f, 30.0f, 1.5f);
psyche_world_step(world, 1.0f / 60.0f, 14.0f);
psyche_world_save_file(world, "save_slot_0.psys");
```

### Unity (C# P/Invoke)
Copy `psyche.dll` (or `libpsyche.so` / `libpsyche.dylib`) into `Assets/Plugins/` and add `bindings/csharp/PsycheEngine.cs`:
```csharp
using var pack = new PsychePack(Application.streamingAssetsPath + "/default_human_prior.bin");
using var world = new PsycheWorld(5000, pack, 42UL);
world.SetThompsonSampling(true);
world.SetGossipEnabled(true);
world.SpawnPopulation(5000, PsycheArchetype.Civilian, 100f, 100f);
world.Step(Time.deltaTime, 14f);
byte[] snapshot = world.SaveState();
```

### Godot 4 (GDScript)
Pair `bindings/godot/psyche_bridge.gd` with a thin GDExtension wrapper exposing `PsycheNative`:
```gdscript
var bridge := PsycheBridge.new()
add_child(bridge)
bridge.set_thompson_sampling(true)
bridge.set_gossip_enabled(true)
bridge.step(delta)
var snap: PackedByteArray = bridge.save_state()
```

---

## Offline Empirical Calibration & Model Comparison

Full metrics live in `artifacts/calibration_report.json` (`default_human_prior.bin` format unchanged at **7,252 bytes**):

| Dataset / Stage | Status | Key Metric |
| --- | --- | --- |
| OpenPsychometrics IPIP-FFM | **Real download** (`is_fallback: false`) | `n = 50,000`, Ledoit-Wolf shrinkage `0.000988` |
| JULIELab EmoBank | **Real download** (`is_fallback: false`) | `n = 10,062` mapped from `[1, 5]` to `[-1, 1]` |
| Longitudinal ESM & Trust Game | Literature-calibrated panel (`flags = 4`) | Kuppens et al. (2010), Oravecz et al. (2011), Berg et al. (1995) |
| Hierarchical OU (PyMC NUTS) | Converged (`pymc_nuts_numba`) | `max_rhat = 1.00262`, `min_ess = 497.8`, `divergences = 0` |
| IO-HMM Regimes | Holdout evaluated | Log-likelihood `-0.8621` vs static Markov `-1.1297` |
| Spatial Hawkes Contagion | Subcritical gate passed | `spectral_radius = 0.75508` (cap `< 0.85`), `beta = [0.6, 0.6]` |
| Posterior Predictive Check | 200 NPCs over 7 days | `acf_rmse = 0.1063`, panic subsided `2.100 -> 0.0275` in 30 s |

### `PSIS-LOO` & `WAIC` Comparison (`n = 3,600` observations)

| Model | `ELPD_LOO` | `p_LOO` | `ELPD_diff` | `SE` | Weight | `WAIC` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Hierarchical OU** | **1,670.0** | 119.4 | 0.0 | 43.0 | **1.000** | **-3,344.9** |
| Naive Static Baseline | -1,120.0 | 5.9 | -2,800.0 | 41.0 | 0.000 | 2,246.7 |

---

## Repository Layout

```text
psyche-pop-engine/
  LICENSE
  README.md
  pyproject.toml
  schema/param_pack_v1.md
  offline_calibration/
    datasets/           # Big Five, EmoBank, and ESM/Trust loaders
    01_fit_population_traits.py
    02_fit_ou_dynamics.py
    03_fit_hmm_regimes.py
    04_fit_hawkes_trust.py
    05_ppc_validation.py
    compile_pack.py
  artifacts/
    default_human_prior.bin
    calibration_report.json
  runtime_core/
    CMakeLists.txt
    include/psyche.h
    src/                # psyche_prng.h, psyche_spatial.h, psyche_pack.c, psyche_world.c
  bindings/
    python/psyche_py/
    csharp/PsycheEngine.cs
    godot/psyche_bridge.gd
  notebooks/
    build_walkthrough_notebook.py
    empirical_walkthrough.ipynb
  examples/micro_bark_router/
    train_export_bark_router.py
    demo_barks.py
  population_lab/app.py
  tests/
    test_binary_contract.py
    test_math_invariants.py
    benchmark_c_kernel.c
```

---

## Build, Test, and Run

```powershell
# Build C99 shared library with Zig (or use CMake for GCC/Clang/MSVC)
python -m ziglang cc -std=c99 -O3 -DNDEBUG -DPSYCHE_BUILD_SHARED -Wall -Wextra -Wpedantic -s -shared `
  -Iruntime_core/include runtime_core/src/psyche_pack.c runtime_core/src/psyche_world.c `
  -o runtime_core/build/psyche.dll

# Run tests and C benchmark
pytest tests/ -v
.\runtime_core\build\benchmark_c_kernel.exe artifacts\default_human_prior.bin

# Run optional micro-bark router demo
python examples/micro_bark_router/train_export_bark_router.py
python examples/micro_bark_router/demo_barks.py

# Launch interactive Population Lab (with Thompson, Gossip, and Save/Load controls)
streamlit run population_lab/app.py
```
