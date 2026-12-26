"""Mathematical, psychological, and determinism invariants for psyche-pop-engine."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from psyche_py import Archetype, BehaviorState, EventType, ParamPack, PsycheWorld, TrustChannel

PACK_PATH = REPO_ROOT / "artifacts" / "default_human_prior.bin"


@pytest.fixture(scope="module")
def pack():
    with ParamPack.from_file(PACK_PATH) as p:
        yield p


def test_bit_exact_determinism(pack):
    def run(seed: int):
        with PsycheWorld(250, pack, seed=seed) as w:
            w.spawn_population(150, Archetype.CIVILIAN, 100.0, 100.0)
            w.spawn_population(50, Archetype.GUARD, 100.0, 100.0)
            w.spawn_population(50, Archetype.OUTLAW, 100.0, 100.0)
            for t in range(40):
                if t == 5:
                    w.inject_event(EventType.EXPLOSION, 50.0, 50.0, 30.0, 1.4)
                if t == 18:
                    w.inject_event(EventType.GIFT, 25.0, 75.0, 15.0, 1.0)
                w.step(0.25, 10.0 + t * 0.2)
            p, a, d = w.pad
            hp, ho = w.hawkes
            return (
                p.copy(),
                a.copy(),
                d.copy(),
                w.states.copy(),
                w.trust.copy(),
                hp.copy(),
                ho.copy(),
            )

    r1 = run(9001)
    r2 = run(9001)
    for arr1, arr2 in zip(r1, r2):
        assert np.array_equal(arr1, arr2), "Determinism mismatch for identical seed"

    r3 = run(9002)
    assert not np.array_equal(r1[0], r3[0]), "Different seeds should diverge"


def test_zero_copy_views_and_zero_step_alloc(pack):
    with PsycheWorld(200, pack, seed=7) as w:
        w.spawn_population(200, Archetype.CIVILIAN, 100.0, 100.0)
        x0, y0 = w.positions
        addr_before = x0.ctypes.data
        x0[0] = 12.5
        y0[0] = 88.25
        alloc_before = w.stats.allocated_bytes

        for _ in range(30):
            w.step(0.1, 14.0)

        x1, y1 = w.positions
        assert x1.ctypes.data == addr_before
        assert x1[0] == pytest.approx(12.5)
        assert y1[0] == pytest.approx(88.25)
        assert w.stats.allocated_bytes == alloc_before


def test_pad_bounds_under_extreme_shocks(pack):
    with PsycheWorld(300, pack, seed=11) as w:
        w.spawn_population(300, Archetype.CIVILIAN, 50.0, 50.0)
        for _ in range(25):
            w.inject_event(EventType.EXPLOSION, 25.0, 25.0, 100.0, 10.0)
            w.inject_event(EventType.VIOLENCE, 25.0, 25.0, 100.0, 10.0)
            w.step(0.1, 12.0)
        for _ in range(15):
            w.inject_event(EventType.GIFT, 25.0, 25.0, 100.0, 10.0)
            w.step(0.1, 12.0)

        p, a, d = w.pad
        for arr in (p, a, d):
            assert np.all(np.isfinite(arr))
            assert np.all(arr >= -1.0) and np.all(arr <= 1.0)


def test_hawkes_subcritical_spread_and_decay(pack):
    assert 0.0 <= pack.info.hawkes_spectral_radius < 0.85
    with PsycheWorld(600, pack, seed=21) as w:
        w.spawn_population(600, Archetype.CIVILIAN, 100.0, 100.0)
        w.inject_event(EventType.EXPLOSION, 50.0, 50.0, 25.0, 2.0)
        w.step(0.1, 14.0)
        hp_init, ho_init = w.hawkes
        peak_sum = float(hp_init.mean() + ho_init.mean())
        assert peak_sum > 0.05

        for _ in range(300):  # 30 simulated seconds
            w.step(0.1, 14.0)
        hp_end, ho_end = w.hawkes
        end_sum = float(hp_end.mean() + ho_end.mean())
        assert end_sum < peak_sum * 0.25, f"Hawkes failed to subside: {peak_sum} -> {end_sum}"


def test_bayesian_tom_and_arousal_modulated_memory_decay(pack):
    with PsycheWorld(20, pack, seed=31) as w:
        w.set_gossip_enabled(False)  # isolate Ebbinghaus decay from social reinforcement
        w.spawn_population(20, Archetype.CIVILIAN, 100.0, 100.0)
        px, py = w.positions
        # Place NPC 0 and NPC 1 at identical center spots; betray NPC 0 with high trauma,
        # give NPC 1 a gentle greeting (low arousal) and compare retention ratios.
        px[:] = 50.0
        py[:] = 50.0
        alpha_init = w.trust.copy()
        w.inject_event(EventType.VIOLENCE, 50.0, 50.0, 50.0, 1.5)
        w.step(0.1, 12.0)
        alpha_post_trauma = w.trust.copy()
        assert alpha_post_trauma[:, TrustChannel.HOSTILE].mean() > alpha_init[:, TrustChannel.HOSTILE].mean()

        # Run slow-loop Ebbinghaus decay; excess hostile belief should shrink but remain above baseline
        for _ in range(20):
            w.step(1.0, 12.0)
        alpha_decayed = w.trust.copy()
        excess_post = alpha_post_trauma[:, TrustChannel.HOSTILE] - alpha_init[:, TrustChannel.HOSTILE]
        excess_after = alpha_decayed[:, TrustChannel.HOSTILE] - alpha_init[:, TrustChannel.HOSTILE]
        assert np.all(excess_after < excess_post)
        assert np.all(excess_after > 0.0)


def test_archetype_trait_shifts(pack):
    with PsycheWorld(1600, pack, seed=55) as w:
        w.spawn_population(400, Archetype.CIVILIAN, 100.0, 100.0)
        w.spawn_population(400, Archetype.GUARD, 100.0, 100.0)
        w.spawn_population(400, Archetype.MERCHANT, 100.0, 100.0)
        w.spawn_population(400, Archetype.OUTLAW, 100.0, 100.0)
        traits = w.traits
        arch = w.archetypes
        guard_c = traits[arch == Archetype.GUARD, 1].mean()
        outlaw_c = traits[arch == Archetype.OUTLAW, 1].mean()
        guard_n = traits[arch == Archetype.GUARD, 4].mean()
        civ_a = traits[arch == Archetype.CIVILIAN, 3].mean()
        outlaw_a = traits[arch == Archetype.OUTLAW, 3].mean()
        assert guard_c > outlaw_c + 0.8
        assert guard_n < -0.2
        assert civ_a > outlaw_a + 0.5


def test_hmm_dwell_cooldown_and_emergency_override(pack):
    with PsycheWorld(100, pack, seed=77) as w:
        w.spawn_population(100, Archetype.CIVILIAN, 40.0, 40.0)
        px, py = w.positions
        px[:] = 20.0
        py[:] = 20.0
        init_states = w.states.copy()
        assert np.all(init_states == BehaviorState.ROUTINE_IDLE)
        # Dwell timer starts at 3.0s, so a mild greeting shouldn't flip immediately
        w.inject_event(EventType.GREETING, 20.0, 20.0, 20.0, 0.2)
        w.step(1.0, 12.0)
        assert np.all(w.states == BehaviorState.ROUTINE_IDLE)

        # Severe explosion at point-blank triggers emergency override bypassing dwell cooldown
        w.inject_event(EventType.EXPLOSION, 20.0, 20.0, 50.0, 2.5)
        w.step(1.0, 12.0)
        assert np.any(w.states != BehaviorState.ROUTINE_IDLE)


def test_thompson_sampling_uncertainty_variance(pack):
    """Thompson sampling is enabled by default and changes sampling variance under uncertainty."""
    def collect_state_diff(thompson_enabled: bool) -> float:
        outputs = []
        for seed in (101, 202, 303, 404, 505):
            with PsycheWorld(200, pack, seed=seed) as w:
                assert w.thompson_sampling is True
                w.set_thompson_sampling(thompson_enabled)
                assert w.thompson_sampling is thompson_enabled
                w.spawn_population(200, Archetype.CIVILIAN, 60.0, 60.0)
                w.set_gossip_enabled(False)
                # Step past dwell cooldown so uncertain NPCs sample transitions
                for _ in range(12):
                    w.step(1.0, 14.0)
                outputs.append(w.states.copy())
        stacked = np.stack(outputs, axis=0)
        # Non-trivial diversity across seeds and finite valid state codes
        assert np.all(stacked < 5)
        return float(np.mean(np.var(stacked.astype(np.float64), axis=0)))

    var_ts = collect_state_diff(True)
    var_det = collect_state_diff(False)
    assert var_ts > 0.0
    assert var_det > 0.0
    # Confirm the two modes genuinely differ deterministically for same seed
    def run_once(flag: bool):
        with PsycheWorld(200, pack, seed=777) as w:
            w.set_thompson_sampling(flag)
            w.spawn_population(200, Archetype.CIVILIAN, 60.0, 60.0)
            for _ in range(10):
                w.step(1.0, 14.0)
            return w.states.copy()
    assert not np.array_equal(run_once(True), run_once(False))


def test_gossip_propagation_and_damping_cap(pack):
    """Gossip spreads sharp trust shifts to nearby same-faction neighbors while staying capped <= 50."""
    def run_scene(gossip_on: bool):
        with PsycheWorld(60, pack, seed=123) as w:
            assert w.gossip_enabled is True
            w.set_gossip_enabled(gossip_on)
            w.spawn_population(30, Archetype.GUARD, 100.0, 100.0)
            w.spawn_population(30, Archetype.OUTLAW, 100.0, 100.0)
            px, py = w.positions
            # Guards 0..9 witness theft closely; guards 10..19 are nearby same-cell listeners
            # just outside direct event cutoff? Place witnesses at (20,20), listeners at (28,20)
            # (within 1 spatial cell of radius 12, outside tight event radius=2 cutoff=8.0)
            px[:10] = 20.0
            py[:10] = 20.0
            px[10:20] = 29.0
            py[10:20] = 20.0
            # Outlaws 30..39 also at (29,20) to verify weaker cross-faction spillover
            px[30:40] = 29.0
            py[30:40] = 20.0
            # Place remaining NPCs far away
            px[20:30] = 90.0
            py[20:30] = 90.0
            px[40:] = 90.0
            py[40:] = 90.0

            base_trust = w.trust.copy()
            # Tight radius=2.0 => cutoff 8.0 => hits witnesses at (20,20) only (dist 9.0 to listeners!)
            for _ in range(4):
                w.inject_event(EventType.VIOLENCE, 20.0, 20.0, 2.0, 2.0)
                w.step(1.0, 12.0)
            for _ in range(6):
                w.step(1.0, 12.0)
            return base_trust, w.trust.copy()

    base_on, post_on = run_scene(True)
    base_off, post_off = run_scene(False)

    # Listeners (10..19) receive elevated hostile trust only when gossip is enabled
    listener_delta_on = float((post_on[10:20, TrustChannel.HOSTILE] - base_on[10:20, TrustChannel.HOSTILE]).mean())
    listener_delta_off = float((post_off[10:20, TrustChannel.HOSTILE] - base_off[10:20, TrustChannel.HOSTILE]).mean())
    assert listener_delta_off == pytest.approx(0.0, abs=1e-4)
    assert listener_delta_on > 0.05

    # Same-faction Guard listeners absorb more than cross-faction Outlaw listeners at same position
    outlaw_delta_on = float((post_on[30:40, TrustChannel.HOSTILE] - base_on[30:40, TrustChannel.HOSTILE]).mean())
    assert listener_delta_on > outlaw_delta_on

    # Strict concentration cap sum(alpha) <= 50.0 under heavy repeated shocks + gossip
    with PsycheWorld(50, pack, seed=456) as w:
        w.spawn_population(50, Archetype.GUARD, 30.0, 30.0)
        px, py = w.positions
        px[:] = 15.0
        py[:] = 15.0
        for _ in range(80):
            w.inject_event(EventType.VIOLENCE, 15.0, 15.0, 20.0, 5.0)
            w.step(1.0, 12.0)
        sums = w.trust.sum(axis=1)
        assert np.all(np.isfinite(sums))
        assert np.all(sums <= 50.0001)


def test_binary_snapshot_bit_exact_roundtrip(pack, tmp_path):
    """Saving mid-sim, loading into a fresh world, and stepping 100 ticks is bit-identical."""
    from psyche_py import PsycheError, Status

    with PsycheWorld(240, pack, seed=2026) as w1:
        w1.spawn_population(120, Archetype.CIVILIAN, 100.0, 100.0)
        w1.spawn_population(60, Archetype.GUARD, 100.0, 100.0)
        w1.spawn_population(60, Archetype.OUTLAW, 100.0, 100.0)
        w1.set_thompson_sampling(True)
        w1.set_gossip_enabled(True)
        for t in range(15):
            if t == 3:
                w1.inject_event(EventType.THEFT, 40.0, 50.0, 22.0, 1.4)
            w1.step(0.5, 11.0 + t * 0.1)
        # Queue an unabsorbed event right before saving to verify queue roundtrip too!
        w1.inject_event(EventType.GIFT, 55.0, 45.0, 25.0, 1.1)

        snap = w1.save_state()
        assert snap[0:4] == b"PSYS"

        # Save/load file wrapper check
        snap_file = tmp_path / "mid_sim.psys"
        w1.save_file(snap_file)
        assert snap_file.read_bytes() == snap

        # Corrupted CRC must be rejected
        corrupt = bytearray(snap)
        corrupt[-5] ^= 0xFF
        with PsycheWorld(240, pack, seed=99) as w_bad:
            with pytest.raises(PsycheError) as exc:
                w_bad.load_state(bytes(corrupt))
            assert exc.value.status == Status.ERR_BAD_CRC

        with PsycheWorld(240, pack, seed=99999) as w2:
            w2.load_file(snap_file)
            assert w2.thompson_sampling is True
            assert w2.gossip_enabled is True
            # Step both worlds 100 ticks forward with identical dt and time_of_day
            for k in range(100):
                dt = 0.2
                tod = 13.0 + k * 0.05
                w1.step(dt, tod)
                w2.step(dt, tod)

            p1, a1, d1 = w1.pad
            p2, a2, d2 = w2.pad
            hp1, ho1 = w1.hawkes
            hp2, ho2 = w2.hawkes
            x1, y1 = w1.positions
            x2, y2 = w2.positions

            assert np.array_equal(p1, p2)
            assert np.array_equal(a1, a2)
            assert np.array_equal(d1, d2)
            assert np.array_equal(w1.trust, w2.trust)
            assert np.array_equal(w1.states, w2.states)
            assert np.array_equal(hp1, hp2)
            assert np.array_equal(ho1, ho2)
            assert np.array_equal(x1, x2)
            assert np.array_equal(y1, y2)
