"""Interactive Population Lab for psyche-pop-engine.

Runs directly against the compiled C99 runtime kernel via psyche_py with
zero-copy NumPy views.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "bindings" / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from psyche_py import Archetype, BehaviorState, EventType, ParamPack, PsycheWorld

PACK_PATH = REPO_ROOT / "artifacts" / "default_human_prior.bin"
AREA_SIZE = 100.0

STATE_LABELS = {
    0: "Routine",
    1: "Alert",
    2: "Flee",
    3: "Hostile",
    4: "Social",
}
STATE_COLORS = {
    0: "#64748b",
    1: "#f59e0b",
    2: "#ef4444",
    3: "#991b1b",
    4: "#10b981",
}
TRAIT_NAMES = ["Openness", "Conscientiousness", "Extraversion", "Agreeableness", "Neuroticism"]
TRUST_NAMES = ["Cooperative", "Neutral", "Deceptive", "Hostile"]
ARCH_NAMES = {
    0: "Civilian",
    1: "Guard",
    2: "Merchant",
    3: "Outlaw",
}


def _init_world(pop_size: int, weights: tuple[float, float, float, float], seed: int) -> None:
    if "pack" not in st.session_state:
        st.session_state["pack"] = ParamPack.from_file(PACK_PATH)
    pack: ParamPack = st.session_state["pack"]

    old_world: PsycheWorld | None = st.session_state.get("world")
    if old_world is not None:
        old_world.close()

    w = PsycheWorld(max_npcs=pop_size, pack=pack, seed=seed)
    total_w = sum(weights)
    if total_w <= 0.0:
        norm = (0.6, 0.15, 0.15, 0.10)
    else:
        norm = tuple(v / total_w for v in weights)

    counts = [int(round(pop_size * frac)) for frac in norm]
    counts[0] += pop_size - sum(counts)
    for arch_idx, cnt in enumerate(counts):
        if cnt > 0:
            w.spawn_population(cnt, Archetype(arch_idx), AREA_SIZE, AREA_SIZE)

    # Settle one tick so telemetry is populated immediately
    w.step(1.0, 12.0)

    st.session_state["world"] = w
    st.session_state["world_config"] = (pop_size, tuple(round(v, 3) for v in weights), seed)
    st.session_state["recent_events"] = []
    st.session_state["pad_history"] = []
    st.session_state["npc_history"] = []
    st.session_state["sim_time"] = 0.0
    _record_history(w, 0)


def _record_history(w: PsycheWorld, npc_id: int) -> None:
    stats = w.stats
    hist = st.session_state["pad_history"]
    hist.append(
        (
            st.session_state["sim_time"],
            stats.mean_pleasure,
            stats.mean_arousal,
            stats.mean_dominance,
            stats.mean_hawkes_panic,
            stats.mean_hawkes_outrage,
        )
    )
    if len(hist) > 120:
        del hist[:-120]

    if w.count > 0:
        nid = min(max(0, npc_id), w.count - 1)
        p, a, d = w.pad
        nhist = st.session_state["npc_history"]
        nhist.append((st.session_state["sim_time"], float(p[nid]), float(a[nid]), float(d[nid])))
        if len(nhist) > 120:
            del nhist[:-120]


def _advance(w: PsycheWorld, steps: int, dt: float, tod: float, npc_id: int) -> None:
    for _ in range(steps):
        w.step(dt, tod)
        w.step_kinematics(dt)
        st.session_state["sim_time"] += dt
        _record_history(w, npc_id)
    # Age contagion wave rings
    kept = []
    for ev in st.session_state["recent_events"]:
        ev["age"] += steps * dt
        if ev["age"] < 15.0:
            kept.append(ev)
    st.session_state["recent_events"] = kept


def _inject(w: PsycheWorld, ev_type: EventType, x: float, y: float, radius: float, intensity: float) -> None:
    w.inject_event(ev_type, x, y, radius, intensity)
    st.session_state["recent_events"].append(
        {"type": ev_type.name, "x": x, "y": y, "radius": radius, "age": 0.0}
    )


def main() -> None:
    st.set_page_config(page_title="psyche-pop-engine Population Lab", layout="wide")
    st.title("psyche-pop-engine Population Lab")
    st.caption("Live crowd psychology simulation backed by the zero-allocation C99 runtime kernel.")

    with st.sidebar:
        st.header("Population")
        pop_size = st.slider("Population size", min_value=100, max_value=5000, value=1200, step=100)
        seed = st.number_input("World seed", min_value=1, max_value=999999, value=42, step=1)
        w_civ = st.slider("Civilian share", 0.0, 1.0, 0.60, 0.05)
        w_grd = st.slider("Guard share", 0.0, 1.0, 0.15, 0.05)
        w_mer = st.slider("Merchant share", 0.0, 1.0, 0.15, 0.05)
        w_out = st.slider("Outlaw share", 0.0, 1.0, 0.10, 0.05)
        tod = st.slider("Time of day (hours)", 0.0, 23.9, 14.0, 0.5)
        sim_dt = st.slider("Step dt (seconds)", 0.1, 2.0, 0.5, 0.1)

        cfg = (pop_size, (round(w_civ, 3), round(w_grd, 3), round(w_mer, 3), round(w_out, 3)), int(seed))
        if "world" not in st.session_state or st.session_state.get("world_config") != cfg:
            _init_world(pop_size, (w_civ, w_grd, w_mer, w_out), int(seed))

        if st.button("Reset World", width="stretch"):
            _init_world(pop_size, (w_civ, w_grd, w_mer, w_out), int(seed))

        st.divider()
        st.header("v1.1 Features")
        use_thompson = st.toggle("Thompson Sampling", value=True)
        use_gossip = st.toggle("Gossip Propagation", value=True)
        w: PsycheWorld = st.session_state["world"]
        w.set_thompson_sampling(use_thompson)
        w.set_gossip_enabled(use_gossip)

        sn1, sn2 = st.columns(2)
        if sn1.button("Save Snapshot", width="stretch"):
            snap = w.save_state()
            st.session_state["saved_snapshot"] = snap
            st.session_state["saved_sim_time"] = st.session_state["sim_time"]
        if sn2.button("Load Snapshot", width="stretch", disabled="saved_snapshot" not in st.session_state):
            w.load_state(st.session_state["saved_snapshot"])
            st.session_state["sim_time"] = st.session_state.get("saved_sim_time", 0.0)
        if "saved_snapshot" in st.session_state:
            st.caption(f"Snapshot ready: {len(st.session_state['saved_snapshot']) / 1024.0:.1f} KB")

        st.divider()
        st.header("Event Injector")
        ev_x = st.slider("Event X", 0.0, AREA_SIZE, 50.0, 1.0)
        ev_y = st.slider("Event Y", 0.0, AREA_SIZE, 50.0, 1.0)
        ev_rad = st.slider("Event radius", 5.0, 60.0, 26.0, 1.0)
        ev_int = st.slider("Event intensity", 0.2, 3.0, 1.4, 0.1)

        inspector_id = st.number_input("Inspect NPC ID", min_value=0, max_value=max(0, w.count - 1), value=0, step=1)

        c1, c2 = st.columns(2)
        if c1.button("Robbery", width="stretch"):
            _inject(w, EventType.THEFT, ev_x, ev_y, ev_rad, ev_int)
            _advance(w, 2, 0.5, tod, int(inspector_id))
        if c2.button("Gift", width="stretch"):
            _inject(w, EventType.GIFT, ev_x, ev_y, ev_rad, ev_int)
            _advance(w, 2, 0.5, tod, int(inspector_id))
        c3, c4 = st.columns(2)
        if c3.button("Explosion", width="stretch"):
            _inject(w, EventType.EXPLOSION, ev_x, ev_y, ev_rad, ev_int)
            _advance(w, 2, 0.5, tod, int(inspector_id))
        if c4.button("Rumor", width="stretch"):
            _inject(w, EventType.RUMOR, ev_x, ev_y, ev_rad, ev_int)
            _advance(w, 2, 0.5, tod, int(inspector_id))

        st.divider()
        s1, s2 = st.columns(2)
        if s1.button("Step (1x)", width="stretch"):
            _advance(w, 1, sim_dt, tod, int(inspector_id))
        if s2.button("Run (10x)", width="stretch"):
            _advance(w, 10, sim_dt, tod, int(inspector_id))

    w = st.session_state["world"]
    pack_info = st.session_state["pack"].info
    stats = w.stats
    step_ms = max(stats.last_step_ms, 1e-4)
    npcs_per_sec = stats.npc_count / (step_ms * 1e-3)
    arena_mb = stats.allocated_bytes / (1024.0 * 1024.0)

    # Engine Telemetry Bar
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("C-Kernel Step", f"{stats.last_step_ms:.3f} ms")
    m2.metric("Throughput", f"{npcs_per_sec / 1e6:.2f}M NPC/s")
    m3.metric("Param Pack", f"{pack_info.total_bytes / 1024.0:.2f} KB")
    m4.metric("Engine RAM", f"{arena_mb:.2f} MB")
    m5.metric("Hawkes rho(G)", f"{pack_info.hawkes_spectral_radius:.3f}")

    # Main visuals
    pos_x, pos_y = w.positions
    pleasure, arousal, dominance = w.pad
    states = w.states
    archetypes = w.archetypes
    traits = w.traits
    trust = w.trust
    hp, ho = w.hawkes

    left, right = st.columns([1.3, 1.0])

    with left:
        st.subheader("2D Town Square")
        fig_map = go.Figure()
        for sid, label in STATE_LABELS.items():
            mask = states == sid
            if np.any(mask):
                fig_map.add_trace(
                    go.Scattergl(
                        x=pos_x[mask],
                        y=pos_y[mask],
                        mode="markers",
                        name=f"{label} ({int(mask.sum())})",
                        marker=dict(size=6, color=STATE_COLORS[sid], opacity=0.8),
                    )
                )
        for ev in st.session_state["recent_events"]:
            theta = np.linspace(0, 2 * np.pi, 48)
            r_ring = ev["radius"] * (0.4 + 0.12 * ev["age"])
            fig_map.add_trace(
                go.Scatter(
                    x=ev["x"] + r_ring * np.cos(theta),
                    y=ev["y"] + r_ring * np.sin(theta),
                    mode="lines",
                    line=dict(color="#ef4444", width=1.5, dash="dot"),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig_map.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis=dict(range=[0, AREA_SIZE], title="X"),
            yaxis=dict(range=[0, AREA_SIZE], title="Y", scaleanchor="x"),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        )
        st.plotly_chart(fig_map, width="stretch")

    with right:
        st.subheader("PAD Phase Space (Pleasure vs. Arousal)")
        fig_pad = go.Figure()
        fig_pad.add_trace(
            go.Scattergl(
                x=pleasure,
                y=arousal,
                mode="markers",
                name="NPCs",
                marker=dict(
                    size=5,
                    color=[STATE_COLORS[int(s)] for s in states],
                    opacity=0.65,
                ),
            )
        )
        hist = st.session_state["pad_history"]
        if len(hist) >= 2:
            fig_pad.add_trace(
                go.Scatter(
                    x=[h[1] for h in hist],
                    y=[h[2] for h in hist],
                    mode="lines+markers",
                    name="Mean trajectory",
                    line=dict(color="#0f172a", width=2.5),
                    marker=dict(size=4),
                )
            )
        fig_pad.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis=dict(range=[-1.05, 1.05], title="Pleasure"),
            yaxis=dict(range=[-1.05, 1.05], title="Arousal"),
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        )
        st.plotly_chart(fig_pad, width="stretch")

    # Individual NPC Inspector
    st.divider()
    nid = min(max(0, int(inspector_id)), max(0, w.count - 1))
    st.subheader(
        f"NPC #{nid} Inspector  |  {ARCH_NAMES[int(archetypes[nid])]}  |  "
        f"State: {STATE_LABELS[int(states[nid])]}  |  "
        f"Hawkes R: [{hp[nid]:.2f}, {ho[nid]:.2f}]"
    )
    i1, i2, i3 = st.columns(3)
    with i1:
        fig_t = go.Figure(
            go.Bar(x=TRAIT_NAMES, y=traits[nid].tolist(), marker_color="#3b82f6")
        )
        fig_t.update_layout(
            title="Big Five Traits (z-score)",
            height=260,
            margin=dict(l=10, r=10, t=35, b=10),
            yaxis=dict(range=[-3.5, 3.5]),
        )
        st.plotly_chart(fig_t, width="stretch")
    with i2:
        alpha_i = trust[nid]
        probs = alpha_i / max(float(alpha_i.sum()), 1e-6)
        fig_b = go.Figure(
            go.Bar(x=TRUST_NAMES, y=probs.tolist(), marker_color="#10b981")
        )
        fig_b.update_layout(
            title="Dirichlet Player-Intent Belief",
            height=260,
            margin=dict(l=10, r=10, t=35, b=10),
            yaxis=dict(range=[0.0, 1.0]),
        )
        st.plotly_chart(fig_b, width="stretch")
    with i3:
        nhist = st.session_state["npc_history"]
        fig_h = go.Figure()
        if nhist:
            ts = [h[0] for h in nhist]
            fig_h.add_trace(go.Scatter(x=ts, y=[h[1] for h in nhist], name="Pleasure"))
            fig_h.add_trace(go.Scatter(x=ts, y=[h[2] for h in nhist], name="Arousal"))
            fig_h.add_trace(go.Scatter(x=ts, y=[h[3] for h in nhist], name="Dominance"))
        fig_h.update_layout(
            title="PAD History",
            height=260,
            margin=dict(l=10, r=10, t=35, b=10),
            yaxis=dict(range=[-1.05, 1.05]),
        )
        st.plotly_chart(fig_h, width="stretch")


if __name__ == "__main__":
    main()
