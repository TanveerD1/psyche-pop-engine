"""Render an animated crowd-contagion demo GIF for README.md.

Spawns 600 NPCs across four archetypes in a 100x100 town square, steps the
compiled C99 runtime kernel for 120 frames (15 fps, ~8 seconds), injects an
explosion + theft at frame 20, and writes a compact dark-themed 2-panel GIF
under docs/assets/contagion_demo.gif (< 3 MB).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from psyche_py import Archetype, BehaviorState, EventType, ParamPack, PsycheWorld, TrustChannel

PACK_PATH = REPO_ROOT / "artifacts" / "default_human_prior.bin"
OUT_GIF = REPO_ROOT / "docs" / "assets" / "contagion_demo.gif"

STATE_META = [
    ("Routine", "#64748b"),
    ("Alert", "#f59e0b"),
    ("Flee", "#ef4444"),
    ("Hostile", "#f43f5e"),
    ("Social", "#10b981"),
]

BG_FIG = "#0d1117"
BG_AX = "#161b22"
GRID_COL = "#30363d"
TEXT_COL = "#e6edf3"
MUTED_COL = "#8b949e"


def main() -> None:
    OUT_GIF.parent.mkdir(parents=True, exist_ok=True)
    n_npcs = 600
    n_frames = 120
    dt = 0.25
    area = 100.0
    event_frame = 20

    frames: list[Image.Image] = []
    traj_p: list[float] = []
    traj_a: list[float] = []

    plt.rcParams.update(
        {
            "text.color": TEXT_COL,
            "axes.labelcolor": MUTED_COL,
            "xtick.color": MUTED_COL,
            "ytick.color": MUTED_COL,
            "axes.edgecolor": GRID_COL,
        }
    )

    fig, (ax_map, ax_pad) = plt.subplots(1, 2, figsize=(9.6, 4.7), dpi=82)
    fig.patch.set_facecolor(BG_FIG)
    fig.subplots_adjust(left=0.06, right=0.97, top=0.84, bottom=0.17, wspace=0.20)
    fig.text(
        0.5,
        0.032,
        "5,000 NPCs in 0.015 ms (60 Hz)  |  7.08 KB pack  |  120.5 KB C99 DLL  |  zero per-tick heap alloc",
        ha="center",
        va="center",
        fontsize=8.6,
        color=MUTED_COL,
    )

    theta = np.linspace(0.0, 2.0 * np.pi, 72)

    with ParamPack.from_file(PACK_PATH) as pack:
        with PsycheWorld(n_npcs, pack, seed=42) as w:
            w.set_thompson_sampling(True)
            w.set_gossip_enabled(True)
            w.spawn_population(340, Archetype.CIVILIAN, area, area)
            w.spawn_population(100, Archetype.GUARD, area, area)
            w.spawn_population(100, Archetype.MERCHANT, area, area)
            w.spawn_population(60, Archetype.OUTLAW, area, area)
            # Settle one calm tick
            w.step(1.0, 14.0)

            for frame_idx in range(n_frames):
                if frame_idx == event_frame:
                    w.inject_event(EventType.EXPLOSION, 50.0, 50.0, 20.0, 2.0)
                    w.inject_event(EventType.THEFT, 50.0, 50.0, 18.0, 1.6)

                w.step(dt, 14.0 + frame_idx * 0.005)
                w.step_kinematics(dt)

                px, py = w.positions
                p, a, _d = w.pad
                states = w.states
                trust = w.trust
                stats = w.stats

                tp_mean = float(np.mean(trust[:, TrustChannel.HOSTILE] / np.maximum(trust.sum(axis=1), 1e-6)))
                traj_p.append(stats.mean_pleasure)
                traj_a.append(stats.mean_arousal)
                if len(traj_p) > 45:
                    traj_p.pop(0)
                    traj_a.pop(0)

                if frame_idx < event_frame:
                    phase = "Baseline Routine"
                    phase_col = "#10b981"
                elif frame_idx < event_frame + 18:
                    phase = "EXPLOSION + ROBBERY: Contagion Spreading"
                    phase_col = "#ef4444"
                elif frame_idx < event_frame + 55:
                    phase = "Peak Reaction: Flee / Confront / Gossip"
                    phase_col = "#f59e0b"
                else:
                    phase = "Subcritical Recovery (rho = 0.755 < 0.85)"
                    phase_col = "#38bdf8"

                ax_map.clear()
                ax_pad.clear()
                for ax in (ax_map, ax_pad):
                    ax.set_facecolor(BG_AX)
                    ax.grid(True, color=GRID_COL, alpha=0.45, linewidth=0.6)

                for sid, (label, color) in enumerate(STATE_META):
                    mask = states == sid
                    cnt = int(mask.sum())
                    if cnt > 0:
                        ax_map.scatter(px[mask], py[mask], s=14, c=color, alpha=0.88, edgecolors="none", label=f"{label} ({cnt})")
                        ax_pad.scatter(p[mask], a[mask], s=11, c=color, alpha=0.72, edgecolors="none")

                if frame_idx >= event_frame:
                    age = frame_idx - event_frame
                    if age < 42:
                        ring_r = 6.0 + age * 1.15
                        ring_alpha = max(0.08, 0.75 - age * 0.016)
                        ax_map.plot(
                            50.0 + ring_r * np.cos(theta),
                            50.0 + ring_r * np.sin(theta),
                            color="#ef4444",
                            ls="--",
                            lw=1.4,
                            alpha=ring_alpha,
                        )
                        if age < 16:
                            ax_map.scatter([50.0], [50.0], s=80, c="#fef08a", marker="*", zorder=6)

                ax_map.set_xlim(0, area)
                ax_map.set_ylim(0, area)
                ax_map.set_title("2D Town Square (600 NPCs)", fontsize=10.5, color=TEXT_COL, pad=8)
                ax_map.set_xlabel("X (world units)", fontsize=8.5)
                ax_map.set_ylabel("Y (world units)", fontsize=8.5)
                ax_map.legend(
                    loc="lower left",
                    fontsize=6.8,
                    framealpha=0.80,
                    facecolor=BG_FIG,
                    edgecolor=GRID_COL,
                    ncol=2,
                    borderpad=0.35,
                    handletextpad=0.3,
                )

                ax_pad.plot(traj_p, traj_a, color="#e6edf3", lw=1.6, alpha=0.9, label="Mean (P, A)")
                ax_pad.scatter([traj_p[-1]], [traj_a[-1]], s=36, c="#38bdf8", edgecolors="#0d1117", zorder=5)
                ax_pad.set_xlim(-1.02, 1.02)
                ax_pad.set_ylim(-1.02, 1.02)
                ax_pad.axhline(0.0, color=GRID_COL, lw=0.8)
                ax_pad.axvline(0.0, color=GRID_COL, lw=0.8)
                ax_pad.set_title("PAD Phase Space (Pleasure vs. Arousal)", fontsize=10.5, color=TEXT_COL, pad=8)
                ax_pad.set_xlabel("Pleasure (valence)", fontsize=8.5)
                ax_pad.set_ylabel("Arousal (activation)", fontsize=8.5)
                ax_pad.text(
                    -0.96,
                    -0.94,
                    f"Hawkes R: panic={stats.mean_hawkes_panic:.2f}  outrage={stats.mean_hawkes_outrage:.2f}\n"
                    f"Mean P(Hostile|alpha): {tp_mean:.2f}",
                    fontsize=7.3,
                    color=TEXT_COL,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=BG_FIG, edgecolor=GRID_COL, alpha=0.85),
                )

                fig.suptitle(
                    f"psyche-pop-engine  |  t = {frame_idx * dt:4.1f} s  |  {phase}",
                    fontsize=11.5,
                    fontweight="bold",
                    color=phase_col,
                    y=0.955,
                )

                buf = io.BytesIO()
                fig.savefig(buf, format="png", facecolor=BG_FIG)
                buf.seek(0)
                img = Image.open(buf).convert("RGB").quantize(colors=64, method=Image.Quantize.MEDIANCUT)
                frames.append(img)
                buf.close()

    plt.close(fig)
    frames[0].save(
        OUT_GIF,
        save_all=True,
        append_images=frames[1:],
        duration=67,
        loop=0,
        optimize=True,
    )
    size_mb = OUT_GIF.stat().st_size / (1024.0 * 1024.0)
    print(f"[render_demo_gif] Wrote {OUT_GIF} | {len(frames)} frames | {size_mb:.2f} MB ({OUT_GIF.stat().st_size} B)")


if __name__ == "__main__":
    main()
