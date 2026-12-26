"""Live micro-bark router demo wired to the C99 psyche_py runtime kernel.

Injects a theft and a gift into a 200-NPC crowd across all 4 archetypes,
selects lore-safe RPG barks using the int8-quantized ONNX model (or pure-NumPy
fallback if onnxruntime is unavailable), and prints per-query latency in us.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from psyche_py import Archetype, BehaviorState, EventType, ParamPack, PsycheWorld

PACK_PATH = REPO_ROOT / "artifacts" / "default_human_prior.bin"
ONNX_PATH = HERE / "artifacts" / "bark_router.onnx"
NPZ_PATH = HERE / "artifacts" / "bark_router_weights.npz"
BANK_PATH = HERE / "artifacts" / "bark_bank.json"

ARCH_NAMES = {0: "CIVILIAN", 1: "GUARD", 2: "MERCHANT", 3: "OUTLAW"}


class BarkRouter:
    def __init__(self) -> None:
        self.bank = json.loads(BANK_PATH.read_text(encoding="utf-8"))
        self.arch_masks = {}
        for a in range(4):
            self.arch_masks[a] = np.array(
                [0.0 if entry["archetype"] == a else -1e9 for entry in self.bank],
                dtype=np.float32,
            )
        self.sess = None
        try:
            import onnxruntime as ort

            if ONNX_PATH.exists():
                self.sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
                self.backend = f"onnxruntime ({ONNX_PATH.stat().st_size / 1024.0:.2f} KB)"
        except Exception:
            self.sess = None
        if self.sess is None:
            data = np.load(NPZ_PATH, allow_pickle=False)
            self.w1, self.b1, self.w2, self.b2 = data["w1"], data["b1"], data["w2"], data["b2"]
            self.backend = "numpy_fallback"

    def route(self, feature_vec: np.ndarray, archetype: int) -> tuple[dict, float]:
        x = feature_vec.reshape(1, 17).astype(np.float32)
        t0 = time.perf_counter()
        if self.sess is not None:
            scores = self.sess.run(["scores"], {"features": x})[0][0]
        else:
            h = np.maximum(x @ self.w1 + self.b1, 0.0)
            scores = (h @ self.w2 + self.b2)[0]
        idx = int(np.argmax(scores + self.arch_masks[archetype]))
        us = (time.perf_counter() - t0) * 1e6
        return self.bank[idx], us


def build_feature(world: PsycheWorld, npc_id: int) -> np.ndarray:
    st_oh = np.zeros(5, dtype=np.float32)
    st_oh[int(world.states[npc_id])] = 1.0
    p, a, d = world.pad
    alpha = world.trust[npc_id]
    tp = alpha / max(float(alpha.sum()), 1e-6)
    traits = world.traits[npc_id]
    return np.concatenate([st_oh, [p[npc_id], a[npc_id], d[npc_id]], tp, traits]).astype(np.float32)


def print_sample(title: str, world: PsycheWorld, router: BarkRouter, sample_ids: list[int]) -> None:
    print(f"\n=== {title} ===")
    latencies = []
    p, a, d = world.pad
    for nid in sample_ids:
        arch = int(world.archetypes[nid])
        st = BehaviorState(int(world.states[nid])).name
        feat = build_feature(world, nid)
        bark, us = router.route(feat, arch)
        latencies.append(us)
        print(
            f"  NPC#{nid:03d} [{ARCH_NAMES[arch]:8s} | {st:17s} | "
            f"P={p[nid]:+.2f} A={a[nid]:+.2f} D={d[nid]:+.2f}] -> \"{bark['text']}\""
        )
    print(f"  Avg bark routing latency: {np.mean(latencies):.1f} us/query")


def main() -> None:
    router = BarkRouter()
    print(f"Bark router backend: {router.backend}")

    with ParamPack.from_file(PACK_PATH) as pack:
        with PsycheWorld(200, pack, seed=42) as w:
            w.spawn_population(50, Archetype.CIVILIAN, 60.0, 60.0)
            w.spawn_population(50, Archetype.GUARD, 60.0, 60.0)
            w.spawn_population(50, Archetype.MERCHANT, 60.0, 60.0)
            w.spawn_population(50, Archetype.OUTLAW, 60.0, 60.0)
            px, py = w.positions
            # Keep representative NPCs near the square center so they react clearly
            sample_ids = [0, 50, 100, 150]
            px[sample_ids] = 30.0
            py[sample_ids] = 30.0

            w.step(1.0, 12.0)
            print_sample("Baseline Town Square", w, router, sample_ids)

            w.inject_event(EventType.THEFT, 30.0, 30.0, 35.0, 1.8)
            for _ in range(4):
                w.step(1.0, 12.5)
            print_sample("After Robbery / Theft", w, router, sample_ids)

            for _ in range(3):
                w.inject_event(EventType.GIFT, 30.0, 30.0, 40.0, 2.2)
                w.step(1.0, 13.0)
            print_sample("After Generous Gift", w, router, sample_ids)


if __name__ == "__main__":
    main()
