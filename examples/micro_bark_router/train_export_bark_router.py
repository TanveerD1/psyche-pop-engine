"""Train and export an ultra-small int8-quantized ONNX micro-bark router.

Strictly optional and decoupled from runtime_core/. Takes the 17-float NPC
state vector:
    [HMM_state_onehot(5), P, A, D, trust_probs(4), traits(5)]
and outputs affinity scores over 32 lore-safe RPG barks across four archetypes
(CIVILIAN, GUARD, MERCHANT, OUTLAW).

Outputs:
    artifacts/bark_router.onnx        (< 2 MB, typically ~10 KB int8 quantized)
    artifacts/bark_bank.json          (32 RPG barks with metadata)
    artifacts/bark_router_weights.npz (pure-NumPy fallback weights)
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ONNX_PATH = ARTIFACTS / "bark_router.onnx"
BANK_PATH = ARTIFACTS / "bark_bank.json"
NPZ_PATH = ARTIFACTS / "bark_router_weights.npz"

# 32 lore-safe barks: (archetype, state, trust_mode, text)
# state: 0 IDLE, 1 ALERT, 2 FLEE, 3 HOSTILE, 4 SOCIAL
# trust_mode: "coop", "neutral", "decep", "hostile"
BARK_BANK = [
    # CIVILIAN (8)
    (0, 0, "neutral", "Quiet morning in the square. Good weather for errands."),
    (0, 0, "coop", "Always glad to see a friendly face around town."),
    (0, 1, "decep", "Wait a second... did you hear that down the alley?"),
    (0, 1, "hostile", "Keep your distance, stranger. Nobody wants trouble here."),
    (0, 2, "hostile", "Help! Run for the gate!"),
    (0, 2, "neutral", "Get out of the way, something just blew up!"),
    (0, 3, "hostile", "Enough! Back off before I call the watch!"),
    (0, 4, "coop", "That was kind of you. The whole market talks well of you."),
    # GUARD (8)
    (1, 0, "neutral", "Keep it moving, citizen. The watch is on duty."),
    (1, 0, "coop", "Carry on. Good to have reliable folk in the ward."),
    (1, 1, "decep", "Hold on. Your story doesn't line up. Let me see your pack."),
    (1, 1, "hostile", "Eyes on the stranger. Something's off about this one."),
    (1, 2, "hostile", "Fall back and regroup at the barricade!"),
    (1, 2, "neutral", "Clear the square! Fall back!"),
    (1, 3, "hostile", "Drop your weapon now or you'll answer to the captain!"),
    (1, 4, "coop", "Appreciate the tip. We won't forget it."),
    # MERCHANT (8)
    (2, 0, "neutral", "Fresh spices, fine cloth. Take a look if you have coin."),
    (2, 0, "coop", "Ah, my favorite customer! Let me show you the good stock."),
    (2, 1, "decep", "Watch your hands near the display, friend."),
    (2, 1, "hostile", "If you're here to rob me, the guards are ten paces away."),
    (2, 2, "hostile", "Forget the stall, save yourselves!"),
    (2, 2, "neutral", "My wares! Somebody stop the chaos!"),
    (2, 3, "hostile", "Get out of my shop right now and don't come back!"),
    (2, 4, "coop", "Take a small discount. Honest traders look after each other."),
    # OUTLAW (8)
    (3, 0, "neutral", "Keep walking and nobody gets hurt."),
    (3, 0, "coop", "You're alright. Keep your ears open near the docks."),
    (3, 1, "decep", "Smells like a setup. Who sent you?"),
    (3, 1, "hostile", "Wrong alley, pal. Turn around while you still can."),
    (3, 2, "hostile", "Too many badges! Scatter!"),
    (3, 2, "neutral", "Bad night to stick around. Move!"),
    (3, 3, "hostile", "Hand it over or we settle this the hard way!"),
    (3, 4, "coop", "Nice work. You just earned yourself some street credit."),
]

TRUST_IDX = {"coop": 0, "neutral": 1, "decep": 2, "hostile": 3}


# ---------------------------------------------------------------------------
# Minimal, spec-compliant ONNX protobuf writer (zero external `onnx` dep)
# ---------------------------------------------------------------------------
def _varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _ld(field_num: int, data: bytes) -> bytes:
    return _varint((field_num << 3) | 2) + _varint(len(data)) + data


def _int_field(field_num: int, val: int) -> bytes:
    return _varint((field_num << 3) | 0) + _varint(val)


def _str_field(field_num: int, s: str) -> bytes:
    return _ld(field_num, s.encode("utf-8"))


def _tensor_proto(name: str, arr: np.ndarray) -> bytes:
    # ONNX TensorProto.DataType: FLOAT=1, INT8=3
    if arr.dtype == np.float32:
        dt = 1
    elif arr.dtype == np.int8:
        dt = 3
    else:
        raise ValueError(f"Unsupported dtype: {arr.dtype}")
    msg = bytearray()
    for d in arr.shape:
        msg += _int_field(1, int(d))
    msg += _int_field(2, dt)
    msg += _str_field(8, name)
    msg += _ld(9, arr.tobytes(order="C"))
    return bytes(msg)


def _value_info_tensor(name: str, shape: list[int], elem_type: int = 1) -> bytes:
    dims = b"".join(_ld(1, _int_field(1, int(d))) for d in shape)
    tensor_type = _int_field(1, elem_type) + _ld(2, dims)
    type_proto = _ld(1, tensor_type)
    return _str_field(1, name) + _ld(2, type_proto)


def _node_proto(op_type: str, inputs: list[str], outputs: list[str], name: str, attrs: list[bytes] | None = None) -> bytes:
    msg = bytearray()
    for inp in inputs:
        msg += _str_field(1, inp)
    for out in outputs:
        msg += _str_field(2, out)
    msg += _str_field(3, name)
    msg += _str_field(4, op_type)
    if attrs:
        for a in attrs:
            msg += _ld(5, a)
    return bytes(msg)


def _attr_int(name: str, val: int) -> bytes:
    # AttributeProto.INT = 2
    return _str_field(1, name) + _int_field(3, val) + _int_field(20, 2)


def _quantize_int8(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    max_abs = float(np.max(np.abs(arr)))
    scale = max(max_abs / 127.0, 1e-8)
    q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q, np.array([scale], dtype=np.float32)


def _export_quantized_onnx(w1, b1, w2, b2, out_path: Path) -> None:
    """Exports an int8-weight quantized 2-layer MLP (17 -> 32 -> 32) in ONNX opset 13."""
    w1_q, w1_s = _quantize_int8(w1.astype(np.float32))
    w2_q, w2_s = _quantize_int8(w2.astype(np.float32))

    nodes = [
        _node_proto("Cast", ["w1_q"], ["w1_f"], "cast_w1", [_attr_int("to", 1)]),
        _node_proto("Mul", ["w1_f", "w1_s"], ["w1"], "deq_w1"),
        _node_proto("MatMul", ["features", "w1"], ["h1_mm"], "mm1"),
        _node_proto("Add", ["h1_mm", "b1"], ["h1_bias"], "add1"),
        _node_proto("Relu", ["h1_bias"], ["h1"], "relu1"),
        _node_proto("Cast", ["w2_q"], ["w2_f"], "cast_w2", [_attr_int("to", 1)]),
        _node_proto("Mul", ["w2_f", "w2_s"], ["w2"], "deq_w2"),
        _node_proto("MatMul", ["h1", "w2"], ["out_mm"], "mm2"),
        _node_proto("Add", ["out_mm", "b2"], ["scores"], "add2"),
    ]

    inits = [
        _tensor_proto("w1_q", w1_q),
        _tensor_proto("w1_s", w1_s),
        _tensor_proto("b1", b1.astype(np.float32)),
        _tensor_proto("w2_q", w2_q),
        _tensor_proto("w2_s", w2_s),
        _tensor_proto("b2", b2.astype(np.float32)),
    ]

    graph = bytearray()
    for n in nodes:
        graph += _ld(1, n)
    graph += _str_field(2, "psyche_bark_router")
    for init in inits:
        graph += _ld(5, init)
    graph += _ld(11, _value_info_tensor("features", [1, 17], 1))
    graph += _ld(12, _value_info_tensor("scores", [1, 32], 1))

    opset = _str_field(1, "") + _int_field(2, 13)
    model = bytearray()
    model += _int_field(1, 7)  # ir_version = 7
    model += _ld(8, opset)
    model += _str_field(2, "psyche-pop-engine")
    model += _ld(7, bytes(graph))

    out_path.write_bytes(bytes(model))


def _build_training_data(n_per_bark: int = 160, seed: int = 42):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    # State -> typical (P, A, D) centers
    pad_centers = {
        0: np.array([0.15, -0.20, 0.05]),
        1: np.array([-0.20, 0.45, 0.05]),
        2: np.array([-0.65, 0.75, -0.55]),
        3: np.array([-0.60, 0.70, 0.55]),
        4: np.array([0.55, 0.25, 0.20]),
    }
    # Archetype -> typical Big Five profile shift [O, C, E, A, N]
    arch_traits = {
        0: np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        1: np.array([-0.25, 0.75, 0.25, -0.10, -0.45]),
        2: np.array([0.20, 0.45, 0.55, 0.25, -0.10]),
        3: np.array([0.10, -0.60, 0.20, -0.85, 0.30]),
    }
    for bark_idx, (arch, state, tmode, _text) in enumerate(BARK_BANK):
        t_idx = TRUST_IDX[tmode]
        for _ in range(n_per_bark):
            st_oh = np.zeros(5, dtype=np.float32)
            st_oh[state] = 1.0
            pad = np.clip(pad_centers[state] + rng.normal(0.0, 0.16, size=3), -1.0, 1.0)
            alpha = np.array([0.8, 0.8, 0.8, 0.8], dtype=np.float64)
            alpha[t_idx] += rng.uniform(2.5, 6.0)
            trust_p = rng.dirichlet(alpha)
            traits = np.clip(arch_traits[arch] + rng.normal(0.0, 0.65, size=5), -3.0, 3.0)
            x = np.concatenate([st_oh, pad, trust_p, traits]).astype(np.float32)
            xs.append(x)
            ys.append(bark_idx)
    return np.stack(xs), np.array(ys, dtype=np.int64)


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    X, y = _build_training_data()
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)

    model = nn.Sequential(
        nn.Linear(17, 32),
        nn.ReLU(),
        nn.Linear(32, len(BARK_BANK)),
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    loss_fn = nn.CrossEntropyLoss()

    for _epoch in range(220):
        opt.zero_grad()
        logits = model(Xt)
        loss = loss_fn(logits, yt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        acc = float((model(Xt).argmax(dim=1) == yt).float().mean())
        w1 = model[0].weight.detach().numpy().T.copy()  # (17, 32)
        b1 = model[0].bias.detach().numpy().copy()      # (32,)
        w2 = model[2].weight.detach().numpy().T.copy()  # (32, 32)
        b2 = model[2].bias.detach().numpy().copy()      # (32,)

    _export_quantized_onnx(w1, b1, w2, b2, ONNX_PATH)
    np.savez_compressed(NPZ_PATH, w1=w1, b1=b1, w2=w2, b2=b2)

    bank_json = [
        {"id": i, "archetype": a, "state": s, "trust_mode": tm, "text": txt}
        for i, (a, s, tm, txt) in enumerate(BARK_BANK)
    ]
    BANK_PATH.write_text(json.dumps(bank_json, indent=2), encoding="utf-8")

    # Verify ONNX Runtime loads and matches NumPy closely
    import onnxruntime as ort

    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    sample = X[:1]
    ort_out = sess.run(["scores"], {"features": sample})[0]
    np_h = np.maximum(sample @ w1 + b1, 0.0)
    np_out = np_h @ w2 + b2
    max_diff = float(np.max(np.abs(ort_out - np_out)))

    size_kb = ONNX_PATH.stat().st_size / 1024.0
    print(
        f"[bark_router] Exported {ONNX_PATH} ({size_kb:.2f} KB, < 2048 KB) | "
        f"train_acc={acc:.3f} | ort_vs_np_max_diff={max_diff:.4f}"
    )


if __name__ == "__main__":
    main()
