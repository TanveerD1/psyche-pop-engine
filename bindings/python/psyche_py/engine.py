"""Zero-copy ctypes wrapper around the psyche-pop-engine C99 shared library."""

from __future__ import annotations

import ctypes
import os
import platform
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

PACK_TOTAL_BYTES = 7252
TRAIT_DIM = 5
TRUST_DIM = 4
STATE_COUNT = 5


class Status(IntEnum):
    OK = 0
    ERR_NULL_ARG = -1
    ERR_INVALID_ARG = -2
    ERR_IO = -3
    ERR_OUT_OF_MEMORY = -4
    ERR_BAD_MAGIC = -5
    ERR_BAD_VERSION = -6
    ERR_BAD_SIZE = -7
    ERR_BAD_CRC = -8
    ERR_BAD_DIMS = -9
    ERR_BAD_SECTION = -10
    ERR_NON_FINITE = -11
    ERR_INVALID_PARAM = -12
    ERR_HAWKES_UNSTABLE = -13
    ERR_CAPACITY_EXCEEDED = -14


class Archetype(IntEnum):
    CIVILIAN = 0
    GUARD = 1
    MERCHANT = 2
    OUTLAW = 3


class BehaviorState(IntEnum):
    ROUTINE_IDLE = 0
    ALERT_SUSPICIOUS = 1
    FLEE_DEFENSIVE = 2
    HOSTILE_CONFRONT = 3
    SOCIAL_ALTRUISTIC = 4


class EventType(IntEnum):
    THEFT = 0
    VIOLENCE = 1
    GIFT = 2
    EXPLOSION = 3
    RUMOR = 4
    GREETING = 5
    WEAPON_DRAWN = 6


class TrustChannel(IntEnum):
    COOP = 0
    NEUTRAL = 1
    DECEP = 2
    HOSTILE = 3


class HawkesChannel(IntEnum):
    PANIC = 0
    OUTRAGE = 1


class PackFlags(IntEnum):
    BIG5_FALLBACK = 1 << 0
    EMOBANK_FALLBACK = 1 << 1
    ESM_FALLBACK = 1 << 2


class PsycheError(RuntimeError):
    """Raised when the C99 runtime returns a non-zero PsycheStatus."""

    def __init__(self, status: int, message: str):
        super().__init__(f"{Status(status).name if status in Status._value2member_map_ else status}: {message}")
        self.status = status


class _CPackInfo(ctypes.Structure):
    _fields_ = [
        ("version_major", ctypes.c_uint16),
        ("version_minor", ctypes.c_uint16),
        ("payload_crc32", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("total_bytes", ctypes.c_uint32),
        ("hawkes_spectral_radius", ctypes.c_float),
        ("build_timestamp_utc", ctypes.c_uint64),
        ("pack_name", ctypes.c_char * 16),
    ]


class _CPadBuffers(ctypes.Structure):
    _fields_ = [
        ("pleasure", ctypes.POINTER(ctypes.c_float)),
        ("arousal", ctypes.POINTER(ctypes.c_float)),
        ("dominance", ctypes.POINTER(ctypes.c_float)),
    ]


class _CPositionBuffers(ctypes.Structure):
    _fields_ = [
        ("pos_x", ctypes.POINTER(ctypes.c_float)),
        ("pos_y", ctypes.POINTER(ctypes.c_float)),
    ]


class _CHawkesBuffers(ctypes.Structure):
    _fields_ = [
        ("panic", ctypes.POINTER(ctypes.c_float)),
        ("outrage", ctypes.POINTER(ctypes.c_float)),
    ]


class _CWorldStats(ctypes.Structure):
    _fields_ = [
        ("npc_count", ctypes.c_uint32),
        ("max_npcs", ctypes.c_uint32),
        ("fast_ticks", ctypes.c_uint32),
        ("medium_ticks", ctypes.c_uint32),
        ("slow_ticks", ctypes.c_uint32),
        ("pending_events", ctypes.c_uint32),
        ("state_counts", ctypes.c_uint32 * STATE_COUNT),
        ("mean_pleasure", ctypes.c_float),
        ("mean_arousal", ctypes.c_float),
        ("mean_dominance", ctypes.c_float),
        ("mean_hawkes_panic", ctypes.c_float),
        ("mean_hawkes_outrage", ctypes.c_float),
        ("last_step_ms", ctypes.c_float),
        ("allocated_bytes", ctypes.c_size_t),
    ]


@dataclass(frozen=True)
class PackInfo:
    version_major: int
    version_minor: int
    payload_crc32: int
    flags: int
    total_bytes: int
    hawkes_spectral_radius: float
    build_timestamp_utc: int
    pack_name: str


@dataclass(frozen=True)
class WorldStats:
    npc_count: int
    max_npcs: int
    fast_ticks: int
    medium_ticks: int
    slow_ticks: int
    pending_events: int
    state_counts: tuple[int, ...]
    mean_pleasure: float
    mean_arousal: float
    mean_dominance: float
    mean_hawkes_panic: float
    mean_hawkes_outrage: float
    last_step_ms: float
    allocated_bytes: int


_LIB_CACHE: ctypes.CDLL | None = None


def _default_lib_names() -> list[str]:
    system = platform.system()
    if system == "Windows":
        return ["psyche.dll", "libpsyche.dll"]
    if system == "Darwin":
        return ["libpsyche.dylib"]
    return ["libpsyche.so"]


def _find_library_path(explicit_path: str | os.PathLike | None = None) -> Path:
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"psyche shared library not found: {p}")
        return p

    env_path = os.environ.get("PSYCHE_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    repo_root = Path(__file__).resolve().parents[3]
    candidates = []
    for name in _default_lib_names():
        candidates.extend(
            [
                repo_root / "runtime_core" / "build" / name,
                repo_root / "runtime_core" / "build" / "Release" / name,
                repo_root / "runtime_core" / name,
                Path(__file__).resolve().parent / name,
            ]
        )
    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "Could not locate compiled psyche library. Build runtime_core or set PSYCHE_LIB_PATH."
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.psyche_crc32.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.psyche_crc32.restype = ctypes.c_uint32

    lib.psyche_pack_load_file.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.psyche_pack_load_file.restype = ctypes.c_int

    lib.psyche_pack_load_memory.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
    lib.psyche_pack_load_memory.restype = ctypes.c_int

    lib.psyche_pack_destroy.argtypes = [ctypes.c_void_p]
    lib.psyche_pack_destroy.restype = None

    lib.psyche_pack_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CPackInfo)]
    lib.psyche_pack_get_info.restype = ctypes.c_int

    lib.psyche_world_create.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64]
    lib.psyche_world_create.restype = ctypes.c_void_p

    lib.psyche_world_destroy.argtypes = [ctypes.c_void_p]
    lib.psyche_world_destroy.restype = None

    lib.psyche_world_reset.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.psyche_world_reset.restype = ctypes.c_int

    lib.psyche_world_set_time_scale.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.psyche_world_set_time_scale.restype = ctypes.c_int

    lib.psyche_world_set_bounds.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.psyche_world_set_bounds.restype = ctypes.c_int

    lib.psyche_world_set_thompson_sampling.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.psyche_world_set_thompson_sampling.restype = ctypes.c_int

    lib.psyche_world_get_thompson_sampling.argtypes = [ctypes.c_void_p]
    lib.psyche_world_get_thompson_sampling.restype = ctypes.c_int

    lib.psyche_world_set_gossip_enabled.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.psyche_world_set_gossip_enabled.restype = ctypes.c_int

    lib.psyche_world_get_gossip_enabled.argtypes = [ctypes.c_void_p]
    lib.psyche_world_get_gossip_enabled.restype = ctypes.c_int

    lib.psyche_world_snapshot_size.argtypes = [ctypes.c_void_p]
    lib.psyche_world_snapshot_size.restype = ctypes.c_size_t

    lib.psyche_world_save_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.psyche_world_save_buffer.restype = ctypes.c_int

    lib.psyche_world_load_buffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.psyche_world_load_buffer.restype = ctypes.c_int

    lib.psyche_world_save_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.psyche_world_save_file.restype = ctypes.c_int

    lib.psyche_world_load_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.psyche_world_load_file.restype = ctypes.c_int

    lib.psyche_world_spawn_population.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_float, ctypes.c_float
    ]
    lib.psyche_world_spawn_population.restype = ctypes.c_int

    lib.psyche_world_inject_event.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float
    ]
    lib.psyche_world_inject_event.restype = ctypes.c_int

    lib.psyche_world_step.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
    lib.psyche_world_step.restype = ctypes.c_int

    lib.psyche_world_step_kinematics.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.psyche_world_step_kinematics.restype = ctypes.c_int

    lib.psyche_world_get_count.argtypes = [ctypes.c_void_p]
    lib.psyche_world_get_count.restype = ctypes.c_uint32

    lib.psyche_world_get_pad_buffers.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CPadBuffers)]
    lib.psyche_world_get_pad_buffers.restype = ctypes.c_int

    lib.psyche_world_get_positions.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CPositionBuffers)]
    lib.psyche_world_get_positions.restype = ctypes.c_int

    lib.psyche_world_get_states.argtypes = [ctypes.c_void_p]
    lib.psyche_world_get_states.restype = ctypes.POINTER(ctypes.c_uint8)

    lib.psyche_world_get_archetypes.argtypes = [ctypes.c_void_p]
    lib.psyche_world_get_archetypes.restype = ctypes.POINTER(ctypes.c_uint8)

    lib.psyche_world_get_trust.argtypes = [ctypes.c_void_p]
    lib.psyche_world_get_trust.restype = ctypes.POINTER(ctypes.c_float)

    lib.psyche_world_get_traits.argtypes = [ctypes.c_void_p]
    lib.psyche_world_get_traits.restype = ctypes.POINTER(ctypes.c_float)

    lib.psyche_world_get_hawkes_buffers.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CHawkesBuffers)]
    lib.psyche_world_get_hawkes_buffers.restype = ctypes.c_int

    lib.psyche_world_get_dwell_timers.argtypes = [ctypes.c_void_p]
    lib.psyche_world_get_dwell_timers.restype = ctypes.POINTER(ctypes.c_float)

    lib.psyche_world_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CWorldStats)]
    lib.psyche_world_get_stats.restype = ctypes.c_int

    lib.psyche_status_string.argtypes = [ctypes.c_int]
    lib.psyche_status_string.restype = ctypes.c_char_p


def load_library(lib_path: str | os.PathLike | None = None) -> ctypes.CDLL:
    global _LIB_CACHE
    if lib_path is None and _LIB_CACHE is not None:
        return _LIB_CACHE
    resolved = _find_library_path(lib_path)
    lib = ctypes.CDLL(str(resolved))
    _bind_signatures(lib)
    if lib_path is None:
        _LIB_CACHE = lib
    return lib


def _check(lib: ctypes.CDLL, code: int) -> None:
    if code != 0:
        msg = lib.psyche_status_string(code)
        raise PsycheError(code, msg.decode("utf-8", errors="replace") if msg else "Unknown error")


def compute_crc32(data: bytes, lib_path: str | os.PathLike | None = None) -> int:
    lib = load_library(lib_path)
    buf = ctypes.create_string_buffer(data, len(data)) if data else None
    return int(lib.psyche_crc32(buf, len(data)))


def _view_1d(ptr, length: int, dtype, writable: bool = False) -> np.ndarray:
    if length == 0 or not ptr:
        return np.empty(0, dtype=dtype)
    c_type = ctypes.c_float if dtype == np.float32 else ctypes.c_uint8
    arr_type = c_type * length
    arr = np.ctypeslib.as_array(arr_type.from_address(ctypes.addressof(ptr.contents)))
    arr.setflags(write=writable)
    return arr


class ParamPack:
    """Validated compiled parameter pack handle."""

    def __init__(self, _handle: ctypes.c_void_p, lib: ctypes.CDLL):
        self._handle = _handle
        self._lib = lib

    @classmethod
    def from_file(cls, path: str | os.PathLike, lib_path: str | os.PathLike | None = None) -> "ParamPack":
        lib = load_library(lib_path)
        out = ctypes.c_void_p()
        rc = lib.psyche_pack_load_file(os.fsencode(str(path)), ctypes.byref(out))
        _check(lib, rc)
        return cls(out, lib)

    @classmethod
    def from_bytes(cls, data: bytes, lib_path: str | os.PathLike | None = None) -> "ParamPack":
        lib = load_library(lib_path)
        out = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(data, len(data)) if data else None
        rc = lib.psyche_pack_load_memory(buf, len(data), ctypes.byref(out))
        _check(lib, rc)
        return cls(out, lib)

    @property
    def info(self) -> PackInfo:
        raw = _CPackInfo()
        _check(self._lib, self._lib.psyche_pack_get_info(self._handle, ctypes.byref(raw)))
        return PackInfo(
            version_major=int(raw.version_major),
            version_minor=int(raw.version_minor),
            payload_crc32=int(raw.payload_crc32),
            flags=int(raw.flags),
            total_bytes=int(raw.total_bytes),
            hawkes_spectral_radius=float(raw.hawkes_spectral_radius),
            build_timestamp_utc=int(raw.build_timestamp_utc),
            pack_name=raw.pack_name.decode("ascii", errors="replace").rstrip("\x00"),
        )

    def close(self) -> None:
        if self._handle:
            self._lib.psyche_pack_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "ParamPack":
        return self

    def __exit__(self, *args) -> None:
        self.close()


class PsycheWorld:
    """Simulated NPC population backed by the zero-allocation C99 runtime kernel."""

    def __init__(self, max_npcs: int, pack: ParamPack, seed: int = 42):
        self._pack = pack  # keep alive as long as world lives
        self._lib = pack._lib
        self._handle = self._lib.psyche_world_create(int(max_npcs), pack._handle, int(seed) & 0xFFFFFFFFFFFFFFFF)
        if not self._handle:
            raise MemoryError(f"psyche_world_create failed for max_npcs={max_npcs}")

    def close(self) -> None:
        if self._handle:
            self._lib.psyche_world_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "PsycheWorld":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @property
    def count(self) -> int:
        return int(self._lib.psyche_world_get_count(self._handle))

    def reset(self, seed: int) -> None:
        _check(self._lib, self._lib.psyche_world_reset(self._handle, int(seed) & 0xFFFFFFFFFFFFFFFF))

    def set_time_scale(self, ou_hours_per_sim_second: float) -> None:
        _check(self._lib, self._lib.psyche_world_set_time_scale(self._handle, float(ou_hours_per_sim_second)))

    def set_bounds(self, area_width: float, area_height: float) -> None:
        _check(self._lib, self._lib.psyche_world_set_bounds(self._handle, float(area_width), float(area_height)))

    def set_thompson_sampling(self, enabled: bool) -> None:
        _check(self._lib, self._lib.psyche_world_set_thompson_sampling(self._handle, 1 if enabled else 0))

    @property
    def thompson_sampling(self) -> bool:
        return bool(self._lib.psyche_world_get_thompson_sampling(self._handle))

    def set_gossip_enabled(self, enabled: bool) -> None:
        _check(self._lib, self._lib.psyche_world_set_gossip_enabled(self._handle, 1 if enabled else 0))

    @property
    def gossip_enabled(self) -> bool:
        return bool(self._lib.psyche_world_get_gossip_enabled(self._handle))

    def save_state(self) -> bytes:
        size = int(self._lib.psyche_world_snapshot_size(self._handle))
        buf = ctypes.create_string_buffer(size)
        _check(self._lib, self._lib.psyche_world_save_buffer(self._handle, buf, size))
        return buf.raw

    def load_state(self, data: bytes) -> None:
        buf = ctypes.create_string_buffer(data, len(data)) if data else None
        _check(self._lib, self._lib.psyche_world_load_buffer(self._handle, buf, len(data)))

    def save_file(self, path: str | os.PathLike) -> None:
        _check(self._lib, self._lib.psyche_world_save_file(self._handle, os.fsencode(str(path))))

    def load_file(self, path: str | os.PathLike) -> None:
        _check(self._lib, self._lib.psyche_world_load_file(self._handle, os.fsencode(str(path))))

    def spawn_population(
        self,
        count: int,
        archetype: Archetype = Archetype.CIVILIAN,
        area_width: float = 100.0,
        area_height: float = 100.0,
    ) -> None:
        _check(
            self._lib,
            self._lib.psyche_world_spawn_population(
                self._handle, int(count), int(archetype), float(area_width), float(area_height)
            ),
        )

    def inject_event(
        self,
        event_type: EventType,
        x: float,
        y: float,
        radius: float = 0.0,
        intensity: float = 1.0,
    ) -> None:
        _check(
            self._lib,
            self._lib.psyche_world_inject_event(
                self._handle, int(event_type), float(x), float(y), float(radius), float(intensity)
            ),
        )

    def step(self, dt_seconds: float, time_of_day_hours: float = 12.0) -> None:
        _check(self._lib, self._lib.psyche_world_step(self._handle, float(dt_seconds), float(time_of_day_hours)))

    def step_kinematics(self, dt_seconds: float) -> None:
        _check(self._lib, self._lib.psyche_world_step_kinematics(self._handle, float(dt_seconds)))

    @property
    def stats(self) -> WorldStats:
        raw = _CWorldStats()
        _check(self._lib, self._lib.psyche_world_get_stats(self._handle, ctypes.byref(raw)))
        return WorldStats(
            npc_count=int(raw.npc_count),
            max_npcs=int(raw.max_npcs),
            fast_ticks=int(raw.fast_ticks),
            medium_ticks=int(raw.medium_ticks),
            slow_ticks=int(raw.slow_ticks),
            pending_events=int(raw.pending_events),
            state_counts=tuple(int(raw.state_counts[i]) for i in range(STATE_COUNT)),
            mean_pleasure=float(raw.mean_pleasure),
            mean_arousal=float(raw.mean_arousal),
            mean_dominance=float(raw.mean_dominance),
            mean_hawkes_panic=float(raw.mean_hawkes_panic),
            mean_hawkes_outrage=float(raw.mean_hawkes_outrage),
            last_step_ms=float(raw.last_step_ms),
            allocated_bytes=int(raw.allocated_bytes),
        )

    # Zero-copy NumPy views backed directly by the C99 SoA buffers
    @property
    def pad(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.count
        buf = _CPadBuffers()
        _check(self._lib, self._lib.psyche_world_get_pad_buffers(self._handle, ctypes.byref(buf)))
        return (
            _view_1d(buf.pleasure, n, np.float32, writable=False),
            _view_1d(buf.arousal, n, np.float32, writable=False),
            _view_1d(buf.dominance, n, np.float32, writable=False),
        )

    @property
    def positions(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.count
        buf = _CPositionBuffers()
        _check(self._lib, self._lib.psyche_world_get_positions(self._handle, ctypes.byref(buf)))
        return (
            _view_1d(buf.pos_x, n, np.float32, writable=True),
            _view_1d(buf.pos_y, n, np.float32, writable=True),
        )

    @property
    def states(self) -> np.ndarray:
        return _view_1d(self._lib.psyche_world_get_states(self._handle), self.count, np.uint8, writable=False)

    @property
    def archetypes(self) -> np.ndarray:
        return _view_1d(self._lib.psyche_world_get_archetypes(self._handle), self.count, np.uint8, writable=False)

    @property
    def trust(self) -> np.ndarray:
        n = self.count
        arr = _view_1d(self._lib.psyche_world_get_trust(self._handle), n * TRUST_DIM, np.float32, writable=False)
        return arr.reshape((n, TRUST_DIM)) if n > 0 else np.empty((0, TRUST_DIM), dtype=np.float32)

    @property
    def traits(self) -> np.ndarray:
        n = self.count
        arr = _view_1d(self._lib.psyche_world_get_traits(self._handle), n * TRAIT_DIM, np.float32, writable=False)
        return arr.reshape((n, TRAIT_DIM)) if n > 0 else np.empty((0, TRAIT_DIM), dtype=np.float32)

    @property
    def hawkes(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.count
        buf = _CHawkesBuffers()
        _check(self._lib, self._lib.psyche_world_get_hawkes_buffers(self._handle, ctypes.byref(buf)))
        return (
            _view_1d(buf.panic, n, np.float32, writable=False),
            _view_1d(buf.outrage, n, np.float32, writable=False),
        )

    @property
    def dwell_timers(self) -> np.ndarray:
        return _view_1d(self._lib.psyche_world_get_dwell_timers(self._handle), self.count, np.float32, writable=False)
