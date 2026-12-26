"""Byte-level binary contract verification between Python compiler and C99 reader."""

from __future__ import annotations

import math
import struct
import sys
import zlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "bindings" / "python"))

from psyche_py import PACK_TOTAL_BYTES, ParamPack, PsycheError, Status, compute_crc32

PACK_PATH = REPO_ROOT / "artifacts" / "default_human_prior.bin"
HEADER_FMT = "<4sHHIIIIIIfIQ16s"


def _patch_crc(blob: bytearray) -> bytes:
    crc = zlib.crc32(blob[64:]) & 0xFFFFFFFF
    struct.pack_into("<I", blob, 0x10, crc)
    return bytes(blob)


def test_pack_exact_size_and_file_load():
    assert PACK_PATH.exists(), f"Missing {PACK_PATH}"
    raw = PACK_PATH.read_bytes()
    assert len(raw) == PACK_TOTAL_BYTES == 7252
    assert len(raw) < 500 * 1024

    with ParamPack.from_file(PACK_PATH) as pack:
        info = pack.info
        assert info.version_major == 1
        assert info.version_minor == 0
        assert info.total_bytes == 7252
        assert info.pack_name == "human_prior_v1"
        assert 0.0 <= info.hawkes_spectral_radius < 0.85


def test_crc32_python_c_roundtrip():
    raw = PACK_PATH.read_bytes()
    py_crc = zlib.crc32(raw[64:]) & 0xFFFFFFFF
    c_crc = compute_crc32(raw[64:])
    assert c_crc == py_crc
    with ParamPack.from_bytes(raw) as pack:
        assert pack.info.payload_crc32 == py_crc


def test_reject_bad_magic():
    blob = bytearray(PACK_PATH.read_bytes())
    blob[0:4] = b"NOPE"
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(bytes(blob))
    assert exc.value.status == Status.ERR_BAD_MAGIC


def test_reject_bad_version():
    blob = bytearray(PACK_PATH.read_bytes())
    struct.pack_into("<H", blob, 0x04, 2)
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(bytes(blob))
    assert exc.value.status == Status.ERR_BAD_VERSION


def test_reject_bad_size():
    raw = PACK_PATH.read_bytes()
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(raw[:-4])
    assert exc.value.status == Status.ERR_BAD_SIZE


def test_reject_bad_crc():
    blob = bytearray(PACK_PATH.read_bytes())
    blob[100] ^= 0xFF
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(bytes(blob))
    assert exc.value.status == Status.ERR_BAD_CRC


def test_reject_bad_section_id():
    blob = bytearray(PACK_PATH.read_bytes())
    struct.pack_into("<I", blob, 64, 99)
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(_patch_crc(blob))
    assert exc.value.status == Status.ERR_BAD_SECTION


def test_reject_nan_parameter():
    blob = bytearray(PACK_PATH.read_bytes())
    # First float of Section 1 body is at offset 72
    struct.pack_into("<f", blob, 72, float("nan"))
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(_patch_crc(blob))
    assert exc.value.status == Status.ERR_NON_FINITE


def test_reject_unstable_hawkes_spectral_radius():
    blob = bytearray(PACK_PATH.read_bytes())
    struct.pack_into("<f", blob, 0x20, 0.85)
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(bytes(blob))
    assert exc.value.status == Status.ERR_HAWKES_UNSTABLE

    struct.pack_into("<f", blob, 0x20, 0.99)
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(bytes(blob))
    assert exc.value.status == Status.ERR_HAWKES_UNSTABLE
    assert not math.isnan(struct.unpack_from("<f", blob, 0x20)[0])


def test_reject_bad_dims_signature():
    blob = bytearray(PACK_PATH.read_bytes())
    struct.pack_into("<I", blob, 0x1C, 0xDEADBEEF)
    with pytest.raises(PsycheError) as exc:
        ParamPack.from_bytes(bytes(blob))
    assert exc.value.status == Status.ERR_BAD_DIMS
