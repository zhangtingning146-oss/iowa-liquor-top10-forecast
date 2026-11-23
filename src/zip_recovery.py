"""Recover structurally complete stored members from streaming ZIP exports."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

LOCAL = b"PK\x03\x04"
DESCRIPTOR = b"PK\x07\x08"
CENTRAL = b"PK\x01\x02"


def _find_offsets(source: Path, signature: bytes) -> list[int]:
    offsets: list[int] = []
    absolute = 0
    tail = b""
    with source.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            block = tail + chunk
            cursor = 0
            while (found := block.find(signature, cursor)) >= 0:
                offsets.append(absolute - len(tail) + found)
                cursor = found + len(signature)
            tail = block[-(len(signature) - 1) :]
            absolute += len(chunk)
    return offsets


def recover_stored_members(source: Path, output_dir: Path) -> list[Path]:
    """Write only complete, CRC-valid, uncompressed members.

    Iowa Data Hub's large exports use stored members and data descriptors.
    An interrupted final member is ignored. Existing matching files are
    replaced only after a complete member passes size and CRC validation.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    local_offsets = _find_offsets(source, LOCAL)
    central_offsets = _find_offsets(source, CENTRAL)
    file_size = source.stat().st_size
    boundaries = local_offsets[1:] + ([central_offsets[0]] if central_offsets else [file_size])
    recovered: list[Path] = []

    with source.open("rb") as stream:
        for start, boundary in zip(local_offsets, boundaries, strict=False):
            stream.seek(start)
            header = stream.read(30)
            if len(header) != 30:
                continue
            fields = struct.unpack("<4s5H3I2H", header)
            method = fields[3]
            name_len, extra_len = fields[-2:]
            if method != 0:
                raise ValueError("Only stored ZIP members are supported")
            name = stream.read(name_len).decode("utf-8")
            stream.read(extra_len)
            data_start = stream.tell()
            descriptor_pos = boundary - 24
            if descriptor_pos < data_start:
                continue
            stream.seek(descriptor_pos)
            if stream.read(4) != DESCRIPTOR:
                continue
            crc_expected, compressed_size, uncompressed_size = struct.unpack("<IQQ", stream.read(20))
            if compressed_size != uncompressed_size or data_start + compressed_size != descriptor_pos:
                continue

            temp = output_dir / (Path(name).name + ".part")
            target = output_dir / Path(name).name
            stream.seek(data_start)
            remaining = uncompressed_size
            crc = 0
            with temp.open("wb") as out:
                while remaining:
                    chunk = stream.read(min(16 * 1024 * 1024, remaining))
                    if not chunk:
                        break
                    out.write(chunk)
                    crc = zlib.crc32(chunk, crc)
                    remaining -= len(chunk)
            if remaining == 0 and crc & 0xFFFFFFFF == crc_expected:
                temp.replace(target)
                recovered.append(target)
            else:
                temp.unlink(missing_ok=True)
    return recovered


def recover_last_partial_ndjson(source: Path, output_dir: Path) -> Path | None:
    """Recover complete NDJSON records from an unterminated final member.

    This is intentionally limited to stored JSON members. It trims back to
    the final newline, so a transport-interrupted JSON object is never used.
    The caller must still validate the combined row count against the official
    catalog total before accepting the result.
    """

    offsets = _find_offsets(source, LOCAL)
    if not offsets:
        return None
    start = offsets[-1]
    output_dir.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as stream:
        stream.seek(start)
        header = stream.read(30)
        if len(header) != 30:
            return None
        fields = struct.unpack("<4s5H3I2H", header)
        method = fields[3]
        name_len, extra_len = fields[-2:]
        if method != 0:
            raise ValueError("Only stored ZIP members are supported")
        name = stream.read(name_len).decode("utf-8")
        if not name.lower().endswith(".json"):
            return None
        stream.read(extra_len)
        target = output_dir / (Path(name).stem + "_transport_recovered.json")
        temp = target.with_suffix(".json.part")
        tail = b""
        with temp.open("wb") as out:
            while chunk := stream.read(16 * 1024 * 1024):
                block = tail + chunk
                split = block.rfind(b"\n")
                if split >= 0:
                    out.write(block[: split + 1])
                    tail = block[split + 1 :]
                else:
                    tail = block
        if temp.stat().st_size == 0:
            temp.unlink(missing_ok=True)
            return None
        temp.replace(target)
        return target

