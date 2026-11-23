from __future__ import annotations

import struct
import zlib
from pathlib import Path

from src.zip_recovery import DESCRIPTOR, LOCAL, recover_last_partial_ndjson, recover_stored_members


def member(name: str, data: bytes, complete: bool = True) -> bytes:
    encoded = name.encode()
    header = struct.pack("<4s5H3I2H", LOCAL, 20, 8, 0, 0, 0, 0, 0, 0, len(encoded), 0)
    body = header + encoded + data
    if complete:
        body += DESCRIPTOR + struct.pack("<IQQ", zlib.crc32(data), len(data), len(data))
    return body


def test_recovers_only_complete_members(tmp_path: Path) -> None:
    archive = tmp_path / "broken.zip"
    archive.write_bytes(member("one.json", b'{"x":1}\n') + member("two.json", b'{"x":2', False))
    output = tmp_path / "out"
    recovered = recover_stored_members(archive, output)
    assert [path.name for path in recovered] == ["one.json"]
    assert recovered[0].read_bytes() == b'{"x":1}\n'


def test_trims_partial_ndjson_record(tmp_path: Path) -> None:
    archive = tmp_path / "broken.zip"
    archive.write_bytes(member("one.json", b'{"x":1}\n') + member("two.json", b'{"x":2}\n{"x":', False))
    path = recover_last_partial_ndjson(archive, tmp_path / "out")
    assert path is not None
    assert path.read_bytes() == b'{"x":2}\n'

