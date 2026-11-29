#!/usr/bin/env python3
"""Fetch and verify one member of a remote non-ZIP64 archive via HTTP ranges."""

from __future__ import annotations

import argparse
import binascii
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import struct
import time
from urllib.request import Request, urlopen
import zlib


USER_AGENT = "cuPerturbTest-public-data-fetcher/0.1"


def request_range(url, start, end, timeout=120):
    request = Request(
        url,
        headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT},
    )
    response = urlopen(request, timeout=timeout)
    if response.status != 206:
        response.close()
        raise RuntimeError(f"Server did not honor byte range: HTTP {response.status}")
    return response


def remote_size(url):
    request = Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=60) as response:
        return int(response.headers["Content-Length"])


def fetch_bytes(url, start, end, retries=8):
    payload = bytearray()
    for attempt in range(retries):
        current = start + len(payload)
        if current > end:
            return bytes(payload)
        try:
            with request_range(url, current, end) as response:
                while current <= end:
                    chunk = response.read(min(1024 * 1024, end - current + 1))
                    if not chunk:
                        break
                    payload.extend(chunk)
                    current += len(chunk)
        except Exception:
            if attempt + 1 == retries:
                raise
        if start + len(payload) > end:
            return bytes(payload)
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError("Truncated HTTP range response after retries")


def member_metadata(url, member):
    size = remote_size(url)
    tail_start = max(0, size - 1024 * 1024)
    tail = fetch_bytes(url, tail_start, size - 1)
    eocd_at = tail.rfind(b"PK\x05\x06")
    if eocd_at < 0:
        raise RuntimeError("ZIP end-of-central-directory record not found")
    eocd = struct.unpack_from("<4s4H2IH", tail, eocd_at)
    entries, directory_size, directory_offset = eocd[4], eocd[5], eocd[6]
    if entries == 0xFFFF or directory_offset == 0xFFFFFFFF:
        raise RuntimeError("ZIP64 archives are not supported by this focused fetcher")
    directory = fetch_bytes(
        url, directory_offset, directory_offset + directory_size - 1
    )
    position = 0
    found = None
    for _ in range(entries):
        fields = struct.unpack_from("<4s6H3I5H2I", directory, position)
        if fields[0] != b"PK\x01\x02":
            raise RuntimeError("Invalid central-directory entry")
        compression, crc, compressed, uncompressed = fields[4], fields[7], fields[8], fields[9]
        name_length, extra_length, comment_length = fields[10], fields[11], fields[12]
        local_offset = fields[16]
        name_start = position + 46
        name = directory[name_start : name_start + name_length].decode("utf-8")
        if name == member:
            found = {
                "archive_bytes": size,
                "member": member,
                "compression": compression,
                "crc32": crc,
                "compressed_bytes": compressed,
                "uncompressed_bytes": uncompressed,
                "local_header_offset": local_offset,
            }
            break
        position = name_start + name_length + extra_length + comment_length
    if found is None:
        raise KeyError(f"ZIP member not found: {member}")
    local = fetch_bytes(url, found["local_header_offset"], found["local_header_offset"] + 29)
    local_fields = struct.unpack("<4s5H3I2H", local)
    if local_fields[0] != b"PK\x03\x04":
        raise RuntimeError("Invalid local ZIP header")
    found["data_offset"] = (
        found["local_header_offset"] + 30 + local_fields[9] + local_fields[10]
    )
    return found


def download_part(url, path, start, end, retries):
    expected = end - start + 1
    present = path.stat().st_size if path.exists() else 0
    if present > expected:
        raise RuntimeError(f"Oversized partial range: {path}")
    for attempt in range(retries):
        if present == expected:
            return expected
        try:
            with request_range(url, start + present, end, timeout=180) as response:
                with path.open("ab") as handle:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        present += len(chunk)
            if present != expected:
                raise RuntimeError(f"Truncated part {path}: {present}/{expected}")
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** attempt, 30))
    return present


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("member")
    parser.add_argument("output", type=Path)
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--retries", type=int, default=8)
    options = parser.parse_args()
    if options.connections < 1 or options.retries < 1:
        raise ValueError("connections and retries must be positive")
    options.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = member_metadata(options.url, options.member)
    if metadata["compression"] not in (0, 8):
        raise RuntimeError("Only stored and raw-deflate ZIP members are supported")
    parts_dir = options.output.with_name(options.output.name + ".parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    compressed = metadata["compressed_bytes"]
    width = (compressed + options.connections - 1) // options.connections
    ranges = []
    for index in range(options.connections):
        relative_start = index * width
        if relative_start >= compressed:
            break
        relative_end = min(compressed, (index + 1) * width) - 1
        ranges.append((
            index,
            metadata["data_offset"] + relative_start,
            metadata["data_offset"] + relative_end,
        ))
    with ThreadPoolExecutor(max_workers=len(ranges)) as executor:
        futures = [
            executor.submit(
                download_part,
                options.url,
                parts_dir / f"part-{index:03d}",
                start,
                end,
                options.retries,
            )
            for index, start, end in ranges
        ]
        for future in futures:
            future.result()

    temporary = options.output.with_name(options.output.name + ".partial")
    decompressor = zlib.decompressobj(-zlib.MAX_WBITS) if metadata["compression"] == 8 else None
    crc = 0
    written = 0
    with temporary.open("wb") as destination:
        for index, _, _ in ranges:
            with (parts_dir / f"part-{index:03d}").open("rb") as source:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    output = decompressor.decompress(chunk) if decompressor else chunk
                    destination.write(output)
                    written += len(output)
                    crc = binascii.crc32(output, crc)
        if decompressor:
            output = decompressor.flush()
            destination.write(output)
            written += len(output)
            crc = binascii.crc32(output, crc)
    crc &= 0xFFFFFFFF
    if written != metadata["uncompressed_bytes"] or crc != metadata["crc32"]:
        raise RuntimeError(
            f"Member verification failed: bytes={written}, crc32={crc:08x}"
        )
    temporary.replace(options.output)
    for index, _, _ in ranges:
        (parts_dir / f"part-{index:03d}").unlink()
    parts_dir.rmdir()
    metadata.update({
        "output": options.output.as_posix(),
        "verified_uncompressed_bytes": written,
        "verified_crc32": f"{crc:08x}",
        "connections": len(ranges),
    })
    options.output.with_suffix(options.output.suffix + ".provenance.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
