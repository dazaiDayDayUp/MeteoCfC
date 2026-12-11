"""Read the public HRRR archive and publish a bounded queue of cropped samples."""
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from struct import unpack
from threading import Lock, local
from time import monotonic, monotonic_ns, sleep, thread_time_ns, time
import argparse
import io
import json
import re

import eccodes
import numpy as np
import requests
import zstandard

WINDS = (("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"))
FIELDS = WINDS + (("TMP", "2 m above ground"), ("PRES", "surface"), ("PRATE", "surface"))
NATIVE_SURFACE_FIELDS = frozenset((name, "surface") for name in ("FRICV", "HPBL", "SHTFL", "TMP"))
x0, y0, width = 800, 530, 64
BASE = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
FORECAST = re.compile(r"(\d+) (min|hour) fcst")
CONNECTION = local()
METRICS = {"s3_bytes": 0, "requests": 0, "retries": 0, "decoded": 0}
for stage in ("s3", "decode", "compress"):
    METRICS.update({f"{stage}_cpu_ns": 0, f"{stage}_wall_ns": 0})
METRIC_LOCK = Lock()


def count(**increments):
    with METRIC_LOCK:
        for key, value in increments.items():
            METRICS[key] += value


def timed(stage, function, *args):
    wall_start, cpu_start = monotonic_ns(), thread_time_ns()
    try:
        return function(*args)
    finally:
        count(**{f"{stage}_cpu_ns": thread_time_ns() - cpu_start,
                 f"{stage}_wall_ns": monotonic_ns() - wall_start})


def fetch(url, bounds=None):
    return timed("s3", _fetch, url, bounds)


def _fetch(url, bounds):
    if not hasattr(CONNECTION, "session"):
        CONNECTION.session = requests.Session()
        CONNECTION.session.trust_env = False
    headers = {"Accept-Encoding": "identity"}
    if bounds:
        start, end = bounds
        headers["Range"] = f"bytes={start}-{end}"
    for attempt in range(5):
        try:
            with CONNECTION.session.get(url, headers=headers, timeout=(8, 20), stream=True) as response:
                response.raise_for_status()
                if bounds:
                    if (response.status_code != 206 or
                            not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/")):
                        raise ValueError("Unexpected S3 byte range")
                    limit = end - start + 1
                else:
                    limit = 256_000
                data = bytearray()
                for block in response.iter_content(262144):
                    count(s3_bytes=len(block))
                    data.extend(block)
                    if len(data) > limit:
                        raise ValueError("S3 response exceeded expected size")
                if not data or (bounds and len(data) != limit):
                    raise OSError("Incomplete S3 response")
            count(requests=1)
            return bytes(data)
        except (OSError, requests.RequestException) as error:
            code = getattr(getattr(error, "response", None), "status_code", None)
            if code in (403, 404) or attempt == 4:
                raise
            count(retries=1)
            sleep(min(2 ** attempt, 8))
    raise AssertionError("unreachable")


def lookup(group, cycle, minutes, selection=None, product="wrfsubhf"):
    hour = cycle[-2:]
    if product not in ("wrfsubhf", "wrfprsf", "wrfsfcf", "wrfnatf"):
        raise ValueError("Unknown HRRR product")
    url = f"{BASE}/hrrr.{cycle[:8]}/conus/hrrr.t{hour}z.{product}{group:02}.grib2"
    rows = [line.split(":") for line in fetch(url + ".idx").decode().splitlines()]
    offsets = sorted({int(row[1]) for row in rows})
    expected = [(lead, field) for lead in minutes for field in (FIELDS if selection is None else selection[lead])]
    desired = set(expected)
    fields = {field for _, field in expected}
    selected = {}
    for row in rows:
        field = tuple(row[3:5])
        if field[0] == "CLWMR" and ("CLMR", field[1]) in fields:
            field = ("CLMR", field[1])
        if field[0] in ("REFC", "VIL") and field[1].startswith("entire atmosphere"):
            field = (field[0], "entire atmosphere")
        if field not in fields or row[2] != "d=" + cycle:
            continue
        match = FORECAST.fullmatch(row[5])
        lead = int(match[1]) * (60 if match[2] == "hour" else 1) if match else -1
        if row[5] == "anl":
            lead = 0
        if (lead, field) not in desired:
            continue
        key = lead, field
        start = int(row[1])
        index = bisect_right(offsets, start)
        if key in selected:
            raise ValueError(f"Duplicate HRRR field {key} in group {group}")
        if index == len(offsets):
            # Section 0 contains the message size even when no following index entry exists.
            header = fetch(url, (start, start + 15))
            if header[:4] != b"GRIB" or header[7] != 2:
                raise ValueError("Invalid GRIB2 header")
            end = start + int.from_bytes(header[8:16], "big") - 1
        else:
            end = offsets[index] - 1
        if not 16 < end - start + 1 <= 8_000_000:
            raise ValueError(f"Unexpected GRIB2 message size for {key}")
        selected[key] = (url, start, end)
    absent = set(expected) - selected.keys()
    if product == "wrfnatf" and absent and all(field in NATIVE_SURFACE_FIELDS for _, field in absent):
        # The surface product can carry the same run and lead when a native file only contains model levels.
        surface_selection = {}
        for lead, field in expected:
            if (lead, field) in absent:
                surface_selection.setdefault(lead, []).append(field)
        selected.update(lookup(group, cycle, list(surface_selection), surface_selection, "wrfsfcf"))
        absent = set(expected) - selected.keys()
    if absent:
        raise ValueError(f"Missing selected fields for {cycle} {product} group {group}: {sorted(absent)}")
    return [(key, selected[key]) for key in expected]


def decode_crop(raw):
    handle = eccodes.codes_new_from_message(raw)
    try:
        nx = eccodes.codes_get_long(handle, "Nx")
        ny = eccodes.codes_get_long(handle, "Ny")
        if (nx, ny, eccodes.codes_get_long(handle, "scanningMode")) != (1799, 1059, 64):
            raise ValueError("Unexpected HRRR grid")
        values = eccodes.codes_get_values(handle).reshape(ny, nx)
        crop = np.ascontiguousarray(values[y0:y0 + width, x0:x0 + width], dtype="<f4")
        if eccodes.codes_get_long(handle, "bitmapPresent"):
            if (crop == eccodes.codes_get_double(handle, "missingValue")).any():
                raise ValueError("GRIB2 bitmap has a missing value inside the crop")
        return crop
    finally:
        eccodes.codes_release(handle)

def sign_magnitude(data):
    unsigned = int.from_bytes(data, "big")
    magnitude = unsigned & 0x7FFF
    return -magnitude if unsigned & 0x8000 else magnitude

def wind_header(raw, message_length):
    assert raw[:4] == b"GRIB" and raw[7] == 2
    assert int.from_bytes(raw[8:16], "big") == message_length
    sections = {}
    pos = 16
    while pos + 5 <= len(raw):
        size = int.from_bytes(raw[pos:pos + 4], "big")
        section = raw[pos + 4]
        assert size >= 5
        if section == 7:
            break
        assert pos + size <= len(raw)
        sections[section] = raw[pos:pos + size]
        pos += size
    else:
        raise ValueError("GRIB2 data section header does not fit in the downloaded prefix")
    grid = sections[3]
    representation = sections[5]
    bitmap = sections[6]
    nx, ny = unpack(">II", grid[30:38])
    assert (nx, ny) == (1799, 1059) and grid[64] == 64
    assert int.from_bytes(grid[12:14], "big") == 30

    template = int.from_bytes(representation[9:11], "big")
    if template != 0 or bitmap[5] != 255:
        return None
    ref, = unpack(">f", representation[11:15])
    binary_scale = sign_magnitude(representation[15:17])
    decimal_scale = sign_magnitude(representation[17:19])
    bits = representation[19]
    if not 1 <= bits <= 32:
        return None
    assert int.from_bytes(representation[5:9], "big") == nx * ny
    assert size == 5 + (nx * ny * bits + 7) // 8
    assert pos + size + 4 == message_length
    return pos + 5, nx, bits, ref, binary_scale, decimal_scale

def unpack_crop(raw, metadata):
    skip_bits, nx, bits, ref, binary_scale, decimal_scale = metadata
    unpacked = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    rows = unpacked[skip_bits:skip_bits + width * nx * bits].reshape(width, nx, bits)
    weights = np.left_shift(np.uint64(1), np.arange(bits - 1, -1, -1, dtype=np.uint64))
    integers = rows[:, x0:x0 + width] @ weights
    values = (integers.astype(np.float64) * 2.0 ** binary_scale + ref) * 10.0 ** (-decimal_scale)
    return np.ascontiguousarray(values, dtype="<f4")


def extract(item, decoders):
    key, (url, start, end) = item
    if key[1][0] in ("UGRD", "VGRD"):
        header = fetch(url, (start, min(start + 255, end)))
        try:
            params = wind_header(header, end - start + 1)
        except (AssertionError, ValueError, KeyError):
            params = None
        if params is not None:
            packed_offset, nx, bits, ref, binary_scale, decimal_scale = params
            start_bit = y0 * nx * bits
            end_bit = (y0 + width) * nx * bits
            first = start + packed_offset + start_bit // 8
            last = start + packed_offset + (end_bit + 7) // 8 - 1
            if start < first <= last <= end - 4:
                raw = fetch(url, (first, last))
                metadata = (start_bit % 8, nx, bits, ref, binary_scale, decimal_scale)
                return timed("decode", unpack_crop, raw, metadata)
    raw = fetch(url, (start, end))
    if raw[:4] != b"GRIB" or raw[-4:] != b"7777" or int.from_bytes(raw[8:16], "big") != len(raw):
        raise ValueError("GRIB message length does not match its index")
    return decoders.submit(timed, "decode", decode_crop, raw).result()


def message_groups(network, cycle, minutes, layout, product):
    selection = None if layout is None else {int(minute): tuple(map(tuple, fields)) for minute, fields in layout.items()}
    files = {}
    for minute in minutes:
        files.setdefault((minute + 59) // 60, []).append(minute)
    groups = [network.submit(lookup, group, cycle, leads, selection, product) for group, leads in files.items()]
    count_fields = len(minutes) * len(FIELDS) if selection is None else sum(len(selection[minute]) for minute in minutes)
    return groups, count_fields


def prepare(cycle, minutes, root, network, decoders, compression_level, layout=None, product="wrfsubhf"):
    started = monotonic()
    if product is None:
        groups, field_count = [], 0
        for name, selection in layout.items():
            product_groups, count_fields = message_groups(network, cycle, list(map(int, selection)), selection, name)
            groups.extend((name, group) for group in product_groups)
            field_count += count_fields
    else:
        product_groups, field_count = message_groups(network, cycle, minutes, layout, product)
        groups = [(product, group) for group in product_groups]
    messages = []
    source_substitutions = []
    for name, group in groups:
        for key, location in group.result():
            messages.append((key, location))
            if name == "wrfnatf" and ".wrfsfcf" in location[0]:
                lead, (field, level) = key
                source_substitutions.append([lead, field, level, "wrfsfcf"])
    jobs = [network.submit(extract, item, decoders) for item in messages]
    fields = np.stack([job.result() for job in jobs])
    if fields.shape != (field_count, width, width) or not np.isfinite(fields).all():
        raise ValueError("Invalid crop shape or values")
    temporary = root / (cycle + ".tmp")
    final = root / (cycle + ".npy.zst")
    stream = io.BytesIO()
    output = fields.reshape(len(minutes), len(FIELDS), width, width) if layout is None else fields
    np.save(stream, output, allow_pickle=False)
    raw = stream.getvalue()
    compressed = timed("compress", zstandard.ZstdCompressor(level=compression_level).compress, raw)
    temporary.write_bytes(compressed)
    temporary.replace(final)
    count(decoded=1)
    metadata = {
        "cycle": cycle, "minutes": minutes, "size": len(compressed), "raw_size": len(raw),
        "sha256": sha256(raw).hexdigest(), "seconds": round(monotonic() - started, 3),
    }
    if source_substitutions:
        metadata["source_substitutions"] = source_substitutions
    return metadata


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, separators=(",", ":")))
    temp.replace(path)


def run(root, plan, parallel, streams, compression_level):
    pending = iter(plan)
    ready = {}
    errors = {}
    active = {}
    exhausted = False
    ack_path = root / "ack.json"
    ack_stamp = None
    last_contact = monotonic()
    with (
        ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="cycle") as concurrency,
        ThreadPoolExecutor(max_workers=streams, thread_name_prefix="s3") as network,
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="decode") as decoders,
    ):
        while True:
            try:
                stamp = ack_path.stat().st_mtime_ns
                if stamp != ack_stamp:
                    ack = json.loads(ack_path.read_text())
                    last_contact = monotonic()
                    ack_stamp = stamp
                    for cycle in ack["cycles"]:
                        if cycle in ready:
                            (root / (cycle + ".npy.zst")).unlink(missing_ok=True)
                            del ready[cycle]
                    for cycle in ack["errors"]:
                        errors.pop(cycle, None)
            except (FileNotFoundError, json.JSONDecodeError):
                pass

            for job, cycle in list(active.items()):
                if job.done():
                    del active[job]
                    try:
                        ready[cycle] = job.result()
                    except Exception as error:
                        (root / (cycle + ".tmp")).unlink(missing_ok=True)
                        errors[cycle] = f"{type(error).__name__}: {error}"[:350]
            while not exhausted and len(active) < parallel and len(active) + len(ready) + len(errors) < 24:
                next_cycle = next(pending, None)
                if next_cycle is None:
                    exhausted = True
                else:
                    cycle, minutes, *extra = next_cycle
                    layout = extra[0] if extra else None
                    product = extra[1] if len(extra) > 1 else "wrfsubhf"
                    job = concurrency.submit(prepare, cycle, minutes, root, network, decoders, compression_level,
                                             layout, product)
                    active[job] = cycle

            complete = exhausted and not active and not ready and not errors
            abandoned = monotonic() - last_contact > 300
            with METRIC_LOCK:
                metrics = METRICS.copy()
            atomic_json(root / "status.json", {
                **metrics, "updated": time(), "phase": "complete" if complete else "running",
                "active": list(active.values()), "ready": list(ready.values()), "errors": errors,
            })
            if complete or abandoned:
                break
            sleep(0.65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--streams", type=int, default=32)
    parser.add_argument("--compression-level", type=int, default=18)
    args = parser.parse_args()
    cycles = json.loads((args.root / "plan.json").read_text())
    run(args.root, cycles, args.parallel, args.streams, args.compression_level)
