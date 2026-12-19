"""Read-only Linux /proc memory and I/O snapshots for a serving process."""
from __future__ import annotations

from pathlib import Path

STATUS_KEYS = {"VmRSS": "rss_kib", "RssAnon": "anon_kib", "RssFile": "file_kib", "VmSwap": "swap_kib"}
COUNTERS = ("read_bytes", "major_faults")


def _fields(path: Path) -> dict[str, str]:
    # Parse "Key: value" lines with exact keys; duplicates are an error.
    out: dict[str, str] = {}
    for line in path.read_bytes().decode(errors="replace").splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        if key in out:
            raise ValueError(f"duplicate {key!r} in {path}")
        out[key] = value.strip()
    return out


def _kib(fields: dict[str, str], key: str, path: Path) -> int:
    # Require an exact key with a kB unit; never default missing values.
    if key not in fields:
        raise KeyError(f"{key} missing from {path}")
    parts = fields[key].split()
    if len(parts) != 2 or parts[1] != "kB":
        raise ValueError(f"unexpected {key} value {fields[key]!r} in {path}")
    return int(parts[0])


def _stat(path: Path, pid: int) -> tuple[int, int]:
    # comm may contain spaces and ')', so split on the last ')'; fields are 1-based.
    text = path.read_bytes().decode(errors="replace")  # comm may be non-UTF-8
    head, sep, tail = text.rpartition(")")
    if not sep or int(head.split(" (", 1)[0]) != pid:
        raise ValueError(f"malformed {path}")
    rest = tail.split()  # rest[0] is field 3
    if len(rest) < 20:
        raise ValueError(f"short {path}")
    return int(rest[12 - 3]), int(rest[22 - 3])


def snapshot(pid: int, proc: Path = Path("/proc")) -> dict[str, int]:
    base = proc / str(pid)
    major_faults, start_ticks = _stat(base / "stat", pid)
    io = _fields(base / "io")
    if "read_bytes" not in io:
        raise KeyError(f"read_bytes missing from {base / 'io'}")
    status = _fields(base / "status")
    snap = {"pid": pid, "start_ticks": start_ticks, "read_bytes": int(io["read_bytes"]),
            "major_faults": major_faults}
    snap.update({name: _kib(status, key, base / "status") for key, name in STATUS_KEYS.items()})
    snap["available_kib"] = _kib(_fields(proc / "meminfo"), "MemAvailable", proc / "meminfo")
    # Re-read stat to detect PID reuse between file reads.
    if _stat(base / "stat", pid)[1] != start_ticks:
        raise RuntimeError(f"pid {pid} was replaced during snapshot")
    return snap


def delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int]:
    for key in ("pid", "start_ticks", *COUNTERS):
        for snap in (before, after):
            if type(snap.get(key)) is not int:
                raise ValueError(f"{key} missing or not an int")
    for key in ("pid", "start_ticks"):
        if before[key] != after[key]:
            raise ValueError(f"{key} changed: {before[key]} -> {after[key]}")
    out = {key: after[key] - before[key] for key in COUNTERS}
    for key, value in out.items():
        if value < 0:
            raise ValueError(f"{key} went backwards: {before[key]} -> {after[key]}")
    return out
