#!/usr/bin/env python3
"""Read-only direct I/O against an existing regular file, never a block device."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    path = parser.parse_args().file.resolve(strict=True)
    if not path.is_file() or path.stat().st_size < 2**30 or ":" in str(path):
        parser.error("expected one regular file of at least 1 GiB")
    for mode, size, depth in (("read", "1M", 8), ("randread", "4k", 1),
                              ("randread", "4k", 16), ("randread", "1M", 1),
                              ("randread", "1M", 8)):
        command = [
            "fio", "--readonly", "--allow_file_create=0", "--name=checkpoint",
            f"--filename={path}", "--ioengine=io_uring", "--direct=1", "--invalidate=0",
            f"--rw={mode}", f"--bs={size}", f"--iodepth={depth}", "--randseed=42",
            "--time_based", "--runtime=3", "--percentile_list=50:95:99", "--output-format=json",
        ]
        report = json.loads(subprocess.check_output(command))
        job = report["jobs"][0]
        if job["error"]:
            raise RuntimeError(job["error"])
        read = job["read"]
        print(json.dumps(dict(fio=report["fio version"], mode=mode, size=size, depth=depth,
                              GB_s=read["bw_bytes"]/1e9, ios=read["total_ios"],
                              clat_ns=read["clat_ns"]["percentile"])))


if __name__ == "__main__":
    main()
