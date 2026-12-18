#!/usr/bin/env python3
"""Drop clean, unmapped page-cache pages of read-only files so a memory-limited cgroup recharges them."""
import os
import sys

for path in sys.argv[1:]:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
