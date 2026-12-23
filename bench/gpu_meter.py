"""Durable GPU and CPU power observations for long-agent runs. See docs/long-agent.md."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import os
from pathlib import Path
import subprocess
from threading import Event
import time

FIELDS = "timestamp,power.draw.instant,enforced.power.limit,temperature.gpu,memory.total,memory.free"
QUERY = ["nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits"]

RAPL = Path("/sys/class/powercap/intel-rapl:0")


def cpu_energy():
    return int((RAPL / "energy_uj").read_text())


def cpu_reading():
    """Pair energy with its time; retry when the thread stalls between the two."""
    while True:
        start, used = time.monotonic(), cpu_energy()
        if time.monotonic() - start < .005:
            return start, used


def cpu_watts(before, after, seconds, wrap):
    return (after - before) % (wrap + 1) / 1e6 / seconds


def cpu_summary(lines):
    watts = [float(line.split(",")[1]) for line in lines]
    return dict(samples=len(watts), max_w=max(watts), p99_w=sorted(watts)[int(.99*len(watts))], last_w=watts[-1])


@contextmanager
def cpu_meter(path):
    """Log package power every 100 ms; energy_uj needs root to grant read access."""
    wrap, stop = int((RAPL / "max_energy_range_uj").read_text()), Event()
    then, energy = cpu_reading()

    def watch(output, energy, then):
        while not stop.wait(.1):
            now, used = cpu_reading()
            output.write(f"{time.time():.3f}, {cpu_watts(energy, used, now - then, wrap):.2f}\n")
            energy, then = used, now

    with open(path, "x", opener=lambda p, flags: os.open(p, flags | os.O_DSYNC, 0o600),
              buffering=1) as output, ThreadPoolExecutor(max_workers=1) as pool:
        watcher = pool.submit(watch, output, energy, then)
        try:
            yield
        finally:
            stop.set()
            watcher.result()


def sample(line, ceiling):
    _, watts, limit, temp, total, free = line.strip().split(",")
    watts, limit, temp = map(float, (watts, limit, temp))
    if not 0 < limit <= ceiling:
        raise RuntimeError(f"enforced GPU limit {limit} W; require at most {ceiling} W")
    if not math.isfinite(watts) or not 0 < temp < 90 or not 0 <= int(free) <= int(total):
        raise RuntimeError(f"invalid or hot GPU sample: {line.strip()}")
    return watts, limit, temp, int(total), int(free)


def check_limit(ceiling):
    return sample(subprocess.check_output(QUERY, text=True, timeout=10), ceiling)[1]


def summary(lines, ceiling):
    rows = [sample(line, ceiling) for line in lines]
    watts, limits, temps, totals, free = zip(*rows)
    if len(set(limits)) != 1 or len(set(totals)) != 1:
        raise ValueError("GPU configuration changed during run")
    return dict(samples=len(rows), limit_w=limits[0], max_draw_w=max(watts),
                p99_draw_w=sorted(watts)[int(.99*len(watts))], max_temp_c=max(temps),
                min_free_mib=min(free), peak_used_mib=totals[0] - min(free))


@contextmanager
def metered_server(cmd, log, path, ceiling):
    def watch():
        try:
            for line in meter.stdout:
                output.write(line)
                if sample(line, ceiling)[1] != limit:
                    raise RuntimeError("GPU power limit changed")
            if proc.poll() is None:
                raise RuntimeError("GPU meter exited during inference")
        except BaseException:
            proc.terminate()
            raise

    with open(path, "x", opener=lambda p, flags: os.open(p, flags | os.O_DSYNC, 0o600),
              buffering=1) as output, ThreadPoolExecutor(max_workers=1) as pool:
        watcher = None
        meter = subprocess.Popen(["stdbuf", "-oL", *QUERY, "-lms", "100"], stdout=subprocess.PIPE, text=True)
        try:
            first = meter.stdout.readline()
            output.write(first)
            limit = sample(first, ceiling)[1]
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                watcher = pool.submit(watch)
                yield proc
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
        finally:
            meter.terminate()
            try:
                meter.wait(timeout=10)
            except subprocess.TimeoutExpired:
                meter.kill()
                meter.wait()
                raise
            pool.shutdown()
            meter.stdout.close()
            if watcher is not None:
                watcher.result()
