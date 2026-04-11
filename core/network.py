from __future__ import annotations

import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path


_PROC_NET_DEV = Path("/proc/net/dev")


@dataclass
class NetworkSample:
    rx_bps: float
    tx_bps: float
    rx_total: int
    tx_total: int


@dataclass
class SpeedTestResult:
    mbps_down: float
    bytes_read: int
    elapsed_s: float
    source: str
    error: str | None = None


def read_net_bytes() -> tuple[int, int]:
    """Return (rx_bytes, tx_bytes) summed across non-loopback interfaces.

    Reads /proc/net/dev. Returns (0, 0) if the file is unavailable.
    """
    if not _PROC_NET_DEV.exists():
        return 0, 0
    try:
        text = _PROC_NET_DEV.read_text()
    except OSError:
        return 0, 0

    rx_total = 0
    tx_total = 0
    for raw_line in text.splitlines()[2:]:
        if ":" not in raw_line:
            continue
        name, _, stats = raw_line.partition(":")
        name = name.strip()
        if name == "lo":
            continue
        parts = stats.split()
        if len(parts) < 16:
            continue
        try:
            rx = int(parts[0])
            tx = int(parts[8])
        except ValueError:
            continue
        rx_total += rx
        tx_total += tx
    return rx_total, tx_total


class NetworkSampler:
    """Track delta rx/tx bytes per second between calls to sample()."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_rx, self._last_tx = read_net_bytes()
        self._last_time = time.monotonic()
        self._last_sample: NetworkSample | None = None

    def sample(self) -> NetworkSample:
        with self._lock:
            now = time.monotonic()
            rx, tx = read_net_bytes()
            elapsed = max(now - self._last_time, 1e-6)
            rx_bps = max((rx - self._last_rx) / elapsed, 0.0)
            tx_bps = max((tx - self._last_tx) / elapsed, 0.0)
            self._last_rx = rx
            self._last_tx = tx
            self._last_time = now
            self._last_sample = NetworkSample(
                rx_bps=rx_bps,
                tx_bps=tx_bps,
                rx_total=rx,
                tx_total=tx,
            )
            return self._last_sample

    def last(self) -> NetworkSample | None:
        return self._last_sample


SPEED_TEST_URL = "https://speed.cloudflare.com/__down?bytes=26214400"  # 25 MiB


def run_speed_test(url: str = SPEED_TEST_URL, timeout: float = 30.0) -> SpeedTestResult:
    """Download a known-size test payload and report throughput."""
    start = time.monotonic()
    bytes_read = 0
    error: str | None = None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "image-suite-speedtest/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            while True:
                chunk = response.read(65536)
                if not chunk:
                    break
                bytes_read += len(chunk)
    except Exception as exc:
        error = str(exc)

    elapsed = max(time.monotonic() - start, 1e-6)
    mbps = (bytes_read * 8) / (elapsed * 1_000_000) if bytes_read else 0.0
    return SpeedTestResult(
        mbps_down=mbps,
        bytes_read=bytes_read,
        elapsed_s=elapsed,
        source=url,
        error=error,
    )


def format_rate(bytes_per_sec: float) -> str:
    value = float(bytes_per_sec)
    for unit in ("B/s", "KiB/s", "MiB/s", "GiB/s"):
        if value < 1024.0 or unit == "GiB/s":
            if unit == "B/s":
                return f"{value:.0f} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{bytes_per_sec:.0f} B/s"
