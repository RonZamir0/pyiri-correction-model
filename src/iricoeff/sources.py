"""Data endpoints and the shared download layer.

Ionosonde characteristics come from the Global Ionospheric Radio
Observatory (GIRO) archive as mirrored by NOAA NCEI, which serves it as
static files. Space-weather indices come from NASA's OMNI2 hourly files.

Downloads go through curl rather than Python's HTTP stack, because curl uses
the operating system's certificate store (some networks intercept TLS with
a root that only the OS trusts) and gives parallel transfers for free.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time

NOAA = ("https://data.ngdc.noaa.gov/instruments/remote-sensing/active"
        "/profilers-sounders/ionosonde/data")
OMNI = "https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat"

# The ionosonde .dat files write 0.000 for a parameter that was not scaled.
# Loading it as a real value is the easiest way to poison training.
DAT_MISSING = 0.0

_CURL = ["curl", "-sS", "--fail", "--retry", "3", "--retry-delay", "2",
         "--max-time", "120", "-A", "pyiri-correction-model (academic)"]

RETRY_PAUSES = (15, 30, 60, 120, 240, 480)   # seconds, after HTTP 429, 5xx or no reply
CURL_PARALLEL = (7, 66)      # first curl version with --parallel
_curl_version: tuple[int, ...] | None = None


def curl_version() -> tuple[int, ...]:
    """The version of the curl on the PATH. Raises RuntimeError, with what to
    do, if there is none."""
    global _curl_version
    if _curl_version is None:
        try:
            p = subprocess.run(["curl", "--version"], capture_output=True, text=True)
        except FileNotFoundError:
            raise RuntimeError("curl was not found on the PATH; install it (it comes "
                               "with macOS, Windows 10 and later, and most Linux "
                               "distributions)") from None
        m = re.match(r"curl (\d+)\.(\d+)", p.stdout)
        if not m:
            raise RuntimeError(f"cannot read the curl version from: {p.stdout[:80]!r}")
        _curl_version = (int(m.group(1)), int(m.group(2)))
    return _curl_version


def get(url: str) -> bytes:
    """GET one URL. Returns b'' if the server said 404 (a missing day).

    A 429 or 5xx is retried with growing pauses rather than raised, since
    NOAA throttles bursts."""
    curl_version()
    for pause in (*RETRY_PAUSES, None):
        p = subprocess.run([*_CURL, url], capture_output=True)
        if p.returncode == 0:
            return p.stdout
        if b"404" in p.stderr:
            return b""
        if pause is None:
            raise RuntimeError(f"{url}: {p.stderr.decode()[:200]}")
        time.sleep(pause)


def _quote(s: str) -> str:
    """Escape a value for a double-quoted string in a curl config file, where
    backslash is an escape character: unescaped, a Windows path such as
    C:\\Users\\...\\tmp\\070.dat loses its separators and \\t becomes a tab."""
    return s.replace("\\", "\\\\").replace('"', '\\"')


def get_many(jobs: dict[str, str], parallel: int = 16) -> dict[str, bool]:
    """Download {url: output_path} in parallel. Returns {url: succeeded}.

    Missing days return 404 and are reported as False: coverage in this
    archive is patchy by station and year, so that is the normal case.
    Anything else that fails (HTTP 429, 5xx, no reply) is retried with
    growing pauses, and if it still fails a RuntimeError is raised, so a
    throttled day is never mistaken for a missing one.
    """
    if curl_version() < CURL_PARALLEL:
        raise RuntimeError(
            f"curl {'.'.join(map(str, curl_version()))} is too old for parallel "
            f"downloads; {'.'.join(map(str, CURL_PARALLEL))} or later is needed "
            "(on Windows 10, Windows Update brings a newer curl)")
    for path in jobs.values():
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    todo = dict(jobs)
    for pause in (*RETRY_PAUSES, None):
        with tempfile.NamedTemporaryFile("w", suffix=".curl", delete=False) as fh:
            for url, path in todo.items():
                fh.write(f'url = "{_quote(url)}"\noutput = "{_quote(path)}"\n')
            cfg = fh.name
        try:
            p = subprocess.run([*_CURL, "--parallel", "--parallel-max", str(parallel),
                                "--write-out", r"%{http_code} %{url_effective}\n",
                                "--config", cfg], capture_output=True, text=True)
        finally:
            os.unlink(cfg)
        if p.returncode == 2 and not p.stdout:          # curl could not start at all
            raise RuntimeError(f"curl failed to start: {p.stderr.strip()[:200]}")
        code = dict(reversed(line.split(" ", 1)) for line in p.stdout.splitlines()
                    if " " in line)
        todo = {u: path for u, path in todo.items()
                if code.get(u) not in ("200", "404")}
        if not todo:
            break
        for path in todo.values():
            if os.path.exists(path):
                os.remove(path)
        if pause is None:
            raise RuntimeError(f"{len(todo)} downloads still failing after retries, "
                               f"e.g. {next(iter(todo))} (HTTP {code.get(next(iter(todo)))})")
        time.sleep(pause)
    # a 404 leaves no file or a zero-length one, so trust the filesystem
    return {url: os.path.exists(p) and os.path.getsize(p) > 0
            for url, p in jobs.items()}


def list_links(url: str, pattern: str) -> list[str]:
    """Scrape an Apache directory listing for hrefs matching ``pattern``."""
    return sorted(set(re.findall(pattern, get(url).decode("utf-8", "replace"))))
