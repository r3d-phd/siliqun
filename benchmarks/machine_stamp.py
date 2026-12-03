"""Machine-state stamp for benchmark receipts (protocol-neutral metadata).

Why: absolute timing on this box drifts ~2x with machine state (2026-12-03
anchor saga: 81.6-95.1 us idle vs 135.7-195.5 us under background LLM load).
Every receipt now carries the machine context of its run so any re-run on a
different box or load can be compared in-state instead of in a vacuum.

Stdlib only. Usage (protocol-neutral: metadata added at save time, nothing
else in the measurement path is touched):

    from machine_stamp import begin, finish
    res = {..., "machine_state": begin()}
    ...measurement loop...
    finish(res["machine_state"])
    json.dump(res, ...)

begin() samples total CPU load at run start; finish() samples it at run end
and records wall duration.
"""
from __future__ import annotations

import os
import platform
import sys
import time


def _ver(mod: str):
    try:
        m = __import__(mod)
        return getattr(m, "__version__", None)
    except Exception:
        return None


def _cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            k = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def _load_pct(interval: float = 1.0):
    """Total CPU busy fraction over `interval` seconds, 0-100 (None on failure)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class FILETIME(ctypes.Structure):
                _fields_ = [("dwLow", ctypes.c_uint32), ("dwHigh", ctypes.c_uint32)]

            def snap():
                idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
                ctypes.windll.kernel32.GetSystemTimes(
                    ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))

                def t(f):
                    return (f.dwHigh << 32) | f.dwLow

                return t(idle), t(kernel), t(user)

            i1, k1, u1 = snap()
            time.sleep(interval)
            i2, k2, u2 = snap()
            busy = (k2 - k1) + (u2 - u1)
            total = busy + (i2 - i1)
            return 100.0 * busy / total if total else 0.0
        # POSIX: /proc/stat aggregate line (user nice system idle iowait irq softirq steal)
        def snap():
            parts = open("/proc/stat").readline().split()
            vals = [int(x) for x in parts[1:]]
            return sum(vals) - vals[3], vals[3]  # busy, idle

        b1, i1 = snap()
        time.sleep(interval)
        b2, i2 = snap()
        busy, idle = b2 - b1, i2 - i1
        total = busy + idle
        return 100.0 * busy / total if total else 0.0
    except Exception:
        return None


def begin(interval: float = 1.0) -> dict:
    """Stamp sampled at run start (includes a `interval`-s load sample)."""
    return {
        "cpu": _cpu_model(),
        "os": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": _ver("numpy"),
        "scipy": _ver("scipy"),
        "load_pct_start": (lambda v: None if v is None else round(v, 1))(_load_pct(interval)),
        "t0": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
    }


def finish(stamp: dict, interval: float = 1.0) -> dict:
    """Sample end-of-run load and record wall duration. Mutates and returns `stamp`."""
    v = _load_pct(interval)
    stamp["load_pct_end"] = None if v is None else round(v, 1)
    stamp["t1"] = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
    return stamp
