"""Measured algorithm-cost benchmark for SiliQun.

Times the three simulation paths and the segmented control core on the
machine it is run from (CPU numpy/scipy, SiMOS profile):

  * dense Lindblad, RK4 integrator  (per 0.1 ns step, n = 2..7)
  * dense Lindblad, expm integrator (per step, n = 2..6)
  * MPO path, CZ + per-site T2      (per gate step, bond-4 states, n = 2..8)
  * segmented 2-qubit control core  (N=200 forward pass, E1-E5 workhorse)

Output: benchmarks/results/algo_cost_<date>.json plus a printed summary.

Usage (from the repo root, any python with numpy+scipy):

    python benchmarks/bench_algo_cost.py
"""
from __future__ import annotations

import datetime
import json
import os
import platform
import sys
import time

import machine_stamp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np

from siliqun.engine.mpo_simulator import MPODensityMatrixSimulator, MPOSimConfig
from siliqun.optcontrol.core import evolve_segmented, target_bell_plus
from siliqun.physics.devices.profiles import get_device_profile
from siliqun.pulse.lindblad import (DrivePulse, LindbladSimulator,
                                    PulseSequence)

OUT_DIR = os.path.join(REPO, "benchmarks", "results")


def timeit(fn, reps: int) -> float:
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def profile_for(n: int):
    return get_device_profile("simos", n_qubits=n)


def dense_rk4_us_per_step(n: int, reps: int = 8) -> float:
    sim = LindbladSimulator(profile_for(n), n, method="rk4", dt=1e-10,
                            use_gpu=False)
    seq = PulseSequence(pulses=[DrivePulse(0, 1e6, 5e6, 0.0, duration=2e-8)])
    rho = sim._rho.copy()
    for _ in range(50):  # warm up to a realistic mid-run state
        rho = sim._step_rk4(rho, 0.0, seq)

    def one():
        nonlocal rho
        rho = sim._step_rk4(rho, 0.0, seq)

    return timeit(one, reps) * 1e6


def dense_expm_us_per_step(n: int, reps: int = 3) -> float:
    sim = LindbladSimulator(profile_for(n), n, method="expm", dt=1e-10,
                            use_gpu=False)
    seq = PulseSequence(pulses=[DrivePulse(0, 1e6, 5e6, 0.0, duration=2e-8)])
    rho = sim._rho.copy()
    for _ in range(3):
        rho = sim._step_expm(rho, 0.0, seq)

    def one():
        nonlocal rho
        rho = sim._step_expm(rho, 0.0, seq)

    return timeit(one, reps) * 1e6


def mpo_us_per_gate_step(n: int, reps: int = 20) -> dict:
    """CZ(0,1) + per-site T2 dephasing on a genuinely entangled state
    (|+> on every qubit, then a chain of CZ — cluster-like, bond dim 4),
    built with the simulator's own public API."""
    sim = MPODensityMatrixSimulator(profile_for(n),
                                    MPOSimConfig(max_bond_dim=32))
    for i in range(n):
        sim.apply_rx(np.pi / 2, i)
    for i in range(n - 1):
        sim.apply_cz(i, i + 1)
    bond_before = sim.state.max_bond_dim
    for _ in range(3):
        sim.apply_cz(0, 1)
        sim._apply_t2_channel(0, 1e-9, 41e-6)
        sim._apply_t2_channel(1, 1e-9, 41e-6)

    def one():
        sim.apply_cz(0, 1)
        sim._apply_t2_channel(0, 1e-9, 41e-6)
        sim._apply_t2_channel(1, 1e-9, 41e-6)

    t = timeit(one, reps) * 1e6
    return {"us_per_gate_step": round(t, 1), "bond_before": bond_before,
            "bond_after": sim.state.max_bond_dim}


def segmented_forward_pass_ms(n_segments: int = 200, reps: int = 5) -> float:
    rng = np.random.default_rng(0)

    def one():
        w1 = rng.uniform(0.3, 1.0, n_segments)
        p1 = rng.uniform(-1.0, 1.0, n_segments)
        w2 = rng.uniform(0.3, 1.0, n_segments)
        p2 = rng.uniform(-1.0, 1.0, n_segments)
        j = rng.uniform(0.3, 1.0, n_segments)
        evolve_segmented(w1 * 12e6, p1 * 3.0, w2 * 12e6, p2 * 3.0,
                         j * 36e6, dt=1e-9, target=target_bell_plus())

    one()  # warmup
    return timeit(one, reps) * 1e3


def main() -> None:
    res = {
        "generated": datetime.date.today().isoformat(),
        "machine": platform.platform(),
        "python": sys.version.split()[0],
        "note": ("Dense = per 0.1 ns integration step; MPO = per "
                 "CZ + 2x per-site T2 on bond-4 entangled states. "
                 "Different units: compare scaling behaviour, not absolute "
                 "race times."),
    }
    res["machine_state"] = machine_stamp.begin()
    rk4 = {}
    for n in range(2, 8):
        rk4[n] = round(dense_rk4_us_per_step(n), 1)
        print(f"rk4  n={n}: {rk4[n]:.1f} us/step", flush=True)
    res["dense_rk4_us_per_step"] = rk4

    expm = {}
    for n in range(2, 7):
        try:
            expm[n] = round(dense_expm_us_per_step(n), 1)
            print(f"expm n={n}: {expm[n]:.1f} us/step", flush=True)
        except Exception as e:  # memory blow-up at large n
            print(f"expm n={n}: skipped ({e})", flush=True)
            break
    res["dense_expm_us_per_step"] = expm

    mpo = {}
    for n in range(2, 9):
        mpo[n] = mpo_us_per_gate_step(n)
        print(f"mpo  n={n}: {mpo[n]['us_per_gate_step']:.1f} us "
              f"(bond {mpo[n]['bond_before']}->{mpo[n]['bond_after']})",
              flush=True)
    res["mpo_entangled"] = mpo

    res["segmented_N200_forward_pass_ms"] = round(segmented_forward_pass_ms(), 3)
    print("segmented N=200 forward pass: "
          f"{res['segmented_N200_forward_pass_ms']:.3f} ms", flush=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"algo_cost_{res['generated']}.json")
    machine_stamp.finish(res["machine_state"])
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"saved {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
