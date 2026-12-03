"""MPO bond-dimension cost sweep for SiliQun.

Companion to benchmarks/bench_algo_cost.py: that receipt measured the MPO
gate step at the natural bond-4 cluster state. This sweep answers the
follow-up question -- what does a gate step cost when the state's
density-matrix MPO is saturated at bond B (B = 4, 8, 16, 32)?

Protocol (gate step identical to bench_algo_cost.py: CZ(0,1) + per-site
T2 on sites 0,1 with t2 = 41e-6 s, best-of-20):
  * state construction: rounds of [RX(pi/2) on every site, then the
    nearest-neighbour CZ chain] with the simulator's max_bond_dim = B.
    Rounds push the cut entanglement past B until the state saturates
    the bond budget (1-D random-cluster style; verified per point).
  * the bond-4 anchor repeats the ORIGINAL protocol (one round,
    max_bond_dim=32, natural cluster state) so the new B=4 row is
    comparable with the 2026-11-30 receipt.

Usage (from the repo root):  python benchmarks/bench_mpo_bond_sweep.py
Output: benchmarks/results/mpo_bond_sweep_<date>.json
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
from siliqun.physics.devices.profiles import get_device_profile

OUT_DIR = os.path.join(REPO, "benchmarks", "results")
T2 = 41e-6  # s, SiMOS nominal (SiMOS v2.1, Tanttu 2024)


def timeit(fn, reps: int) -> float:
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def build_saturated(n: int, bond: int, max_rounds: int = 8):
    """RX(pi/2) all sites + NN-CZ chain, repeated until the state
    saturates max_bond_dim == bond (or max_rounds is exhausted)."""
    sim = MPODensityMatrixSimulator(get_device_profile("simos", n_qubits=n),
                                    MPOSimConfig(max_bond_dim=bond))
    rounds = 0
    for _ in range(max_rounds):
        for i in range(n):
            sim.apply_rx(np.pi / 2, i)
        for i in range(n - 1):
            sim.apply_cz(i, i + 1)
        rounds += 1
        if sim.state.max_bond_dim >= bond:
            break
    return sim, rounds


def gate_step_time_us(sim, reps: int = 20) -> float:
    def one():
        sim.apply_cz(0, 1)
        sim._apply_t2_channel(0, 1e-9, T2)
        sim._apply_t2_channel(1, 1e-9, T2)

    return timeit(one, reps) * 1e6


def original_cluster_anchor(n: int, reps: int = 20) -> float:
    """The 2026-11-30 protocol: one round, max_bond_dim=32, natural bond 4."""
    sim = MPODensityMatrixSimulator(get_device_profile("simos", n_qubits=n),
                                    MPOSimConfig(max_bond_dim=32))
    for i in range(n):
        sim.apply_rx(np.pi / 2, i)
    for i in range(n - 1):
        sim.apply_cz(i, i + 1)
    assert sim.state.max_bond_dim == 4, f"expected bond 4, got {sim.state.max_bond_dim}"
    return gate_step_time_us(sim, reps)


def main() -> None:
    res = {
        "generated": datetime.date.today().isoformat(),
        "machine": platform.platform(),
        "python": sys.version.split()[0],
        "note": ("us per gate step (CZ(0,1) + 2x per-site T2, t2=41e-6 s, "
                 "best-of-20) as the state's density-matrix MPO bond budget "
                 "B is raised. State = R rounds of [RX(pi/2) all sites + "
                 "NN-CZ chain] at max_bond_dim=B, until saturated. "
                 "bond4_anchor repeats the 2026-11-30 receipt protocol "
                 "(one round, max_bond_dim=32, natural bond-4 cluster)."),
    }
    res["machine_state"] = machine_stamp.begin()
    cost, rounds, bond = {}, {}, {}
    for B in (4, 8, 16, 32):
        cost[str(B)], rounds[str(B)], bond[str(B)] = {}, {}, {}
        for n in range(3, 9):
            sim, r = build_saturated(n, B)
            t = gate_step_time_us(sim)
            cost[str(B)][str(n)] = round(t, 1)
            rounds[str(B)][str(n)] = r
            bond[str(B)][str(n)] = sim.state.max_bond_dim
            print(f"B={B:<3d} n={n}: {t:9.1f} us  (bond={sim.state.max_bond_dim}, "
                  f"rounds={r})", flush=True)
    res["us_per_gate_step_by_bond"] = cost
    res["rounds_to_saturate"] = rounds
    res["achieved_bond"] = bond
    anchor = {}
    for n in range(3, 9):
        anchor[str(n)] = round(original_cluster_anchor(n), 1)
        print(f"anchor bond4 n={n}: {anchor[str(n)]:.1f} us (orig protocol)", flush=True)
    res["bond4_anchor_us_per_gate_step"] = anchor
    machine_stamp.finish(res["machine_state"])

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, f"mpo_bond_sweep_{res['generated']}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"saved {os.path.relpath(out, REPO)}")


if __name__ == "__main__":
    main()
