"""MPO bond-4 anchor re-run, n=2..8 (same protocol as bench_algo_cost.py).

Companion receipt for the 2026-12-03 sec3 table refresh: the committed
2026-11-30 receipt (algo_cost_2026-11-30.json) was measured under load
(non-monotonic in n); this re-runs the identical protocol
(one round of RX(pi/2) + NN-CZ at max_bond_dim=32, natural bond-4 state,
gate step = CZ(0,1) + 2x per-site T2 at t2=41e-6 s, best-of-20) at
n=2..8 so the whole table column comes from one tight receipt.

Imports the anchor verbatim from the committed bench_mpo_bond_sweep.py
(asserts its sha256 first) -- no protocol re-implementation.

Usage:  python benchmarks/bench_mpo_anchor.py
Output: benchmarks/results/mpo_anchor_2026-12-03.json
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import sys

import machine_stamp

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

EXPECTED_SWEEP_SHA = "6ecd285af754c4d25b76"  # benchmarks/bench_mpo_bond_sweep.py (12-03: machine-state stamp added, metadata-only; anchor function unchanged)

TAG = sys.argv[1] if len(sys.argv) > 1 else ""
OUT = os.path.join(REPO, "benchmarks", "results",
                   "mpo_anchor_2026-12-03" + ("-" + TAG if TAG else "") + ".json")


def main() -> None:
    sweep_path = os.path.join(REPO, "benchmarks", "bench_mpo_bond_sweep.py")
    sha = hashlib.sha256(open(sweep_path, "rb").read()).hexdigest()
    assert sha.startswith(EXPECTED_SWEEP_SHA), f"sweep script moved: {sha[:20]}..."

    from bench_mpo_bond_sweep import original_cluster_anchor  # noqa: E402

    res = {
        "generated": datetime.date.today().isoformat(),
        "machine": platform.platform(),
        "python": sys.version.split()[0],
        "note": ("us per gate step (CZ(0,1) + 2x per-site T2, t2=41e-6 s, "
                 "best-of-20) on the natural bond-4 cluster state; identical "
                 "protocol to bench_algo_cost.py (2026-11-30 receipt) and to "
                 "bench_mpo_bond_sweep.py's bond4_anchor (sha-verified at "
                 "start). n=2..8 in one run for a single tight table column."),
        "us_per_gate_step": {},
    }
    res["machine_state"] = machine_stamp.begin()
    for n in range(2, 9):
        t = original_cluster_anchor(n)
        res["us_per_gate_step"][str(n)] = round(t, 1)
        print(f"anchor bond4 n={n}: {t:9.1f} us", flush=True)
    machine_stamp.finish(res["machine_state"])
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
