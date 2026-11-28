"""Minimal check that Quantum Inspire works: runs a few tiny circuits and compares the counts with what is expected.
Run:  python qitest.py"""
import json
import os
import time

from qiskit import QuantumCircuit, transpile
from qiskit_quantuminspire.qi_provider import QIProvider

# ------------------------------ settings ------------------------------
BACKEND_NAME = "Tuna-17"
SHOTS = 1024
TOLERANCE = 0.15          # each expected outcome must be within this of its ideal probability
MIN_EXPECTED_MASS = 0.80  # at least this share of all shots must land on the expected outcomes
RESULTS_DIR = "results"
# -----------------------------------------------------------------------


def circuit(n, gates):
    qc = QuantumCircuit(n)
    gates(qc)
    qc.measure_all()
    return qc


# name -> (circuit, expected outcome probabilities)
TESTS = {
    "nothing_1q": (circuit(1, lambda qc: None), {"0": 1.0}),
    "x_1q": (circuit(1, lambda qc: qc.x(0)), {"1": 1.0}),
    "h_1q": (circuit(1, lambda qc: qc.h(0)), {"0": 0.5, "1": 0.5}),
    "x_on_3_qubits": (circuit(3, lambda qc: [qc.x(0), qc.x(1), qc.x(2)]), {"111": 1.0}),
    "bell_2q": (circuit(2, lambda qc: [qc.h(0), qc.cx(0, 1)]), {"00": 0.5, "11": 0.5}),
    "ghz_3q": (circuit(3, lambda qc: [qc.h(0), qc.cx(0, 1), qc.cx(1, 2)]), {"000": 0.5, "111": 0.5}),
}

provider = QIProvider()
names = [b.name for b in provider.backends()]
print("backends available to you:", names)
if BACKEND_NAME not in names:
    raise SystemExit(f"backend '{BACKEND_NAME}' not found; change BACKEND_NAME to one of the names above")
backend = provider.get_backend(BACKEND_NAME)
print(f"\nrunning {len(TESTS)} circuits on {BACKEND_NAME}, {SHOTS} shots each\n")

results = {}
for name, (qc, expected) in TESTS.items():
    t0 = time.time()
    try:
        counts = {str(k).replace(" ", ""): int(v) for k, v in backend.run(transpile(qc, backend, optimization_level=1), shots=SHOTS).result().get_counts().items()}
        total = sum(counts.values())
        mass = sum(counts.get(k, 0) for k in expected) / total
        worst = max(abs(counts.get(k, 0) / total - p) for k, p in expected.items())
        ok = mass >= MIN_EXPECTED_MASS and worst <= TOLERANCE
        results[name] = dict(counts=counts, expected=expected, expected_mass=mass, worst_deviation=worst, passed=ok, seconds=time.time() - t0)
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:4]
        print(f"{'PASS' if ok else 'FAIL'}  {name:14s} expected {expected}  measured top outcomes {top}  mass on expected {mass:.3f}  ({time.time() - t0:.0f}s)")
    except Exception as e:                                   # keep going: one failed job must not hide the others
        results[name] = dict(expected=expected, passed=False, error=str(e)[:1500], seconds=time.time() - t0)
        print(f"ERROR {name:14s} {str(e)[:300]}")

n_pass = sum(r["passed"] for r in results.values())
print(f"\n{n_pass} of {len(TESTS)} circuits passed")
out_dir = os.path.join(RESULTS_DIR, "qitest_" + time.strftime("%Y-%m-%d_%H%M%S"))
os.makedirs(out_dir, exist_ok=True)
json.dump(dict(backend=BACKEND_NAME, shots=SHOTS, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), results=results),
          open(os.path.join(out_dir, "qitest_results.json"), "w"), indent=1)
print("saved in", out_dir)
