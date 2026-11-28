"""QSVM = fidelity quantum kernel + classical SVM, with the kernel measured on Quantum Inspire hardware.
Importable:  import qsvm_quantum_inspire as qsvm;  qsvm.get_backend(...);  qsvm.run_qsvm(...)

One circuit per kernel entry:  encode(x_i) followed by encode(x_j)^dagger, measure all qubits; the kernel value is the
probability of reading all zeros. The training Gram matrix needs n_train*(n_train-1)/2 circuits and the test kernel
n_test*n_train circuits (diagonal entries are 1 and need no circuit). 5 train + 2 test points = 10 + 10 = 20 circuits.
Two encodings:
  'rotation'  ZZ-type feature map, one qubit per feature (x are angles in [0, pi])
  'amplitude' the (normalized) feature vector becomes the amplitudes of a state on log2(length) qubits"""
import json
import os
import time

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from sklearn.svm import SVC


# ------------------------------ backend ------------------------------
def get_backend(name, allow_emulator=False):
    """Connects to Quantum Inspire (run `qi login` once in the terminal first) and returns the named backend."""
    from qiskit_quantuminspire.qi_provider import QIProvider      # pip install qiskit-quantuminspire
    provider = QIProvider()
    names = [b.name for b in provider.backends()]
    print("backends available to you:", names)
    if name not in names:
        raise ValueError(f"backend '{name}' not found; set QI_BACKEND_NAME to one of the names printed above")
    if not allow_emulator and any(t in name.lower() for t in ("emulator", "simulator", "qx")):
        raise ValueError(f"'{name}' looks like a simulator; this study runs on hardware only (set ALLOW_EMULATOR = True to override)")
    return provider.get_backend(name)


# ------------------------------ circuits ------------------------------
def feature_map(x, reps=1, entanglement="linear"):
    """ZZ-type feature map: H, P(2x_i), then for each pair CX - P(2(pi-x_i)(pi-x_j)) - CX. x are angles in [0, pi]."""
    n = len(x)
    pairs = {"linear": [(i, i + 1) for i in range(n - 1)], "full": [(i, j) for i in range(n) for j in range(i + 1, n)],
             "none": []}[entanglement]
    qc = QuantumCircuit(n)
    for _ in range(reps):
        for q in range(n):
            qc.h(q)
        for q in range(n):
            qc.p(2.0 * float(x[q]), q)
        for i, j in pairs:
            qc.cx(i, j); qc.p(2.0 * float(np.pi - x[i]) * float(np.pi - x[j]), j); qc.cx(i, j)
    return qc


def amplitude_map(vec):
    n = int(round(np.log2(len(vec))))
    qc = QuantumCircuit(n)
    qc.append(StatePreparation(vec), range(n))
    return qc


def encode(x, encoding, reps, entanglement):
    return feature_map(x, reps, entanglement) if encoding == "rotation" else amplitude_map(x)


def kernel_circuit(x1, x2, encoding, reps, entanglement):
    qc = encode(x1, encoding, reps, entanglement)
    qc.compose(encode(x2, encoding, reps, entanglement).inverse(), inplace=True)
    qc.measure_all()
    return qc


def build_circuits(sample, encoding, reps, entanglement):
    Xtr, Xte = sample["X_train"], sample["X_test"]
    circuits = {}
    for i in range(len(Xtr)):
        for j in range(i + 1, len(Xtr)):
            circuits[f"train_{i}_{j}"] = kernel_circuit(Xtr[i], Xtr[j], encoding, reps, entanglement)
    for t in range(len(Xte)):
        for i in range(len(Xtr)):
            circuits[f"test_{t}_{i}"] = kernel_circuit(Xte[t], Xtr[i], encoding, reps, entanglement)
    return circuits


def two_qubit_gates(qc):
    return sum(1 for inst in qc.data if inst.operation.name not in ("measure", "barrier") and len(inst.qubits) == 2)


def prob_all_zeros(counts):
    total = sum(counts.values())
    return sum(v for k, v in counts.items() if set(k.replace(" ", "")) <= {"0"}) / total


# ------------------------------ run ------------------------------
def run_qsvm(sample, out_dir, backend, encoding, shots=1024, reps=1, entanglement="linear", max_two_qubit_gates=None, C=1.0):
    """Runs every kernel circuit on the backend, builds the kernels, fits the SVM and predicts the test points.
    max_two_qubit_gates=None means no limit (the counts are printed anyway)."""
    os.makedirs(out_dir, exist_ok=True)
    circuits = build_circuits(sample, encoding, reps, entanglement)
    n_train, n_test = len(sample["X_train"]), len(sample["X_test"])
    n_qubits = next(iter(circuits.values())).num_qubits
    print(f"QSVM ({encoding} encoding): {n_train} train + {n_test} test points, {n_qubits} qubits, {sample['description']}, "
          f"{len(circuits)} circuits, {shots} shots each")
    if len(set(sample["y_train"])) < 2:
        raise ValueError("the training sample needs both classes")

    to_run, gates = {}, {}
    for cid, qc in circuits.items():
        tqc = transpile(qc, backend, optimization_level=1)
        gates[cid] = two_qubit_gates(tqc)
        to_run[cid] = tqc
    print(f"two-qubit gates per circuit after transpiling: min {min(gates.values())}, max {max(gates.values())}")
    if max_two_qubit_gates is not None and max(gates.values()) > max_two_qubit_gates:
        raise RuntimeError(f"a circuit has {max(gates.values())} two-qubit gates (limit {max_two_qubit_gates})")
    info = dict(encoding=encoding, shots=shots, reps=reps, entanglement=entanglement, n_circuits=len(circuits), n_qubits=n_qubits,
                description=sample["description"], train_row_id=sample["train_row_id"], test_row_id=sample["test_row_id"],
                y_train=sample["y_train"].tolist(), y_test=sample["y_test"].tolist(), two_qubit_gates=gates,
                backend=getattr(backend, "name", None), started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    # ---- submit one circuit at a time, save counts after every circuit
    counts = {}
    for k, (cid, tqc) in enumerate(to_run.items(), 1):
        t0 = time.time()
        job = backend.run(tqc, shots=shots)
        counts[cid] = {str(b): int(v) for b, v in job.result().get_counts().items()}
        json.dump(counts, open(os.path.join(out_dir, "qsvm_counts.json"), "w"))
        print(f"  circuit {k}/{len(to_run)} ({cid}) done in {time.time() - t0:.0f}s, P(all zeros) = {prob_all_zeros(counts[cid]):.4f}", flush=True)

    # ---- kernels, SVM, predictions
    K_train = np.eye(n_train)
    for i in range(n_train):
        for j in range(i + 1, n_train):
            K_train[i, j] = K_train[j, i] = prob_all_zeros(counts[f"train_{i}_{j}"])
    K_test = np.array([[prob_all_zeros(counts[f"test_{t}_{i}"]) for i in range(n_train)] for t in range(n_test)])
    w, V = np.linalg.eigh((K_train + K_train.T) / 2)                    # hardware noise can make the Gram matrix non-PSD
    K_fit = (V * np.clip(w, 0, None)) @ V.T
    svc = SVC(kernel="precomputed", C=C, class_weight="balanced").fit(K_fit, sample["y_train"])
    score, pred = svc.decision_function(K_test), svc.predict(K_test)
    print("\ntrain kernel matrix (measured):\n", np.round(K_train, 4))
    print("test kernel (rows = test points, columns = train points):\n", np.round(K_test, 4))
    print("\ntrue labels:", sample["y_test"].tolist(), "| predicted:", pred.tolist(), "| decision values:", np.round(score, 3).tolist())
    print("(2 test points only: this is a plumbing test, not a performance result)")
    pd.DataFrame(K_train).to_csv(os.path.join(out_dir, "kernel_train.csv"), index=False)
    pd.DataFrame(K_test).to_csv(os.path.join(out_dir, "kernel_test.csv"), index=False)
    pd.DataFrame({"row_id": sample["test_row_id"], "true": sample["y_test"], "predicted": pred, "decision_value": score}
                 ).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    info.update(finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), predicted=pred.tolist())
    json.dump(info, open(os.path.join(out_dir, "qsvm_run_info.json"), "w"), indent=1, default=str)
    print(f"QSVM results saved in {out_dir}")
    return info
