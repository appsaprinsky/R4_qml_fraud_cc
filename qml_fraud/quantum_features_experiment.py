"""Quantum feature generation on Quantum Inspire (Tuna-17) to augment XGBoost. Separate experiment; no existing file is modified.

Pipeline:  original features -> quantum feature generation (10 architectures: A1-A5 amplitude, B1-B5 angle)
           -> PCA on the quantum features (PCS) -> original + selected quantum features -> XGBoost.
Three XGBoost experiments per architecture on the SAME sampled rows:
  1 original features only | 2 selected quantum features only | 3 original + selected quantum features (primary)
No simulator is used anywhere in this file: every quantum feature comes from counts returned by the hardware.
Reuses data_prepare.py (cleaning, day split, scaling), xgb_baseline.py (XGBoost configuration and metrics) and qsvm_quantum_inspire.get_backend.
Run:  python quantum_features_experiment.py     (all settings are the variables below)"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import StatePreparation
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import data_prepare
import qsvm_quantum_inspire as qsvm
import xgb_baseline

# ------------------------------ settings ------------------------------
# data preparation: the same values as in main.py
DATA_PATH = "phpKo8OWT.arff"
SPLIT_SECONDS = 86400
DEDUPE_EXACT = True
DEDUPE_WITHIN_DAY_IGNORING_TIME = True
DROP_TEST_ROWS_SEEN_IN_TRAIN = True
DROP_TIME = True
ADD_HOUR = False
LOG_AMOUNT = False
SCALE_AMOUNT = False
VAL_FRACTION = 0.2

# sample sent to the quantum hardware: train rows from the day-1 fitting part, validation rows from the last 20% of day 1, test rows from day 2
# (placeholder sizes: the natural fraud rate of 0.17% would give almost no frauds, so frauds are enriched; check the cost printout, then set your own)
N_TRAIN, N_FRAUD_TRAIN = 30, 8
N_VAL, N_FRAUD_VAL = 10, 3
N_TEST, N_FRAUD_TEST = 30, 8
SAMPLE_SEED = 42

# quantum feature generation
AMPLITUDE_N_QUBITS = 5            # 29 features fit into 2**5 = 32 amplitudes; fewer qubits -> PCA to 2**n components (fitted on the day-1 fitting part)
ANGLE_N_QUBITS = 17               # angle encoding: PCA to this many components (fitted on the day-1 fitting part), one qubit each
MEASURE_BASES = ["Z"]             # "Z" only is the cheapest; adding "X" and/or "Y" multiplies the number of circuits
ADD_ZZ_CORRELATIONS = False       # add <Z_i Z_j> of coupled neighbours (computed from the same Z shots, no extra circuits)
CIRCUIT_SEED = 7                  # seeds the fixed rotation angles of every architecture (saved in config.json)
ARCHITECTURES_TO_RUN = None       # None = all ten, or e.g. ["A1", "B1"]
SHOTS = 1024

# PCS = PCA on the quantum features, fitted on the training rows only
N_SELECTED_QUANTUM_FEATURES = 4   # number of principal components kept

# XGBoost: reuses xgb_baseline.py
XGB_SEEDS = [42]
TUNE_TRIALS = 0
IMBALANCE = "none"
BOOTSTRAPS = 1000                 # paired bootstrap of delta-AP over the test rows

# hardware
BACKEND_NAME = "Tuna-17"
MAX_CIRCUITS = 800                # stop before submitting if more NEW circuits than this are needed (raise it on purpose)
RETRIES = 2                       # extra attempts for a failed circuit
JOBS_IN_FLIGHT = 1                # circuits submitted before waiting for their results (platform limit: 5 jobs per batch, 5 batches)
RUN_NAME = "qfeat_run1"           # fixed name so an interrupted run resumes; change it to start from scratch
RESULTS_DIR = "results"
# -----------------------------------------------------------------------

# ------------------------------ architectures ------------------------------
# steps: ("enc", gates) angle encoding of every qubit | ("rot", gates) fixed seeded rotations | ("ent", pattern) CZ gates
#   linear        CZ along a path of coupled qubits (one layer)
#   linear_brick  the same path, even bonds then odd bonds
#   edges_k       k-th layer of disjoint couplers taken from the real coupling map
#   all_edges     every coupler of the chosen qubits (several layers)
ARCHITECTURES = {
    "A1": dict(encoding="amplitude", steps=[], note="state preparation only (baseline)"),
    "A2": dict(encoding="amplitude", steps=[("rot", ("ry", "rz"))], note="+ one local rotation layer, no entanglement"),
    "A3": dict(encoding="amplitude", steps=[("rot", ("ry", "rz")), ("ent", "linear"), ("rot", ("ry",))], note="+ rotations, one linear entangling layer, rotations"),
    "A4": dict(encoding="amplitude", steps=[("rot", ("ry", "rz", "rx")), ("ent", "linear_brick")] * 3, note="3 x (rotations + brick linear entanglement)"),
    "A5": dict(encoding="amplitude", steps=[("rot", ("ry", "rz")), ("ent", "edges_0"), ("rot", ("ry", "rz")), ("ent", "edges_1"), ("rot", ("rx",))],
               note="connectivity-aware: alternating coupler layers from the real coupling map"),
    "B1": dict(encoding="angle", steps=[("enc", ("ry",))], note="RY(x) only, separable (baseline)"),
    "B2": dict(encoding="angle", steps=[("enc", ("ry",)), ("ent", "linear")], note="RY(x) + one linear entangling layer"),
    "B3": dict(encoding="angle", steps=[("enc", ("ry",)), ("rot", ("rz",)), ("ent", "linear_brick")] * 3, note="3 x data re-uploading + RZ + brick linear entanglement"),
    "B4": dict(encoding="angle", steps=[("enc", ("ry",)), ("rot", ("rz", "rx")), ("ent", "all_edges")] * 3, note="3 x re-uploading + rotations + all couplers"),
    "B5": dict(encoding="angle", steps=[("enc", ("ry",)), ("rot", ("rz",)), ("ent", "edges_0"), ("enc", ("rx",)), ("rot", ("rz",)), ("ent", "edges_1")],
               note="re-uploading with alternating axes and alternating coupler layers from the real coupling map"),
}


# ------------------------------ logging ------------------------------
class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
    def flush(self):
        for f in self.files:
            f.flush()


# ------------------------------ 1. data preparation and sampling ------------------------------
def prepare_data():
    """Existing pipeline (data_prepare.prepare) with the same cleaning, day split and scaling as main.py."""
    return data_prepare.prepare(DATA_PATH, SPLIT_SECONDS, DEDUPE_EXACT, DEDUPE_WITHIN_DAY_IGNORING_TIME, DROP_TEST_ROWS_SEEN_IN_TRAIN,
                                DROP_TIME, ADD_HOUR, LOG_AMOUNT, SCALE_AMOUNT, VAL_FRACTION)


def draw_rows(part, n, n_fraud, rng):
    fr = part[part.Class == 1].sample(n_fraud, random_state=int(rng.integers(1 << 30)))
    lg = part[part.Class == 0].sample(n - n_fraud, random_state=int(rng.integers(1 << 30)))
    return pd.concat([fr, lg]).sample(frac=1, random_state=int(rng.integers(1 << 30)))


def sample_rows(prep):
    """Same rows for every architecture and every experiment. Temporal split kept: train/val from day 1, test from day 2."""
    rng = np.random.default_rng(SAMPLE_SEED)
    rows = dict(train=draw_rows(prep["fit"], N_TRAIN, N_FRAUD_TRAIN, rng), val=draw_rows(prep["val"], N_VAL, N_FRAUD_VAL, rng),
                test=draw_rows(prep["test"], N_TEST, N_FRAUD_TEST, rng))
    for k, d in rows.items():
        print(f"  {k}: {len(d)} rows, {int(d.Class.sum())} frauds, row ids {d.row_id.tolist()[:6]}...")
    return rows


# ------------------------------ 2. quantum inputs (fitted on the day-1 fitting part only) ------------------------------
def model_columns(prep):
    return [c for c in prep["features"] if c != "Time"]


def amplitude_inputs(prep, rows, n_qubits):
    """Standardize (fitting part) -> optional PCA to 2**n components (fitting part) -> zero-pad -> unit length."""
    cols, fit = model_columns(prep), prep["fit"]
    sc = StandardScaler().fit(fit[cols])
    size = 2 ** n_qubits
    pca = PCA(n_components=size, random_state=0).fit(sc.transform(fit[cols])) if len(cols) > size else None

    def vec(d):
        x = sc.transform(d[cols])
        x = pca.transform(x) if pca is not None else np.hstack([x, np.zeros((len(x), size - x.shape[1]))])
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    return {k: vec(d) for k, d in rows.items()}


def angle_inputs(prep, rows, n_qubits):
    """Reuses data_prepare.encode_rotation_pca: standardize, PCA to n_qubits components, scale to angles in [0, pi]."""
    both = dict(train=pd.concat([rows["train"], rows["val"]]), test=rows["test"])
    enc = data_prepare.encode_rotation_pca(prep, both, n_qubits, True, verbose=True)
    n_tr = len(rows["train"])
    return dict(train=enc["X_train"][:n_tr], val=enc["X_train"][n_tr:], test=enc["X_test"])


# ------------------------------ 3. hardware connectivity ------------------------------
def inspect_backend(backend):
    """Reads the real coupling map and gate set from the backend. Raises if it cannot (no full connectivity is ever assumed)."""
    cm = getattr(backend, "coupling_map", None)
    if cm is None:
        cm = backend.target.build_coupling_map()
    edges = sorted({tuple(sorted(e)) for e in cm.get_edges()})
    ops = sorted(getattr(backend, "operation_names", None) or backend.target.operation_names)
    n = backend.num_qubits if hasattr(backend, "num_qubits") else backend.target.num_qubits
    info = dict(name=str(backend.name), num_qubits=int(n), n_couplers=len(edges), edges=edges, operation_names=ops)
    print(f"backend {info['name']}: {n} qubits, {len(edges)} couplers, native operations {ops}")
    return info


def longest_path(edges, want):
    adj = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    best = []

    def dfs(path, seen):
        nonlocal best
        if len(path) > len(best):
            best = path[:]
        if len(best) >= want:
            return True
        for nb in sorted(adj[path[-1]]):
            if nb not in seen:
                seen.add(nb); path.append(nb)
                if dfs(path, seen):
                    return True
                path.pop(); seen.discard(nb)
        return False

    for s in sorted(adj, key=lambda v: len(adj[v])):
        if dfs([s], {s}):
            break
    return best


def matching_layers(pairs):
    layers = []
    for p in pairs:
        for layer in layers:
            if all(set(p).isdisjoint(q) for q in layer):
                layer.append(p); break
        else:
            layers.append([p])
    return layers


def make_context(backend_info, n_qubits):
    """Maps logical qubit i to a physical qubit along a path of coupled qubits; builds the entangling patterns on real couplers."""
    edges, n_phys = [tuple(e) for e in backend_info["edges"]], backend_info["num_qubits"]
    path = longest_path(edges, n_qubits)
    layout = path + [q for q in range(n_phys) if q not in path][: max(0, n_qubits - len(path))]
    layout = layout[:n_qubits]
    pos = {p: i for i, p in enumerate(layout)}
    chosen_edges = [(pos[a], pos[b]) for a, b in edges if a in pos and b in pos]
    chain = [(i, i + 1) for i in range(len(path) - 1)]
    ctx = dict(n=n_qubits, layout=layout, path_length=len(path), chain=chain, chain_even=chain[0::2], chain_odd=chain[1::2],
               edge_layers=matching_layers(sorted(chosen_edges)), n_chosen_couplers=len(chosen_edges))
    if len(path) < n_qubits:
        print(f"  note: no coupled path of {n_qubits} qubits found; longest is {len(path)}, so 'linear' entanglement covers only those")
    return ctx


# ------------------------------ 4. circuit architectures ------------------------------
def ent_pairs(pattern, ctx):
    if pattern == "linear":
        return [ctx["chain"]]
    if pattern == "linear_brick":
        return [ctx["chain_even"], ctx["chain_odd"]]
    if pattern == "all_edges":
        return ctx["edge_layers"]
    if pattern.startswith("edges_"):
        k = int(pattern.split("_")[1])
        return [ctx["edge_layers"][k % len(ctx["edge_layers"])]]
    raise ValueError(pattern)


def rotation_parameters(name, ctx):
    """Fixed, reproducible rotation angles and re-upload scales for one architecture (seeded by CIRCUIT_SEED and the name)."""
    rng = np.random.default_rng([CIRCUIT_SEED, int(hashlib.md5(name.encode()).hexdigest()[:8], 16)])
    n_steps = len(ARCHITECTURES[name]["steps"])
    return dict(angles=rng.uniform(0, 2 * np.pi, size=(n_steps, ctx["n"], 3)).round(6).tolist(),
                scales=rng.uniform(0.5, 1.5, size=(n_steps, ctx["n"])).round(6).tolist())


def build_circuit(name, x, ctx, params, basis):
    """One circuit for one data row x. Logical qubit i is placed on physical qubit ctx['layout'][i] when compiling."""
    spec, n = ARCHITECTURES[name], ctx["n"]
    qc = QuantumCircuit(n)
    if spec["encoding"] == "amplitude":
        qc.append(StatePreparation(x), range(n))
    n_enc = 0
    for s, (kind, arg) in enumerate(spec["steps"]):
        if kind == "enc":
            scale = np.ones(n) if n_enc == 0 else np.array(params["scales"][s])
            n_enc += 1
            for g in arg:
                for q in range(n):
                    getattr(qc, g)(float(scale[q] * x[q]), q)
        elif kind == "rot":
            for k, g in enumerate(arg):
                for q in range(n):
                    getattr(qc, g)(float(params["angles"][s][q][k]), q)
        else:
            for layer in ent_pairs(arg, ctx):
                for a, b in layer:
                    qc.cz(a, b)
    if basis == "X":
        qc.h(range(n))
    elif basis == "Y":
        qc.sdg(range(n)); qc.h(range(n))
    qc.measure_all()
    return qc


def compile_statistics(backend, names, inputs, ctxs, params):
    """Compiles one example circuit per architecture for the real backend; documents depth and gate counts."""
    stats = {}
    for name in names:
        enc = ARCHITECTURES[name]["encoding"]
        qc = build_circuit(name, inputs[enc]["train"][0], ctxs[enc], params[name], "Z")
        try:
            t = transpile(qc, backend, initial_layout=ctxs[enc]["layout"], optimization_level=1)
            stats[name] = dict(encoding=enc, n_qubits=ctxs[enc]["n"], depth=t.depth(), two_qubit_gates=qsvm.two_qubit_gates(t),
                               ops=dict(t.count_ops()), compiled=True, note=ARCHITECTURES[name]["note"])
        except Exception as e:
            stats[name] = dict(encoding=enc, n_qubits=ctxs[enc]["n"], compiled=False, error=str(e)[:300], note=ARCHITECTURES[name]["note"])
        s = stats[name]
        print(f"  {name} ({enc}, {s['n_qubits']} qubits): " + (f"depth {s['depth']}, two-qubit gates {s['two_qubit_gates']}" if s["compiled"] else f"DID NOT COMPILE: {s['error']}"))
    return stats


# ------------------------------ 5. cost, execution, checkpointing ------------------------------
def circuit_key(name, split, row_id, basis, x, params):
    h = hashlib.sha256(f"{name}|{split}|{row_id}|{basis}|{SHOTS}|{BACKEND_NAME}|{CIRCUIT_SEED}".encode() + np.asarray(x, float).tobytes()
                       + json.dumps(params).encode()).hexdigest()
    return h


def plan_jobs(names, rows, inputs, ctxs, params):
    jobs = []
    for name in names:
        enc = ARCHITECTURES[name]["encoding"]
        for split, d in rows.items():
            for i, rid in enumerate(d.row_id.tolist()):
                for basis in MEASURE_BASES:
                    x = inputs[enc][split][i]
                    jobs.append(dict(id=f"{name}|{split}|{rid}|{basis}", name=name, split=split, row_id=rid, basis=basis, x=x,
                                     key=circuit_key(name, split, rid, basis, x, params[name])))
    return jobs


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line); cache[r["key"]] = r
    return cache


def execute(backend, todo, ctxs, params, cache, cache_path):
    """Runs missing circuits, saving every result immediately (resume-safe). Returns the list of failed circuits."""
    failed, t0 = [], time.time()
    for c0 in range(0, len(todo), JOBS_IN_FLIGHT):
        batch, submitted = todo[c0:c0 + JOBS_IN_FLIGHT], []
        for j in batch:
            enc = ARCHITECTURES[j["name"]]["encoding"]
            qc = build_circuit(j["name"], j["x"], ctxs[enc], params[j["name"]], j["basis"])
            tqc = transpile(qc, backend, initial_layout=ctxs[enc]["layout"], optimization_level=1)
            try:
                submitted.append((j, tqc, backend.run(tqc, shots=SHOTS)))
            except Exception as e:
                submitted.append((j, tqc, e))
        for j, tqc, job in submitted:
            err = job if isinstance(job, Exception) else None
            for attempt in range(RETRIES + 1):
                try:
                    if err is not None:
                        raise err
                    counts = {str(k).replace(" ", ""): int(v) for k, v in job.result().get_counts().items()}
                    rec = dict(key=j["key"], id=j["id"], counts=counts, backend=BACKEND_NAME, shots=SHOTS, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                    cache[j["key"]] = rec
                    with open(cache_path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
                    err = None
                    break
                except Exception as e:
                    err = e
                    if attempt < RETRIES:
                        time.sleep(5)
                        try:
                            job = backend.run(tqc, shots=SHOTS); err = None
                        except Exception as e2:
                            err = e2
            if err is not None:
                failed.append((j["id"], str(err)[:200]))
        done = min(c0 + JOBS_IN_FLIGHT, len(todo))
        if done % 10 == 0 or done == len(todo):
            print(f"  {done}/{len(todo)} circuits, {time.time() - t0:.0f}s, failed so far {len(failed)}", flush=True)
    return failed


# ------------------------------ 6. quantum features from counts ------------------------------
def expectation_z(counts, n):
    total, e = sum(counts.values()), np.zeros(n)
    for bits, v in counts.items():
        b = bits[::-1]                       # qiskit order: rightmost character = qubit 0
        for q in range(n):
            e[q] += v * (1 if b[q] == "0" else -1)
    return e / total


def zz_correlations(counts, pairs):
    total, out = sum(counts.values()), np.zeros(len(pairs))
    for bits, v in counts.items():
        b = bits[::-1]
        for k, (i, j) in enumerate(pairs):
            out[k] += v * (1 if b[i] == b[j] else -1)
    return out / total


def quantum_features(name, split, rows, ctx, cache, params, inputs):
    enc, n = ARCHITECTURES[name]["encoding"], ctx["n"]
    names = [f"{name}_{b}{q}" for b in MEASURE_BASES for q in range(n)]
    if ADD_ZZ_CORRELATIONS:
        names += [f"{name}_ZZ{i}_{j}" for i, j in ctx["chain"]]
    F = []
    for i, rid in enumerate(rows[split].row_id.tolist()):
        x = inputs[enc][split][i]
        parts = []
        for b in MEASURE_BASES:
            counts = cache[circuit_key(name, split, rid, b, x, params[name])]["counts"]
            parts.append(expectation_z(counts, n))
            if b == "Z" and ADD_ZZ_CORRELATIONS:
                zz = zz_correlations(counts, ctx["chain"])
        F.append(np.concatenate(parts + ([zz] if ADD_ZZ_CORRELATIONS and "Z" in MEASURE_BASES else [])))
    return pd.DataFrame(F, columns=names, index=rows[split].index)


# ------------------------------ 7. PCS: PCA on quantum features (training rows only) ------------------------------
def select_quantum_features(name, Ftr, Fva, Fte, k):
    sc = StandardScaler().fit(Ftr)
    k = int(min(k, Ftr.shape[1], len(Ftr) - 1))
    pca = PCA(n_components=k, random_state=0).fit(sc.transform(Ftr))
    cols = [f"{name}_pc{i + 1}" for i in range(k)]
    f = lambda F: pd.DataFrame(pca.transform(sc.transform(F)), columns=cols, index=F.index)
    return f(Ftr), f(Fva), f(Fte), float(pca.explained_variance_ratio_.sum())


# ------------------------------ 8. XGBoost experiments (reuses xgb_baseline.run) ------------------------------
def xgb_prep(Xf, Xv, Xt, rows):
    return dict(X_fit=Xf, y_fit=rows["train"].Class.values, X_val=Xv, y_val=rows["val"].Class.values, X_test=Xt,
                y_test=rows["test"].Class.values, test=rows["test"])


def run_xgb(prep_x, out_dir, seed):
    s = xgb_baseline.run(prep_x, out_dir, tune_trials=TUNE_TRIALS, imbalance=IMBALANCE, shuffle_check=False, seed=seed, verbose=False)
    m = pd.read_csv(os.path.join(out_dir, "metrics.csv")).iloc[0]
    pr = pd.read_csv(os.path.join(out_dir, "pr_curve.csv"))
    out = dict(ap=s["test_pr_auc"], roc_auc=s["test_roc_auc"], precision=m["precision"], recall=m["recall"], f1=m["f1"], mcc=m["mcc"],
               recall_at_1pct_fpr=s["test_recall_at_1pct_fpr"])
    for lvl in (0.5, 0.8):
        ok = pr[pr.recall >= lvl]
        out[f"precision_at_recall_{lvl}"] = float(ok.precision.max()) if len(ok) else 0.0
    return out


def paired_delta_ap(dir1, dir3, y, n_boot, seed=0):
    """Bootstrap of AP(orig+quantum) - AP(orig) over the test rows (same rows, same resamples for both models)."""
    s1 = pd.read_csv(os.path.join(dir1, "test_predictions.csv"))["score"].values
    s3 = pd.read_csv(os.path.join(dir3, "test_predictions.csv"))["score"].values
    rng, pos, neg = np.random.default_rng(seed), np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(average_precision_score(y[i], s3[i]) - average_precision_score(y[i], s1[i]))
    return d


# ------------------------------ 9. main ------------------------------
def main():
    out_dir = os.path.join(RESULTS_DIR, RUN_NAME)
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "log.txt"), "a")
    sys.stdout = Tee(sys.__stdout__, log)
    print(f"\n===== run {RUN_NAME}, {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    names = ARCHITECTURES_TO_RUN or list(ARCHITECTURES)

    prep = prepare_data()
    print("sampled rows:")
    rows = sample_rows(prep)
    inputs = dict(amplitude=amplitude_inputs(prep, rows, AMPLITUDE_N_QUBITS), angle=angle_inputs(prep, rows, ANGLE_N_QUBITS))

    # ---- cost estimate before anything is submitted
    n_rows = N_TRAIN + N_VAL + N_TEST
    per_arch = n_rows * len(MEASURE_BASES)
    cache_path = os.path.join(out_dir, "qpu_counts.jsonl")
    cache = load_cache(cache_path)
    print(f"\ncost: {n_rows} rows x {len(MEASURE_BASES)} measurement setting(s) = {per_arch} circuits per architecture, {len(names)} architectures "
          f"-> {per_arch * len(names)} circuits ({-(-per_arch * len(names) // 25)} cycles of 25), {SHOTS} shots each = {per_arch * len(names) * SHOTS:,} shots; "
          f"{len(cache)} results already cached")

    backend = qsvm.get_backend(BACKEND_NAME, allow_emulator=False)        # hardware only: simulators are refused
    binfo = inspect_backend(backend)
    ctxs = {"amplitude": make_context(binfo, AMPLITUDE_N_QUBITS), "angle": make_context(binfo, ANGLE_N_QUBITS)}
    params = {n: rotation_parameters(n, ctxs[ARCHITECTURES[n]["encoding"]]) for n in names}
    print("\ncompiling one example circuit per architecture for the real backend:")
    stats = compile_statistics(backend, names, inputs, ctxs, params)

    jobs = plan_jobs(names, rows, inputs, ctxs, params)
    todo = [j for j in jobs if j["key"] not in cache and stats[j["name"]]["compiled"]]
    skipped = sorted({j["name"] for j in jobs if not stats[j["name"]]["compiled"]})
    if skipped:
        print(f"\narchitectures that did not compile are skipped: {skipped}")
    print(f"\nnew circuits to run: {len(todo)} (limit MAX_CIRCUITS = {MAX_CIRCUITS})")
    config = {k: v for k, v in globals().items() if k.isupper()}
    json.dump(dict(settings=config, architectures={k: dict(v, steps=[list(map(str, s)) for s in v["steps"]]) for k, v in ARCHITECTURES.items()},
                   backend=binfo, compile_statistics=stats, layouts={k: v["layout"] for k, v in ctxs.items()}, rotation_parameters=params,
                   sample_row_ids={k: d.row_id.tolist() for k, d in rows.items()}), open(os.path.join(out_dir, "config.json"), "w"), indent=1, default=str)
    if len(todo) > MAX_CIRCUITS:
        raise SystemExit(f"{len(todo)} new circuits exceed MAX_CIRCUITS = {MAX_CIRCUITS}; lower the sample sizes or raise MAX_CIRCUITS on purpose")

    failed = execute(backend, todo, ctxs, params, cache, cache_path) if todo else []
    if failed:
        print(f"\n{len(failed)} circuits failed (first ones: {failed[:3]}). Run again to retry only those; completed circuits are kept.")
        raise SystemExit(1)

    # ---- features, PCA selection, XGBoost
    table = []
    base = {s: run_xgb(xgb_prep(rows["train"][prep["features"]], rows["val"][prep["features"]], rows["test"][prep["features"]], rows),
                       os.path.join(out_dir, "xgb", f"exp1_original_seed{s}"), s) for s in XGB_SEEDS}
    for name in names:
        enc, ctx = ARCHITECTURES[name]["encoding"], ctxs[ARCHITECTURES[name]["encoding"]]
        F = {sp: quantum_features(name, sp, rows, ctx, cache, params, inputs) for sp in rows}
        pd.concat([F[sp].assign(split=sp, row_id=rows[sp].row_id.values, Class=rows[sp].Class.values) for sp in rows]).to_csv(
            os.path.join(out_dir, f"quantum_features_{name}.csv"), index=False)
        Qtr, Qva, Qte, ev = select_quantum_features(name, F["train"], F["val"], F["test"], N_SELECTED_QUANTUM_FEATURES)
        res = {1: [], 2: [], 3: []}
        for s in XGB_SEEDS:
            d = os.path.join(out_dir, "xgb", f"{name}_exp%d_seed{s}")
            res[1].append(base[s])
            res[2].append(run_xgb(xgb_prep(Qtr, Qva, Qte, rows), d % 2, s))
            aug = lambda A, Q: pd.concat([rows[A][prep["features"]], Q], axis=1)
            res[3].append(run_xgb(xgb_prep(aug("train", Qtr), aug("val", Qva), aug("test", Qte), rows), d % 3, s))
        mean = lambda e: {k: float(np.mean([r[k] for r in res[e]])) for k in res[e][0]}
        m1, m2, m3 = mean(1), mean(2), mean(3)
        dirs1 = os.path.join(out_dir, "xgb", f"exp1_original_seed{XGB_SEEDS[0]}")
        boot = paired_delta_ap(dirs1, os.path.join(out_dir, "xgb", f"{name}_exp3_seed{XGB_SEEDS[0]}"), rows["test"].Class.values, BOOTSTRAPS)
        row = dict(architecture=name, encoding=enc, note=ARCHITECTURES[name]["note"], n_qubits=ctx["n"], depth=stats[name]["depth"],
                   two_qubit_gates=stats[name]["two_qubit_gates"], rows=n_rows, circuits=per_arch, shots_total=per_arch * SHOTS,
                   n_quantum_features_raw=F["train"].shape[1], n_selected=Qtr.shape[1], pca_explained_variance=ev, source="hardware:" + BACKEND_NAME,
                   AP_original=m1["ap"], AP_quantum_only=m2["ap"], AP_augmented=m3["ap"], delta_AP=m3["ap"] - m1["ap"],
                   delta_AP_relative_pct=100 * (m3["ap"] - m1["ap"]) / max(m1["ap"], 1e-9),
                   delta_AP_ci95_low=float(np.percentile(boot, 2.5)), delta_AP_ci95_high=float(np.percentile(boot, 97.5)),
                   delta_AP_ci_bonferroni_low=float(np.percentile(boot, 2.5 / len(names))), delta_AP_ci_bonferroni_high=float(np.percentile(boot, 100 - 2.5 / len(names))))
        for k in ("roc_auc", "precision", "recall", "f1", "mcc", "recall_at_1pct_fpr", "precision_at_recall_0.5", "precision_at_recall_0.8"):
            row[f"{k}_original"], row[f"{k}_augmented"], row[f"delta_{k}"] = m1[k], m3[k], m3[k] - m1[k]
        table.append(row)
        print(f"{name}: AP original {m1['ap']:.3f} | quantum only {m2['ap']:.3f} | augmented {m3['ap']:.3f} | delta AP {row['delta_AP']:+.3f} "
              f"(95% CI {row['delta_AP_ci95_low']:+.3f} to {row['delta_AP_ci95_high']:+.3f})")
    pd.DataFrame(table).to_csv(os.path.join(out_dir, "comparison_table.csv"), index=False)
    print(f"\nresults table saved in {out_dir}/comparison_table.csv")
    print("Reading guide: one sample, a handful of frauds in the test rows; the intervals only reflect test-row sampling. "
          "A positive delta in one of the ten architectures is not evidence of quantum advantage.")


if __name__ == "__main__":
    main()
