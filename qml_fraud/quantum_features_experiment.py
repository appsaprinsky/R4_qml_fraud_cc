"""Quantum feature generation on Quantum Inspire (Tuna-17) to augment XGBoost.  Separate experiment: no other project file is modified.

Pipeline:  original 29 features -> [observation selection: all frauds + 3x as many legitimate rows, per split]
           -> quantum feature generation (10 circuit architectures: A1-A5 amplitude, B1-B5 angle; Z-basis measurements)
           -> quantum feature selection (correlation filter + mRMR, fitted on the training rows only)
           -> original 29 features + selected quantum features -> XGBoost.
Experiments (same selected rows in every one):  A original 29 features | B selected quantum features only | C original + selected quantum features (primary).
No simulator is used anywhere in this file: every quantum feature comes from counts returned by the hardware.
Reuses data_prepare.py (cleaning, duplicate removal, day split, scaling), xgb_baseline.py (XGBoost configuration and metrics), qsvm_quantum_inspire.get_backend.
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
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import data_prepare
import qsvm_quantum_inspire as qsvm
import xgb_baseline

# ------------------------------ settings ------------------------------
# data preparation: the same values as in main.py (the existing pipeline)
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
# the split sizes the existing pipeline must reproduce (rows, frauds); the run stops if it does not
CHECK_EXPECTED_SPLITS = True
EXPECTED_SPLITS = {"train": (112173, 237), "val": (28043, 35), "test": (135447, 201)}

# observation selection (agreed design): per split, ALL frauds + legitimate rows so that total = TARGET_MULTIPLIER x frauds
TARGET_MULTIPLIER = 4
ALLOCATION = {"near": 0.30, "middle": 0.25, "far": 0.25, "diversity": 0.20}   # shares of the legitimate rows selected in each split
K_NEAREST_FRAUDS = 5              # d(x) = mean distance to the k nearest TRAIN frauds in the standardized 29-feature space (configurable)
NEAR_PERCENTILE = 10              # near pool:   d(x) <= this percentile of the TRAIN legitimate distances
MIDDLE_PERCENTILES = (45, 55)     # middle pool: d(x) between these percentiles of the TRAIN legitimate distances
FAR_PERCENTILE = 90               # far pool:    d(x) >= this percentile of the TRAIN legitimate distances
N_CLUSTERS = 50                   # MiniBatch K-Means clusters fitted on the TRAIN legitimate rows (diversity selection)
SELECTION_SEED = 42

# quantum feature generation
AMPLITUDE_N_QUBITS = 5            # 29 features fit into 2**5 = 32 amplitudes
ANGLE_N_QUBITS = 17               # angle encoding: PCA (fitted on the train fitting part) to this many components, one qubit each
CIRCUIT_SEED = 7                  # seeds the fixed rotation angles of every architecture (saved in config.json)
ARCHITECTURES_TO_RUN = None       # None = all ten, or e.g. ["A1", "B1"]
SHOTS = 1024
MEASUREMENT_SETTINGS = 1          # Z basis only (initial implementation)

# quantum feature selection: correlation filter + mRMR on the TRAIN rows (original 29 features are never removed)
N_SELECTED_QUANTUM_FEATURES = 4   # configurable number of quantum features appended to the original 29
CORRELATION_THRESHOLD = 0.95      # of two quantum features with |Pearson r| above this, only the more informative one is kept
MI_NEIGHBOURS = 3                 # k of the k-nearest-neighbour mutual-information estimator

# XGBoost: reuses xgb_baseline.py
XGB_SEEDS = [42]
TUNE_TRIALS = 0
IMBALANCE = "none"
BOOTSTRAPS = 1000                 # paired bootstrap of delta-AP over the selected test rows

# hardware
BACKEND_NAME = "Tuna-17"
MAX_CIRCUITS = 18920              # stop before submitting if more NEW circuits than this are needed
RETRIES = 2                       # extra attempts for a failed circuit
MAX_CONSECUTIVE_FAILURES = 3      # stop the run (keeping all finished circuits) after this many failed circuits in a row
JOBS_IN_FLIGHT = 1                # circuits submitted before waiting for their results (platform limit: 5 jobs per batch, 5 batches)
JOBS_PER_BATCH, BATCHES_PER_CYCLE = 5, 5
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


class Tee:
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
    def flush(self):
        for f in self.files:
            f.flush()


# ------------------------------ 1. existing data pipeline ------------------------------
def prepare_data():
    """Existing pipeline (data_prepare.prepare) with the same cleaning, duplicate removal, day split and scaling as main.py."""
    prep = data_prepare.prepare(DATA_PATH, SPLIT_SECONDS, DEDUPE_EXACT, DEDUPE_WITHIN_DAY_IGNORING_TIME, DROP_TEST_ROWS_SEEN_IN_TRAIN,
                                DROP_TIME, ADD_HOUR, LOG_AMOUNT, SCALE_AMOUNT, VAL_FRACTION)
    splits = dict(train=prep["fit"], val=prep["val"], test=prep["test"])
    found = {k: (len(d), int(d.Class.sum())) for k, d in splits.items()}
    print("\nsplit sizes (rows, frauds):", found)
    if CHECK_EXPECTED_SPLITS and found != EXPECTED_SPLITS:
        raise SystemExit(f"the existing pipeline gives {found} but the agreed splits are {EXPECTED_SPLITS}; check the data and the settings copied from main.py")
    return prep, splits


def model_columns(prep):
    return [c for c in prep["features"] if c != "Time"]


# ------------------------------ 2. observation selection ------------------------------
def largest_remainder(total, shares):
    """Integer counts that follow the shares and sum exactly to total (ties broken in the order of the keys)."""
    raw = {k: total * v for k, v in shares.items()}
    out = {k: int(np.floor(x)) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: -(raw[k] - out[k]))[: total - sum(out.values())]:
        out[k] += 1
    return out


def fraud_neighbourhood_distance(X, fraud_ref, k):
    """d(x) = mean Euclidean distance from x to its k nearest fraud reference rows (standardized feature space)."""
    nn = NearestNeighbors(n_neighbors=min(k, len(fraud_ref)), algorithm="brute", metric="euclidean").fit(fraud_ref)
    out = np.empty(len(X))
    for s in range(0, len(X), 20000):
        out[s:s + 20000] = nn.kneighbors(X[s:s + 20000])[0].mean(axis=1)
    return out


def pick_diverse(cand, labels, Z, centroids, n, rng):
    """n rows spread evenly over the clusters present among the candidates: per cluster first its representative
    (closest to the centroid), then random members. Quotas that a cluster cannot fill are given to the others."""
    if n <= 0:
        return []
    groups = {c: cand[labels == c] for c in np.unique(labels)}
    order = sorted(groups, key=lambda c: (-len(groups[c]), c))
    quota = {c: 0 for c in order}
    left = n
    while left > 0:
        open_ = [c for c in order if quota[c] < len(groups[c])]
        if not open_:
            break
        share, extra = divmod(left, len(open_))
        for i, c in enumerate(open_):
            add = min(share + (1 if i < extra else 0), len(groups[c]) - quota[c])
            quota[c] += add; left -= add
    chosen = []
    for c in order:
        g = groups[c]
        if quota[c] == 0:
            continue
        pos = np.where(np.isin(cand, g))[0]
        rep = g[np.argmin(np.linalg.norm(Z[pos] - centroids[c], axis=1))]
        rest = g[g != rep]
        chosen.append(rep)
        chosen.extend(rng.choice(rest, quota[c] - 1, replace=False).tolist() if quota[c] > 1 else [])
    return chosen


def select_observations(prep, splits):
    """All frauds + legitimate rows (near / middle / far / diversity) in every split, 4x the number of frauds in total.
    Fitted on TRAIN only: the scaler, the fraud reference (train frauds), the distance percentile thresholds and the clusters.
    Val and test legitimate rows are only scored/assigned with those train-fitted objects."""
    cols, rng = model_columns(prep), np.random.default_rng(SELECTION_SEED)
    train = splits["train"]
    scaler = StandardScaler().fit(train[cols])
    fraud_ref = scaler.transform(train[train.Class == 1][cols])
    train_legit = train[train.Class == 0]
    d_train = fraud_neighbourhood_distance(scaler.transform(train_legit[cols]), fraud_ref, K_NEAREST_FRAUDS)
    thr = dict(near=float(np.percentile(d_train, NEAR_PERCENTILE)), middle_low=float(np.percentile(d_train, MIDDLE_PERCENTILES[0])),
               middle_high=float(np.percentile(d_train, MIDDLE_PERCENTILES[1])), far=float(np.percentile(d_train, FAR_PERCENTILE)),
               median=float(np.median(d_train)))
    km = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=SELECTION_SEED, batch_size=4096, n_init=3).fit(scaler.transform(train_legit[cols]))
    print(f"selection reference: {len(fraud_ref)} train frauds, k = {K_NEAREST_FRAUDS}; train legitimate d(x) percentiles -> thresholds {thr}")

    rows, meta = {}, dict(thresholds=thr, k=K_NEAREST_FRAUDS, clusters=N_CLUSTERS, seed=SELECTION_SEED, allocation=ALLOCATION, splits={})
    for name, part in splits.items():
        frauds, legit = part[part.Class == 1], part[part.Class == 0]
        n_target = TARGET_MULTIPLIER * len(frauds) - len(frauds)
        want = largest_remainder(n_target, ALLOCATION)
        Z = scaler.transform(legit[cols])
        d = d_train if name == "train" else fraud_neighbourhood_distance(Z, fraud_ref, K_NEAREST_FRAUDS)
        cl = km.predict(Z)
        idx, cat, taken = np.arange(len(legit)), {}, np.zeros(len(legit), bool)

        def take(candidates, n, label):
            chosen = rng.choice(candidates, min(n, len(candidates)), replace=False)
            for i in chosen:
                cat[int(i)] = label; taken[i] = True
            return len(chosen)

        pools = dict(near=idx[d <= thr["near"]], middle=idx[(d >= thr["middle_low"]) & (d <= thr["middle_high"])], far=idx[d >= thr["far"]])
        short = {}
        for label in ("near", "middle", "far"):
            got = take(pools[label], want[label], label)
            short[label] = want[label] - got
        # refill: a pool that is too small is topped up by rank with the same principle (nearest / closest to the median / farthest first)
        for label, key in (("near", d), ("middle", np.abs(d - thr["median"])), ("far", -d)):
            if short[label] > 0:
                rest = idx[~taken]
                best = rest[np.argsort(key[rest], kind="stable")[: short[label]]]
                for i in best:
                    cat[int(i)] = label + "_refill"; taken[i] = True
        # diversity: cluster-based selection among rows not yet taken
        cand = idx[~taken]
        for i in pick_diverse(cand, cl[cand], Z[cand], km.cluster_centers_, want["diversity"], rng):
            cat[int(i)] = "diversity"; taken[i] = True
        # deduplicate / refill to the exact target with the diversity principle
        while taken.sum() < n_target:
            cand = idx[~taken]
            for i in pick_diverse(cand, cl[cand], Z[cand], km.cluster_centers_, n_target - int(taken.sum()), rng):
                cat[int(i)] = "diversity_refill"; taken[i] = True
        assert int(taken.sum()) == n_target and len(cat) == n_target
        sel = legit.iloc[sorted(cat)]
        out = pd.concat([frauds, sel]).sort_index()
        info = pd.DataFrame({"row_id": legit.row_id.values, "distance": d, "cluster": cl, "category": [cat.get(i, "") for i in range(len(legit))]})
        info = pd.concat([info[info.category != ""], pd.DataFrame({"row_id": frauds.row_id.values, "distance": np.nan, "cluster": -1, "category": "fraud"})])
        info.to_csv(os.path.join(OUT_DIR, f"selection_{name}.csv"), index=False)
        rows[name] = out
        meta["splits"][name] = dict(rows_before=len(part), frauds=len(frauds), legit_before=len(legit), target_total=TARGET_MULTIPLIER * len(frauds),
                                    legit_selected=n_target, requested=want, achieved=info.category.value_counts().to_dict(),
                                    pool_sizes={k: int(len(v)) for k, v in pools.items()}, selected_total=len(out),
                                    selected_fraud_prevalence=float(out.Class.mean()), original_fraud_prevalence=float(part.Class.mean()))
        print(f"  {name}: {len(frauds)} frauds + {n_target} legitimate = {len(out)} rows (prevalence {100 * out.Class.mean():.1f}% vs {100 * part.Class.mean():.3f}% originally); "
              f"requested {want}; pools {meta['splits'][name]['pool_sizes']}; categories {info.category.value_counts().to_dict()}")
    meta["scaler_mean_md5"] = hashlib.md5(scaler.mean_.tobytes()).hexdigest()
    json.dump(meta, open(os.path.join(OUT_DIR, "selection_summary.json"), "w"), indent=1)
    return rows


# ------------------------------ 3. quantum inputs (fitted on the train split only) ------------------------------
def amplitude_inputs(prep, rows, n_qubits):
    """Standardize (train fitting part) -> zero-pad to 2**n -> unit length."""
    cols, fit = model_columns(prep), prep["fit"]
    sc, size = StandardScaler().fit(fit[cols]), 2 ** n_qubits
    if len(cols) > size:
        raise SystemExit(f"{len(cols)} features do not fit into {size} amplitudes")

    def vec(d):
        x = sc.transform(d[cols])
        x = np.hstack([x, np.zeros((len(x), size - x.shape[1]))])
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    return {k: vec(d) for k, d in rows.items()}


def angle_inputs(prep, rows, n_qubits):
    """Reuses data_prepare.encode_rotation_pca: standardize, PCA to n_qubits components, scale to angles in [0, pi] (all fitted on the train fitting part)."""
    both = dict(train=pd.concat([rows["train"], rows["val"]]), test=rows["test"])
    enc = data_prepare.encode_rotation_pca(prep, both, n_qubits, True, verbose=True)
    n_tr = len(rows["train"])
    return dict(train=enc["X_train"][:n_tr], val=enc["X_train"][n_tr:], test=enc["X_test"])


# ------------------------------ 4. hardware connectivity ------------------------------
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
    layout = (path + [q for q in range(n_phys) if q not in path][: max(0, n_qubits - len(path))])[:n_qubits]
    pos = {p: i for i, p in enumerate(layout)}
    chosen_edges = [(pos[a], pos[b]) for a, b in edges if a in pos and b in pos]
    chain = [(i, i + 1) for i in range(len(path) - 1)]
    ctx = dict(n=n_qubits, layout=layout, path_length=len(path), chain=chain, chain_even=chain[0::2], chain_odd=chain[1::2],
               edge_layers=matching_layers(sorted(chosen_edges)), n_chosen_couplers=len(chosen_edges))
    if len(path) < n_qubits:
        print(f"  note: no coupled path of {n_qubits} qubits found; longest is {len(path)}, so 'linear' entanglement covers only those")
    return ctx


# ------------------------------ 5. circuit architectures ------------------------------
def ent_pairs(pattern, ctx):
    if pattern == "linear":
        return [ctx["chain"]]
    if pattern == "linear_brick":
        return [ctx["chain_even"], ctx["chain_odd"]]
    if pattern == "all_edges":
        return ctx["edge_layers"]
    if pattern.startswith("edges_"):
        return [ctx["edge_layers"][int(pattern.split("_")[1]) % len(ctx["edge_layers"])]]
    raise ValueError(pattern)


def rotation_parameters(name, ctx):
    """Fixed, reproducible rotation angles and re-upload scales for one architecture (seeded by CIRCUIT_SEED and the name)."""
    rng = np.random.default_rng([CIRCUIT_SEED, int(hashlib.md5(name.encode()).hexdigest()[:8], 16)])
    n_steps = len(ARCHITECTURES[name]["steps"])
    return dict(angles=rng.uniform(0, 2 * np.pi, size=(n_steps, ctx["n"], 3)).round(6).tolist(),
                scales=rng.uniform(0.5, 1.5, size=(n_steps, ctx["n"])).round(6).tolist())


def build_circuit(name, x, ctx, params):
    """One circuit for one data row x, measured in the Z basis. Logical qubit i is placed on physical qubit ctx['layout'][i] when compiling."""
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
    qc.measure_all()
    return qc


def compile_statistics(backend, names, inputs, ctxs, params):
    """Compiles one example circuit per architecture for the real backend; documents depth and gate counts."""
    stats = {}
    for name in names:
        enc = ARCHITECTURES[name]["encoding"]
        qc = build_circuit(name, inputs[enc]["train"][0], ctxs[enc], params[name])
        try:
            t = transpile(qc, backend, initial_layout=ctxs[enc]["layout"], optimization_level=1)
            stats[name] = dict(encoding=enc, n_qubits=ctxs[enc]["n"], depth=t.depth(), two_qubit_gates=qsvm.two_qubit_gates(t),
                               ops=dict(t.count_ops()), compiled=True, note=ARCHITECTURES[name]["note"])
        except Exception as e:
            stats[name] = dict(encoding=enc, n_qubits=ctxs[enc]["n"], compiled=False, error=str(e)[:300], note=ARCHITECTURES[name]["note"])
        s = stats[name]
        print(f"  {name} ({enc}, {s['n_qubits']} qubits): " + (f"depth {s['depth']}, two-qubit gates {s['two_qubit_gates']}" if s["compiled"] else f"DID NOT COMPILE: {s['error']}"))
    return stats


# ------------------------------ 6. execution budget, execution, checkpointing ------------------------------
def execution_budget(rows, names):
    n = {k: len(d) for k, d in rows.items()}
    per_arch = sum(n.values()) * MEASUREMENT_SETTINGS
    total = per_arch * len(names)
    enc = {e: sum(ARCHITECTURES[a]["encoding"] == e for a in names) * per_arch for e in ("amplitude", "angle")}
    batches = -(-total // JOBS_PER_BATCH)
    b = dict(rows_per_split=n, circuits_per_architecture=per_arch, circuits_per_split_per_architecture={k: v * MEASUREMENT_SETTINGS for k, v in n.items()},
             circuits_per_split_all_architectures={k: v * MEASUREMENT_SETTINGS * len(names) for k, v in n.items()}, circuits_per_encoding=enc,
             total_circuits=total, shots_per_circuit=SHOTS, total_shots=total * SHOTS, batches_of_5_jobs=batches, cycles_of_25_circuits=-(-batches // BATCHES_PER_CYCLE))
    print("\nEXECUTION BUDGET (circuits are jobs; shots are repeats of one circuit)")
    print(f"  rows per split: {n}  x  {len(names)} architectures x {MEASUREMENT_SETTINGS} measurement setting(s)")
    print(f"  circuits per architecture: {per_arch} | per split (all architectures): {b['circuits_per_split_all_architectures']} | per encoding: {enc}")
    print(f"  TOTAL circuits: {total} | shots per circuit: {SHOTS} | total shots: {b['total_shots']:,}")
    print(f"  batches of {JOBS_PER_BATCH} jobs: {batches} | cycles of {JOBS_PER_BATCH * BATCHES_PER_CYCLE} circuits ({BATCHES_PER_CYCLE} batches queued): {b['cycles_of_25_circuits']}")
    print("  execution time: unknown until measured on the hardware (reported during the run)")
    return b


def circuit_key(name, split, row_id, x, params):
    return hashlib.sha256(f"{name}|{split}|{row_id}|Z|{SHOTS}|{BACKEND_NAME}|{CIRCUIT_SEED}".encode() + np.asarray(x, float).tobytes()
                          + json.dumps(params).encode()).hexdigest()


def plan_jobs(names, rows, inputs, params):
    jobs = []
    for name in names:
        enc = ARCHITECTURES[name]["encoding"]
        for split, d in rows.items():
            for i, rid in enumerate(d.row_id.tolist()):
                x = inputs[enc][split][i]
                jobs.append(dict(id=f"{name}|{split}|{rid}|Z", name=name, split=split, row_id=rid, x=x, key=circuit_key(name, split, rid, x, params[name])))
    return jobs


def load_cache(path):
    cache = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line); cache[r["key"]] = r
    return cache


def execute(backend, todo, ctxs, params, cache, cache_path):
    """Runs missing circuits, saving every result immediately (resume-safe). Stops after MAX_CONSECUTIVE_FAILURES failed circuits in a row."""
    failed, t0, consecutive, ok_times = [], time.time(), 0, []
    for c0 in range(0, len(todo), JOBS_IN_FLIGHT):
        batch, submitted = todo[c0:c0 + JOBS_IN_FLIGHT], []
        for j in batch:
            enc = ARCHITECTURES[j["name"]]["encoding"]
            tqc = transpile(build_circuit(j["name"], j["x"], ctxs[enc], params[j["name"]]), backend, initial_layout=ctxs[enc]["layout"], optimization_level=1)
            t1 = time.time()
            try:
                submitted.append((j, tqc, backend.run(tqc, shots=SHOTS), t1))
            except Exception as e:
                submitted.append((j, tqc, e, t1))
        for j, tqc, job, t1 in submitted:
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
                    err, consecutive = None, 0
                    ok_times.append(time.time() - t1)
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
                failed.append((j["id"], str(err)[:300])); consecutive += 1
        done = min(c0 + JOBS_IN_FLIGHT, len(todo))
        if done % 25 == 0 or done == len(todo):
            msg = f"  {done}/{len(todo)} circuits, {time.time() - t0:.0f}s, failed so far {len(failed)}"
            if ok_times:
                avg = float(np.mean(ok_times))
                msg += f" | MEASURED {avg:.1f}s per successful circuit -> about {avg * (len(todo) - done) / 3600:.1f} h left at this rate"
            print(msg, flush=True)
        if consecutive >= MAX_CONSECUTIVE_FAILURES:
            print(f"\nSTOPPED: {consecutive} circuits failed in a row. Last error: {failed[-1][1]}\nFinished circuits are saved; run again to continue when the backend is available.")
            break
    return failed


# ------------------------------ 7. quantum features and their selection ------------------------------
def z_expectations(counts, n):
    """<Z_i> = (shots reading 0 on qubit i - shots reading 1) / shots  (qiskit order: rightmost bit = qubit 0)."""
    total, e = sum(counts.values()), np.zeros(n)
    for bits, v in counts.items():
        b = bits[::-1]
        for q in range(n):
            e[q] += v * (1 if b[q] == "0" else -1)
    return e / total


def quantum_features(name, split, rows, ctx, cache, params, inputs):
    enc, n = ARCHITECTURES[name]["encoding"], ctx["n"]
    F = [z_expectations(cache[circuit_key(name, split, rid, inputs[enc][split][i], params[name])]["counts"], n)
         for i, rid in enumerate(rows[split].row_id.tolist())]
    return pd.DataFrame(F, columns=[f"{name}_Z{q}" for q in range(n)], index=rows[split].index)


def select_quantum_features(name, Ftr, ytr, k):
    """Correlation filter + mRMR, fitted on the TRAIN rows only.
    1) relevance: mutual information I(feature; fraud label) (k-nearest-neighbour estimator);
    2) redundancy filter: going down the relevance ranking, drop a feature whose |Pearson r| with an already kept one exceeds CORRELATION_THRESHOLD;
    3) mRMR: start with the most relevant kept feature, then repeatedly add the feature with the largest  relevance - mean |r| with the selected ones."""
    X = Ftr.values
    ok = X.std(axis=0) > 1e-12
    mi = np.where(ok, mutual_info_classif(X, ytr, n_neighbors=MI_NEIGHBOURS, random_state=SELECTION_SEED), 0.0)
    corr = np.nan_to_num(np.abs(np.corrcoef(X.T)))
    kept = []
    for j in np.argsort(-mi, kind="stable"):
        if ok[j] and all(corr[j, i] <= CORRELATION_THRESHOLD for i in kept):
            kept.append(int(j))
    selected = [kept[0]]
    while len(selected) < min(k, len(kept)):
        rest = [j for j in kept if j not in selected]
        selected.append(max(rest, key=lambda j: mi[j] - corr[j, selected].mean()))
    table = pd.DataFrame({"feature": Ftr.columns, "mutual_information": mi, "passed_correlation_filter": [j in kept for j in range(X.shape[1])],
                          "selected_rank": [selected.index(j) + 1 if j in selected else 0 for j in range(X.shape[1])]})
    return [Ftr.columns[j] for j in selected], table


# ------------------------------ 8. XGBoost experiments (reuses xgb_baseline.run) ------------------------------
def xgb_prep(Xf, Xv, Xt, rows):
    return dict(X_fit=Xf, y_fit=rows["train"].Class.values, X_val=Xv, y_val=rows["val"].Class.values, X_test=Xt,
                y_test=rows["test"].Class.values, test=rows["test"])


def run_xgb(prep_x, out_dir, seed):
    s = xgb_baseline.run(prep_x, out_dir, tune_trials=TUNE_TRIALS, imbalance=IMBALANCE, shuffle_check=True, seed=seed, verbose=False)
    m = pd.read_csv(os.path.join(out_dir, "metrics.csv")).iloc[0]
    pr = pd.read_csv(os.path.join(out_dir, "pr_curve.csv"))
    out = dict(ap=s["test_pr_auc"], roc_auc=s["test_roc_auc"], precision=m["precision"], recall=m["recall"], f1=m["f1"], mcc=m["mcc"],
               recall_at_1pct_fpr=s["test_recall_at_1pct_fpr"], shuffled_label_ap=s.get("shuffled_label_pr_auc", np.nan))
    for lvl in (0.5, 0.8):
        ok = pr[pr.recall >= lvl]
        out[f"precision_at_recall_{lvl}"] = float(ok.precision.max()) if len(ok) else 0.0
    return out


def paired_delta_ap(dir1, dir3, y, n_boot, seed=0):
    """Bootstrap of AP(original + quantum) - AP(original) over the selected test rows (same rows, same resamples for both models)."""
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
    global OUT_DIR
    OUT_DIR = os.path.join(RESULTS_DIR, RUN_NAME)
    os.makedirs(OUT_DIR, exist_ok=True)
    log = open(os.path.join(OUT_DIR, "log.txt"), "a")
    sys.stdout = Tee(sys.__stdout__, log)
    print(f"\n===== run {RUN_NAME}, {time.strftime('%Y-%m-%d %H:%M:%S')} =====")
    names = ARCHITECTURES_TO_RUN or list(ARCHITECTURES)

    prep, splits = prepare_data()
    print("\nobservation selection (per split, all frauds retained):")
    rows = select_observations(prep, splits)
    inputs = dict(amplitude=amplitude_inputs(prep, rows, AMPLITUDE_N_QUBITS), angle=angle_inputs(prep, rows, ANGLE_N_QUBITS))
    budget = execution_budget(rows, names)
    cache_path = os.path.join(OUT_DIR, "qpu_counts.jsonl")
    cache = load_cache(cache_path)

    backend = qsvm.get_backend(BACKEND_NAME, allow_emulator=False)        # hardware only: simulators are refused
    binfo = inspect_backend(backend)
    ctxs = {"amplitude": make_context(binfo, AMPLITUDE_N_QUBITS), "angle": make_context(binfo, ANGLE_N_QUBITS)}
    params = {n: rotation_parameters(n, ctxs[ARCHITECTURES[n]["encoding"]]) for n in names}
    print("\ncompiling one example circuit per architecture for the real backend:")
    stats = compile_statistics(backend, names, inputs, ctxs, params)

    jobs = plan_jobs(names, rows, inputs, params)
    todo = [j for j in jobs if j["key"] not in cache and stats[j["name"]]["compiled"]]
    skipped = sorted({j["name"] for j in jobs if not stats[j["name"]]["compiled"]})
    if skipped:
        print(f"\narchitectures that did not compile are skipped: {skipped}")
    print(f"\nnew circuits to run: {len(todo)} of {len(jobs)} ({len(jobs) - len(todo)} already cached; limit MAX_CIRCUITS = {MAX_CIRCUITS})")
    config = {k: v for k, v in globals().items() if k.isupper()}
    json.dump(dict(settings=config, architectures={k: dict(v, steps=[list(map(str, s)) for s in v["steps"]]) for k, v in ARCHITECTURES.items()},
                   backend=binfo, compile_statistics=stats, layouts={k: v["layout"] for k, v in ctxs.items()}, rotation_parameters=params,
                   execution_budget=budget, selected_row_ids={k: d.row_id.tolist() for k, d in rows.items()}), open(os.path.join(OUT_DIR, "config.json"), "w"), indent=1, default=str)
    if len(todo) > MAX_CIRCUITS:
        raise SystemExit(f"{len(todo)} new circuits exceed MAX_CIRCUITS = {MAX_CIRCUITS}; raise it on purpose")

    failed = execute(backend, todo, ctxs, params, cache, cache_path) if todo else []
    if failed:
        print(f"\n{len(failed)} circuits failed (first ones: {failed[:3]}). Run again to retry only those; completed circuits are kept.")
        raise SystemExit(1)

    # ---- quantum features, selection, XGBoost experiments A / B / C
    orig = {sp: rows[sp][prep["features"]] for sp in rows}
    y_test = rows["test"].Class.values
    print(f"\nselected test cohort: {len(y_test)} rows, fraud prevalence {100 * y_test.mean():.2f}% (original test split: {100 * splits['test'].Class.mean():.3f}%). "
          "Cohort metrics are NOT population metrics.")
    base = {s: run_xgb(xgb_prep(orig["train"], orig["val"], orig["test"], rows), os.path.join(OUT_DIR, "xgb", f"A_original_seed{s}"), s) for s in XGB_SEEDS}
    table = []
    for name in names:
        enc, ctx = ARCHITECTURES[name]["encoding"], ctxs[ARCHITECTURES[name]["encoding"]]
        F = {sp: quantum_features(name, sp, rows, ctx, cache, params, inputs) for sp in rows}
        pd.concat([F[sp].assign(split=sp, row_id=rows[sp].row_id.values, Class=rows[sp].Class.values) for sp in rows]).to_csv(
            os.path.join(OUT_DIR, f"quantum_features_{name}.csv"), index=False)
        chosen, sel_table = select_quantum_features(name, F["train"], rows["train"].Class.values, N_SELECTED_QUANTUM_FEATURES)
        sel_table.to_csv(os.path.join(OUT_DIR, f"quantum_feature_selection_{name}.csv"), index=False)
        res = {"A": [], "B": [], "C": []}
        for s in XGB_SEEDS:
            d = os.path.join(OUT_DIR, "xgb", f"{name}_%s_seed{s}")
            res["A"].append(base[s])
            res["B"].append(run_xgb(xgb_prep(F["train"][chosen], F["val"][chosen], F["test"][chosen], rows), d % "B_quantum_only", s))
            res["C"].append(run_xgb(xgb_prep(pd.concat([orig["train"], F["train"][chosen]], axis=1), pd.concat([orig["val"], F["val"][chosen]], axis=1),
                                             pd.concat([orig["test"], F["test"][chosen]], axis=1), rows), d % "C_augmented", s))
        mean = lambda e: {k: float(np.mean([r[k] for r in res[e]])) for k in res[e][0]}
        mA, mB, mC = mean("A"), mean("B"), mean("C")
        boot = paired_delta_ap(os.path.join(OUT_DIR, "xgb", f"A_original_seed{XGB_SEEDS[0]}"), os.path.join(OUT_DIR, "xgb", f"{name}_C_augmented_seed{XGB_SEEDS[0]}"), y_test, BOOTSTRAPS)
        row = dict(architecture=name, encoding=enc, note=ARCHITECTURES[name]["note"], n_qubits=ctx["n"], depth=stats[name]["depth"],
                   two_qubit_gates=stats[name]["two_qubit_gates"], rows_train=len(rows["train"]), rows_val=len(rows["val"]), rows_test=len(rows["test"]),
                   test_cohort_prevalence=float(y_test.mean()), circuits=budget["circuits_per_architecture"], shots_total=budget["circuits_per_architecture"] * SHOTS,
                   n_quantum_features_raw=F["train"].shape[1], selected_features=";".join(chosen), source="hardware:" + BACKEND_NAME,
                   AP_original=mA["ap"], AP_quantum_only=mB["ap"], AP_augmented=mC["ap"], delta_AP=mC["ap"] - mA["ap"],
                   delta_AP_relative_pct=100 * (mC["ap"] - mA["ap"]) / max(mA["ap"], 1e-9),
                   delta_AP_ci95_low=float(np.percentile(boot, 2.5)), delta_AP_ci95_high=float(np.percentile(boot, 97.5)),
                   delta_AP_ci_bonferroni_low=float(np.percentile(boot, 2.5 / len(names))), delta_AP_ci_bonferroni_high=float(np.percentile(boot, 100 - 2.5 / len(names))))
        for k in ("roc_auc", "precision", "recall", "f1", "mcc", "recall_at_1pct_fpr", "precision_at_recall_0.5", "precision_at_recall_0.8"):
            row[f"{k}_original"], row[f"{k}_quantum_only"], row[f"{k}_augmented"], row[f"delta_{k}"] = mA[k], mB[k], mC[k], mC[k] - mA[k]
        table.append(row)
        print(f"{name}: selected {chosen} | AP original {mA['ap']:.3f} | quantum only {mB['ap']:.3f} | augmented {mC['ap']:.3f} | delta AP {row['delta_AP']:+.3f} "
              f"(95% CI {row['delta_AP_ci95_low']:+.3f} to {row['delta_AP_ci95_high']:+.3f})")
    pd.DataFrame(table).to_csv(os.path.join(OUT_DIR, "comparison_table.csv"), index=False)
    print(f"\nresults table saved in {OUT_DIR}/comparison_table.csv")
    print("Reading guide: cohort prevalence is about 25%, not the original 0.148%; AP and precision here are not population values. The intervals only reflect "
          "test-row sampling, and one positive architecture out of ten is not evidence of quantum advantage.")


if __name__ == "__main__":
    main()
