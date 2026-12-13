"""Quantum feature generation on Quantum Inspire (Tuna-17) to augment XGBoost.  Separate experiment: no other project file is modified.

Pipeline:  original 29 features -> [observation selection: all frauds + 3x as many legitimate rows, per split]
           -> 17 PCA components -> angle encoding on 17 qubits -> one of THREE circuits that differ only in their entanglement
              (ARCH1 none, ARCH2 sparse = one layer of CZ on disjoint real couplers, ARCH3 maximum = CZ on every real coupler)
           -> Z-basis measurement: 17 expectation values <Z_i> per row
           -> quantum feature selection (correlation filter + mRMR, fitted on the training rows only)
           -> original 29 features + selected quantum features -> XGBoost.
Experiments (same selected rows in every one):  A original 29 features | B selected quantum features only | C original + selected quantum features (primary).
The architecture is chosen from TRAIN/VALIDATION results, the choice is frozen in a file, and only then is the test cohort evaluated.
No simulator is used anywhere in this file: every quantum feature comes from counts returned by the hardware.

Execution is checkpointed in an SQLite database: stop it at any time (Ctrl+C, closed terminal, reboot, backend failure) and simply run
    python quantum_features_experiment.py
again. Finished circuits are never repeated; jobs that were already submitted are re-attached, not resubmitted.
Reuses data_prepare.py (cleaning, duplicate removal, day split, scaling, PCA angles) and xgb_baseline.py (XGBoost configuration and metrics)."""
import hashlib
import json
import os
import random
import sqlite3
import sys
import time

import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import data_prepare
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
# the split sizes the existing pipeline must reproduce (rows, frauds), and the circuit budget they imply; the run stops if they differ
CHECK_EXPECTED_SPLITS = True
EXPECTED_SPLITS = {"train": (112173, 237), "val": (28043, 35), "test": (135447, 201)}
EXPECTED_TOTAL_CIRCUITS = 5676

# observation selection (agreed design): per split, ALL frauds + legitimate rows so that total = TARGET_MULTIPLIER x frauds
TARGET_MULTIPLIER = 4
ALLOCATION = {"near": 0.30, "middle": 0.25, "far": 0.25, "diversity": 0.20}   # shares of the legitimate rows selected in each split
K_NEAREST_FRAUDS = 5              # d(x) = mean distance to the k nearest TRAIN frauds in the standardized 29-feature space (configurable)
NEAR_PERCENTILE = 10              # near pool:   d(x) <= this percentile of the TRAIN legitimate distances
MIDDLE_PERCENTILES = (45, 55)     # middle pool: d(x) between these percentiles of the TRAIN legitimate distances
FAR_PERCENTILE = 90               # far pool:    d(x) >= this percentile of the TRAIN legitimate distances
N_CLUSTERS = 50                   # MiniBatch K-Means clusters fitted on the TRAIN legitimate rows (diversity selection)
SELECTION_SEED = 42

# quantum circuits: angle encoding of 17 PCA components on 17 qubits, Z-basis measurement, three entanglement structures
ANGLE_N_QUBITS = 17
READOUT_LAYER = "H"               # fixed layer applied before measurement in ALL architectures. CZ gates are diagonal in the Z basis, so WITHOUT this
                                  # layer entanglement could not change any Z measurement (all three architectures would give identical features).
                                  # None = no layer (literal reading of the brief)
SHOTS = 1024
MEASUREMENT_SETTING = "Z"

# quantum feature selection: correlation filter + mRMR on the TRAIN rows (original 29 features are never removed)
N_SELECTED_QUANTUM_FEATURES = 4   # configurable number of quantum features appended to the original 29
CORRELATION_THRESHOLD = 0.95
MI_NEIGHBOURS = 3

# XGBoost: reuses xgb_baseline.py
XGB_SEEDS = [42]
TUNE_TRIALS = 0
IMBALANCE = "none"
BOOTSTRAPS = 1000                 # paired bootstrap of delta-AP over the evaluated cohort rows

# hardware and execution (all values are initial settings; see the printout of every run)
BACKEND_NAME = "Tuna-17"
BATCH_SIZE = 5                    # circuits per Quantum Inspire batch job (platform limit: 5 jobs per batch job)
MAX_BATCHES_IN_FLIGHT = 1         # batch jobs queued at the same time (platform limit: 5)
SUBMISSION_INTERVAL_S = 10.0      # minimum seconds between two batch submissions
MIN_API_INTERVAL_S = 2.0          # minimum seconds between any two requests this script sends to the platform
POLL_INTERVAL_S = 20.0            # seconds between status checks of a running batch
BATCH_MAX_WAIT_S = 3 * 3600       # stop WAITING for one batch after this long; the job is kept and re-attached next run, never resubmitted
API_MAX_RETRIES = 8               # retries of one failing request (HTTP 429 and transient network/server errors)
BACKOFF_BASE_S = 15.0             # delay before retry n is BACKOFF_BASE_S * 2**n ...
BACKOFF_MAX_S = 900.0             # ... but never more than this
BACKOFF_JITTER = 0.25             # +-25% random spread so retries do not synchronize
MAX_ATTEMPTS_PER_CIRCUIT = 5      # times a circuit may run and fail within ONE run of the script; the next run gives it a fresh set of attempts
RETRY_DELAY_S = 120.0             # a failed circuit is retried after RETRY_DELAY_S * 2**(failures in this run - 1) seconds ...
RETRY_DELAY_MAX_S = 3600.0        # ... but never later than this (so a short outage cannot use up all attempts of a circuit)
PAUSE_AFTER_FAILED_BATCHES = 3    # consecutive failed batches before the run pauses (it does NOT stop)
PAUSE_S, PAUSE_MAX_S = 300.0, 3600.0
GIVE_UP_AFTER_HOURS = 24.0        # stop (state is saved) only if no batch succeeded for this long
RUN_NAME = "qfeat_3arch_run1"     # fixed name so an interrupted run resumes; change it to start from scratch
RESULTS_DIR = "results"
# -----------------------------------------------------------------------

# ------------------------------ the three architectures ------------------------------
# identical encoding, rotation conventions, readout and input data; the ONLY difference is the set of CZ gates between the encoding and the readout
ARCHITECTURES = {
    "ARCH1": dict(pattern="none", note="no entanglement: independent qubits, no two-qubit gates"),
    "ARCH2": dict(pattern="sparse", note="sparse: one layer of CZ on a maximal set of disjoint real couplers (each qubit in at most one gate)"),
    "ARCH3": dict(pattern="maximum", note="maximum feasible: CZ on every real coupler of the Tuna-17 topology"),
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


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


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


# ------------------------------ 2. observation selection (unchanged) ------------------------------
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
        for label, key in (("near", d), ("middle", np.abs(d - thr["median"])), ("far", -d)):
            if short[label] > 0:
                rest = idx[~taken]
                best = rest[np.argsort(key[rest], kind="stable")[: short[label]]]
                for i in best:
                    cat[int(i)] = label + "_refill"; taken[i] = True
        cand = idx[~taken]
        for i in pick_diverse(cand, cl[cand], Z[cand], km.cluster_centers_, want["diversity"], rng):
            cat[int(i)] = "diversity"; taken[i] = True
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


# ------------------------------ 3. quantum inputs: 17 PCA angles (fitted on the train fitting part only) ------------------------------
def angle_inputs(prep, rows, n_qubits):
    """Reuses data_prepare.encode_rotation_pca: standardize, PCA to n_qubits components, scale to angles theta_i in [0, pi] (all fitted on the train fitting part)."""
    both = dict(train=pd.concat([rows["train"], rows["val"]]), test=rows["test"])
    enc = data_prepare.encode_rotation_pca(prep, both, n_qubits, True, verbose=True)
    n_tr = len(rows["train"])
    return dict(train=enc["X_train"][:n_tr], val=enc["X_train"][n_tr:], test=enc["X_test"])


# ------------------------------ 4. hardware: connection, connectivity, the three circuits ------------------------------
def connect():
    """Connects to Quantum Inspire (run `qi login` once in the terminal first). Hardware only: simulator/emulator backends are refused."""
    from qiskit_quantuminspire.qi_provider import QIProvider
    provider = QIProvider()
    names = [b.name for b in provider.backends()]
    print("backends available to you:", names)
    if BACKEND_NAME not in names:
        raise SystemExit(f"backend '{BACKEND_NAME}' not found; set BACKEND_NAME to one of the names printed above")
    if any(t in BACKEND_NAME.lower() for t in ("emulator", "simulator", "qx")):
        raise SystemExit(f"'{BACKEND_NAME}' looks like a simulator; this experiment runs on hardware only")
    return provider, provider.get_backend(BACKEND_NAME)


def inspect_backend(backend):
    """Reads the real coupling map and gate set from the backend. Raises if it cannot (no full connectivity is ever assumed)."""
    cm = getattr(backend, "coupling_map", None)
    if cm is None:
        cm = backend.target.build_coupling_map()
    edges = sorted({tuple(sorted(e)) for e in cm.get_edges()})
    ops = sorted(getattr(backend, "operation_names", None) or backend.target.operation_names)
    n = backend.num_qubits if hasattr(backend, "num_qubits") else backend.target.num_qubits
    degree = {q: sum(q in e for e in edges) for q in range(n)}
    info = dict(name=str(backend.name), num_qubits=int(n), n_couplers=len(edges), edges=edges, degree=degree, operation_names=ops)
    print(f"backend {info['name']}: {n} qubits, {len(edges)} couplers, qubit degrees {dict(degree)}, native operations {ops}")
    return info


def maximal_matching(edges, n):
    """Deterministic greedy maximal matching (couplers with the lowest-degree endpoints first): disjoint couplers, each qubit in at most one."""
    degree = {q: sum(q in e for e in edges) for q in range(n)}
    used, chosen = set(), []
    for a, b in sorted(edges, key=lambda e: (degree[e[0]] + degree[e[1]], e)):
        if a not in used and b not in used:
            chosen.append((a, b)); used.update((a, b))
    return sorted(chosen)


def matching_layers(pairs):
    layers = []
    for p in pairs:
        for layer in layers:
            if all(set(p).isdisjoint(q) for q in layer):
                layer.append(p); break
        else:
            layers.append([p])
    return layers


def make_context(binfo, n_qubits):
    """Logical qubit i (PCA component i) sits on physical qubit i. Both entangling structures use ONLY real couplers, so no routing is needed."""
    if binfo["num_qubits"] < n_qubits:
        raise SystemExit(f"the backend has {binfo['num_qubits']} qubits, {n_qubits} are needed")
    edges = [tuple(e) for e in binfo["edges"] if max(e) < n_qubits]
    pairs = {"none": [], "sparse": maximal_matching(edges, n_qubits), "maximum": sorted(edges)}
    ctx = dict(n=n_qubits, layout=list(range(n_qubits)), pairs=pairs)
    for k, v in pairs.items():
        print(f"  entangling structure '{k}': {len(v)} CZ gates, {len(matching_layers(v))} parallel layers, qubits touched {len({q for e in v for q in e})}")
    return ctx


def build_circuit(arch, theta, ctx, name):
    """RY(theta_i) on every qubit -> CZ on the architecture's couplers -> fixed readout layer -> measurement of all qubits in the Z basis."""
    n = ctx["n"]
    qc = QuantumCircuit(n, name=name)
    for i in range(n):
        qc.ry(float(theta[i]), i)
    for layer in matching_layers(ctx["pairs"][ARCHITECTURES[arch]["pattern"]]):
        for a, b in layer:
            qc.cz(a, b)
    if READOUT_LAYER == "H":
        qc.h(range(n))
    qc.measure_all()
    return qc


def two_qubit_gates(qc):
    return sum(1 for inst in qc.data if inst.operation.name not in ("measure", "barrier") and len(inst.qubits) == 2)


def compile_statistics(backend, inputs, ctx):
    """Compiles one representative circuit per architecture for the real backend; documents depth and gate counts."""
    stats = {}
    for arch in ARCHITECTURES:
        qc = build_circuit(arch, inputs["train"][0], ctx, "probe")
        expected = len(ctx["pairs"][ARCHITECTURES[arch]["pattern"]])
        try:
            t = transpile(qc, backend, initial_layout=ctx["layout"], optimization_level=1)
            g = two_qubit_gates(t)
            stats[arch] = dict(compiled=True, depth=t.depth(), two_qubit_gates=g, expected_cz=expected, ops=dict(t.count_ops()), note=ARCHITECTURES[arch]["note"])
            extra = "" if g == expected else f"  (!) {g - expected:+d} two-qubit gates versus the {expected} CZ gates of the design: compilation added overhead"
        except Exception as e:
            stats[arch] = dict(compiled=False, error=str(e)[:300], note=ARCHITECTURES[arch]["note"])
            extra = ""
        s = stats[arch]
        print(f"  {arch}: " + (f"compiled, depth {s['depth']}, two-qubit gates {s['two_qubit_gates']} (design {expected}){extra}" if s["compiled"] else f"DID NOT COMPILE: {s['error']}"))
    return stats


# ------------------------------ 5. execution budget and plan ------------------------------
def execution_budget(rows):
    n = {k: len(d) for k, d in rows.items()}
    per_arch = sum(n.values())
    total = per_arch * len(ARCHITECTURES)
    batches = -(-total // BATCH_SIZE)
    b = dict(rows_per_split=n, circuits_per_architecture=per_arch, circuits_per_split=dict((k, v * len(ARCHITECTURES)) for k, v in n.items()),
             total_circuits=total, shots_per_circuit=SHOTS, total_shots=total * SHOTS, batch_size=BATCH_SIZE, batches=batches,
             cycles_of_25_circuits=-(-total // 25))
    print("\nEXECUTION BUDGET (one circuit per row per architecture, one Z-basis setting; circuits are jobs, shots are repeats of one circuit)")
    print(f"  rows per split {n} x {len(ARCHITECTURES)} architectures = circuits per split {b['circuits_per_split']}")
    print(f"  TOTAL circuits: {total} | shots per circuit {SHOTS} | total shots {b['total_shots']:,}")
    print(f"  batches of {BATCH_SIZE} circuits: {batches} | cycles of 25 circuits (5 batches queued): {b['cycles_of_25_circuits']}")
    print("  execution time: unknown until measured; measured values are printed while the run progresses")
    if CHECK_EXPECTED_SPLITS and total != EXPECTED_TOTAL_CIRCUITS:
        raise SystemExit(f"the budget is {total} circuits but the agreed budget is {EXPECTED_TOTAL_CIRCUITS}")
    return b


def safe_name(circuit_id):
    return circuit_id.replace("|", "_")


def make_plan(rows, inputs, ctx):
    """One entry per circuit with a stable id: architecture|split|observation index (row id)|measurement setting."""
    plan = []
    for arch in ARCHITECTURES:
        pairs = ctx["pairs"][ARCHITECTURES[arch]["pattern"]]
        for split, d in rows.items():
            for i, rid in enumerate(d.row_id.tolist()):
                theta = inputs[split][i]
                h = hashlib.sha256(np.asarray(theta, float).tobytes() + json.dumps([pairs, SHOTS, READOUT_LAYER, BACKEND_NAME, ANGLE_N_QUBITS]).encode()).hexdigest()
                plan.append(dict(circuit_id=f"{arch}|{split}|{rid}|{MEASUREMENT_SETTING}", architecture=arch, split=split, observation_index=int(rid),
                                 measurement=MEASUREMENT_SETTING, input_hash=h, theta=theta))
    assert len({p["circuit_id"] for p in plan}) == len(plan)
    return plan


# ------------------------------ 6. persistent checkpoint store (SQLite) ------------------------------
class Store:
    """Every circuit has one row; it is updated and committed immediately after every state change, so nothing is lost on interruption."""
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS circuits(circuit_id TEXT PRIMARY KEY, architecture TEXT, split TEXT, observation_index INTEGER, measurement TEXT,
                input_hash TEXT, status TEXT, attempts INTEGER DEFAULT 0, batch_job_id INTEGER, job_id INTEGER, shots INTEGER, counts_json TEXT,
                features_json TEXT, exec_seconds REAL, error TEXT, updated_utc TEXT, run_attempts INTEGER DEFAULT 0, retry_after REAL DEFAULT 0);
            CREATE TABLE IF NOT EXISTS batches(batch_job_id INTEGER PRIMARY KEY, circuit_ids_json TEXT, state TEXT, qpy_path TEXT, submitted_utc TEXT,
                finished_utc TEXT, wall_seconds REAL, error TEXT);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY AUTOINCREMENT, utc TEXT, level TEXT, subject TEXT, message TEXT);""")
        self.db.commit()

    def event(self, level, subject, message):
        self.db.execute("INSERT INTO events(utc,level,subject,message) VALUES(?,?,?,?)", (utc(), level, str(subject), str(message)[:2000]))
        self.db.commit()

    def ensure_plan(self, plan):
        """Adds missing circuits as 'pending'. A stored circuit whose inputs/settings changed is an error (it would mix results of different experiments)."""
        known = dict(self.db.execute("SELECT circuit_id, input_hash FROM circuits").fetchall())
        changed = [p["circuit_id"] for p in plan if p["circuit_id"] in known and known[p["circuit_id"]] != p["input_hash"]]
        if changed:
            raise SystemExit(f"{len(changed)} stored circuits (e.g. {changed[0]}) were created with different inputs or settings. "
                             f"Change RUN_NAME to start a new experiment, or restore the previous settings.")
        new = [(p["circuit_id"], p["architecture"], p["split"], p["observation_index"], p["measurement"], p["input_hash"], "pending", 0, SHOTS, utc())
               for p in plan if p["circuit_id"] not in known]
        self.db.executemany("INSERT INTO circuits(circuit_id,architecture,split,observation_index,measurement,input_hash,status,attempts,shots,updated_utc) "
                            "VALUES(?,?,?,?,?,?,?,?,?,?)", new)
        self.db.commit()
        return len(new)

    def start_run(self):
        """Every start of the script gives failed circuits a fresh set of attempts (they stay recorded, with their total attempt count and last error)."""
        self.db.execute("UPDATE circuits SET run_attempts=0, retry_after=0")
        self.db.commit()

    def status_counts(self):
        return dict(self.db.execute("SELECT status, COUNT(*) FROM circuits GROUP BY status").fetchall())

    def runnable(self):
        """Circuits that are missing or eligible for retry: pending ones first, then failed ones whose retry delay has passed and that have attempts left in this run.
        'submitted' circuits belong to a job that is re-attached, never resubmitted."""
        pending = sorted(x[0] for x in self.db.execute("SELECT circuit_id FROM circuits WHERE status='pending'"))
        retry = sorted(x[0] for x in self.db.execute("SELECT circuit_id FROM circuits WHERE status='failed' AND run_attempts<? AND retry_after<=?", (MAX_ATTEMPTS_PER_CIRCUIT, time.time())))
        random.Random(SELECTION_SEED).shuffle(pending)       # mix architectures/splits in time, so calibration drift is not confounded with them
        return pending + retry

    def waiting_for_retry(self):
        """(number of failed circuits waiting for their retry delay, seconds until the first becomes eligible)."""
        r = self.db.execute("SELECT COUNT(*), MIN(retry_after) FROM circuits WHERE status='failed' AND run_attempts<? AND retry_after>?", (MAX_ATTEMPTS_PER_CIRCUIT, time.time())).fetchone()
        return (r[0], max(0.0, (r[1] or 0) - time.time()))

    def submitted(self, circuit_ids, batch_job_id, job_ids):
        for cid, jid in zip(circuit_ids, job_ids):
            self.db.execute("UPDATE circuits SET status='submitted', batch_job_id=?, job_id=?, updated_utc=? WHERE circuit_id=?", (batch_job_id, jid, utc(), cid))
        self.db.commit()

    def done(self, cid, counts, features, seconds):
        self.db.execute("UPDATE circuits SET status='done', attempts=attempts+1, run_attempts=run_attempts+1, retry_after=0, counts_json=?, features_json=?, exec_seconds=?, error=NULL, updated_utc=? WHERE circuit_id=?",
                        (json.dumps(counts), json.dumps(features), seconds, utc(), cid))
        self.db.commit()

    def failed(self, cid, error):
        n = self.db.execute("SELECT run_attempts FROM circuits WHERE circuit_id=?", (cid,)).fetchone()[0] + 1
        delay = min(RETRY_DELAY_MAX_S, RETRY_DELAY_S * 2 ** (n - 1))
        self.db.execute("UPDATE circuits SET status='failed', attempts=attempts+1, run_attempts=?, retry_after=?, error=?, updated_utc=? WHERE circuit_id=?",
                        (n, time.time() + delay, str(error)[:1500], utc(), cid))
        self.db.commit()

    def release(self, circuit_ids, note):
        """Back to 'pending' without counting an attempt (the job never ran, or could not be recovered)."""
        for cid in circuit_ids:
            self.db.execute("UPDATE circuits SET status='pending', error=?, updated_utc=? WHERE circuit_id=?", (str(note)[:500], utc(), cid))
        self.db.commit()

    def batch_add(self, batch_id, circuit_ids, qpy_path):
        self.db.execute("INSERT OR REPLACE INTO batches(batch_job_id,circuit_ids_json,state,qpy_path,submitted_utc) VALUES(?,?,?,?,?)", (batch_id, json.dumps(circuit_ids), "submitted", qpy_path, utc()))
        self.db.commit()

    def batch_set(self, batch_id, state, wall=None, error=None):
        self.db.execute("UPDATE batches SET state=?, finished_utc=?, wall_seconds=COALESCE(?,wall_seconds), error=? WHERE batch_job_id=?", (state, utc(), wall, error, batch_id))
        self.db.commit()

    def open_batches(self):
        return self.db.execute("SELECT batch_job_id, circuit_ids_json, qpy_path FROM batches WHERE state IN ('submitted','waiting_timeout')").fetchall()

    def features(self, arch, split, row_ids):
        """Feature matrix in the order of row_ids; rows that are not finished are NaN. Features are matched by observation index, never by position."""
        got = {r[0]: json.loads(r[1]) for r in self.db.execute(
            "SELECT observation_index, features_json FROM circuits WHERE architecture=? AND split=? AND status='done'", (arch, split))}
        missing = [r for r in row_ids if r not in got]
        M = np.array([got.get(r, [np.nan] * ANGLE_N_QUBITS) for r in row_ids], dtype=float)
        return M, missing

    def failed_report(self):
        return self.db.execute("SELECT circuit_id, attempts, error FROM circuits WHERE status='failed' ORDER BY circuit_id").fetchall()


# ------------------------------ 7. robust execution on Quantum Inspire ------------------------------
class Platform:
    """Every request goes through call(): minimum spacing between requests, exponential backoff with jitter for HTTP 429 and transient errors."""
    def __init__(self, store):
        self.store, self.last = store, 0.0

    @staticmethod
    def kind(e):
        text = f"{type(e).__name__} {e}"
        status = getattr(e, "status", None)
        if status == 429 or "429" in text or "Too Many Requests" in text:
            return "http429"
        if status in (500, 502, 503, 504) or any(t in text for t in ("Connection", "ConnectTimeout", "ReadTimeout", "Temporary", "Bad Gateway", "Service Unavailable", "Gateway Time-out")):
            return "transient"
        return None

    def call(self, fn, what):
        for attempt in range(API_MAX_RETRIES + 1):
            wait = MIN_API_INTERVAL_S - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            try:
                out = fn()
                self.last = time.time()
                return out
            except Exception as e:
                self.last = time.time()
                k = self.kind(e)
                if k is None or attempt == API_MAX_RETRIES:
                    raise
                delay = min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2 ** attempt) * (1 + random.uniform(-BACKOFF_JITTER, BACKOFF_JITTER))
                retry_after = getattr(e, "headers", None) and e.headers.get("Retry-After")
                if retry_after:
                    try:
                        delay = max(delay, float(retry_after))
                    except ValueError:
                        pass
                self.store.event("warning", what, f"{k}: retry {attempt + 1}/{API_MAX_RETRIES} in {delay:.0f}s ({str(e)[:200]})")
                print(f"  {what}: {k}; waiting {delay:.0f}s, retry {attempt + 1}/{API_MAX_RETRIES}", flush=True)
                time.sleep(delay)


def z_expectations(counts, n):
    """<Z_i> = (shots reading 0 on qubit i - shots reading 1) / shots  (qiskit order: rightmost bit = qubit 0)."""
    total, e = sum(counts.values()), np.zeros(n)
    for bits, v in counts.items():
        b = bits.replace(" ", "")[::-1]
        for q in range(n):
            e[q] += v * (1 if b[q] == "0" else -1)
    return (e / total).tolist()


def submit_batch(platform, backend, store, ids, plans, ctx, jobs_dir):
    """Builds, compiles and submits one batch job. Returns the in-flight record, or None if submission failed (circuits stay pending: nothing was enqueued)."""
    circuits = []
    for cid in ids:
        p = plans[cid]
        qc = build_circuit(p["architecture"], p["theta"], ctx, safe_name(cid))
        t = transpile(qc, backend, initial_layout=ctx["layout"], optimization_level=1)
        t.name = safe_name(cid)
        circuits.append(t)
    try:
        job = platform.call(lambda: backend.run(circuits, shots=SHOTS), "submit batch")
    except Exception as e:
        # a failure inside run() happens before the batch is enqueued, so nothing is running and resubmission cannot create a duplicate
        store.event("error", ",".join(ids), f"submission failed: {e}")
        print(f"  submission failed ({str(e)[:160]}); circuits stay pending", flush=True)
        return None
    batch_id = int(job.batch_job_id)
    job_ids = [cd.job_id for cd in job.circuits_run_data]
    store.submitted(ids, batch_id, job_ids)                        # recorded immediately: from here on the batch is never resubmitted
    path = os.path.join(jobs_dir, f"batch_{batch_id}.qpy")
    try:
        job.serialize(path)                                          # lets a later run re-attach to this batch
    except Exception as e:
        store.event("warning", batch_id, f"could not serialize batch for re-attachment: {e}")
        path = ""
    store.batch_add(batch_id, ids, path)
    return dict(job=job, batch_id=batch_id, ids=ids, t0=time.time(), last_poll=0.0)


def collect_batch(platform, store, rec, n_qubits):
    """Reads the finished batch: per circuit either counts + features (done) or the platform's error message (failed). Returns number of successes."""
    res = platform.call(lambda: rec["job"].result(wait_for_results=False), "fetch results")
    wall = time.time() - rec["t0"]
    messages = getattr(res, "system_messages", None) or {}
    ok = 0
    for cid in rec["ids"]:
        name = safe_name(cid)
        try:
            if name in messages:
                raise RuntimeError(str(messages[name]))
            counts = {str(k).replace(" ", ""): int(v) for k, v in res.get_counts(name).items()}
            if not counts or sum(counts.values()) == 0:
                raise RuntimeError("empty result")
            store.done(cid, counts, z_expectations(counts, n_qubits), wall / len(rec["ids"]))
            ok += 1
        except Exception as e:
            store.failed(cid, e)
            store.event("error", cid, f"circuit failed on the platform: {e}")
    store.batch_set(rec["batch_id"], "finished", wall)
    return ok


def recover_open_batches(platform, store, provider):
    """Batches submitted by an earlier run but not yet collected are re-attached (never resubmitted while they may still be running)."""
    recs = []
    for batch_id, ids_json, path in store.open_batches():
        ids = json.loads(ids_json)
        try:
            from qiskit_quantuminspire.qi_jobs import QIJob
            job = QIJob.deserialize(provider, path)
            recs.append(dict(job=job, batch_id=batch_id, ids=ids, t0=time.time(), last_poll=0.0))
            print(f"re-attached batch {batch_id} ({len(ids)} circuits) from an earlier run", flush=True)
        except Exception as e:
            store.event("error", batch_id, f"could not re-attach (will be resubmitted): {e}")
            print(f"could not re-attach batch {batch_id} ({str(e)[:120]}); its circuits are queued again", flush=True)
            store.release(ids, f"batch {batch_id} could not be re-attached")
            store.batch_set(batch_id, "abandoned", error=str(e)[:300])
    return recs


def run_execution(provider, backend, store, plan, ctx, out_dir):
    """Runs everything that is missing, retrying failures, pausing (not stopping) during backend trouble, until all circuits are done or
    the backend has not produced a successful batch for GIVE_UP_AFTER_HOURS."""
    from qiskit.providers import JobStatus
    platform, plans = Platform(store), {p["circuit_id"]: p for p in plan}
    jobs_dir = os.path.join(out_dir, "jobs"); os.makedirs(jobs_dir, exist_ok=True)
    inflight = recover_open_batches(platform, store, provider)
    t_start = last_success = time.time()
    last_submit, consecutive_bad, pause, done_run = 0.0, 0, PAUSE_S, 0
    print(f"circuits to run now: {len(store.runnable())} runnable + {sum(len(r['ids']) for r in inflight)} in re-attached batches | status {store.status_counts()}")

    def register(ok):
        nonlocal consecutive_bad, last_success, pause, done_run
        done_run += ok
        if ok > 0:
            consecutive_bad, last_success, pause = 0, time.time(), PAUSE_S
        else:
            consecutive_bad += 1

    while True:
        # 1. submit
        queue = store.runnable()
        if queue and len(inflight) < MAX_BATCHES_IN_FLIGHT and time.time() - last_submit >= SUBMISSION_INTERVAL_S:
            ids = queue[:BATCH_SIZE]
            last_submit = time.time()
            rec = submit_batch(platform, backend, store, ids, plans, ctx, jobs_dir)
            if rec is None:
                register(0)
            else:
                inflight.append(rec)
        # 2. poll
        for rec in list(inflight):
            if time.time() - rec["last_poll"] < POLL_INTERVAL_S:
                continue
            rec["last_poll"] = time.time()
            try:
                status = platform.call(rec["job"].status, "batch status")
            except KeyError as e:
                store.event("error", rec["batch_id"], f"unknown batch status {e}")
                inflight.remove(rec); store.batch_set(rec["batch_id"], "waiting_timeout", error=f"unknown status {e}")
                continue
            except Exception as e:
                store.event("error", rec["batch_id"], f"status check failed: {e}")
                continue
            if status == JobStatus.DONE:
                ok = collect_batch(platform, store, rec, ANGLE_N_QUBITS)
                inflight.remove(rec); register(ok)
                avg = (time.time() - t_start) / max(done_run, 1)
                left = len(store.runnable())
                print(f"  batch {rec['batch_id']}: {ok}/{len(rec['ids'])} circuits ok in {time.time() - rec['t0']:.0f}s | this run {done_run} done | MEASURED {avg:.1f}s per circuit "
                      f"-> about {avg * left / 3600:.1f} h for the {left} runnable ones | {store.status_counts()}", flush=True)
            elif time.time() - rec["t0"] > BATCH_MAX_WAIT_S:
                inflight.remove(rec)
                store.batch_set(rec["batch_id"], "waiting_timeout", error=f"still {status} after {BATCH_MAX_WAIT_S}s; kept, will be re-attached")
                store.event("warning", rec["batch_id"], f"stopped waiting after {BATCH_MAX_WAIT_S}s (job may still run; it is re-attached next run, not resubmitted)")
                print(f"  batch {rec['batch_id']} still {status} after {BATCH_MAX_WAIT_S / 3600:.1f} h; not waiting any longer, NOT resubmitted", flush=True)
        # 3. pause during backend trouble, give up only after a long outage
        if consecutive_bad >= PAUSE_AFTER_FAILED_BATCHES:
            if (time.time() - last_success) / 3600 > GIVE_UP_AFTER_HOURS:
                print(f"\nSTOPPED: no successful batch for {GIVE_UP_AFTER_HOURS} h. Everything finished is saved; run the script again later.")
                return False
            print(f"  {consecutive_bad} failed batches in a row; pausing {pause:.0f}s (the run continues afterwards)", flush=True)
            store.event("warning", "run", f"{consecutive_bad} consecutive failed batches; pause {pause:.0f}s")
            time.sleep(pause); pause = min(PAUSE_MAX_S, pause * 2); consecutive_bad = PAUSE_AFTER_FAILED_BATCHES - 1
        if not queue and not inflight:
            waiting, secs = store.waiting_for_retry()
            if waiting == 0:
                return True
            if (time.time() - last_success) / 3600 > GIVE_UP_AFTER_HOURS:
                print(f"\nSTOPPED: no successful batch for {GIVE_UP_AFTER_HOURS} h. Everything finished is saved; run the script again later.")
                return False
            print(f"  {waiting} failed circuits wait for their retry delay (next in {secs:.0f}s)", flush=True)
            time.sleep(min(max(secs, 0.5), 60.0))
            continue
        time.sleep(min(POLL_INTERVAL_S, 2.0) if inflight else 0.5)


# ------------------------------ 8. feature matrices: export ------------------------------
def feature_matrices(store, rows):
    """Quantum feature matrices per architecture and split, rows in the cohort order, matched by observation index. Returns (matrices, missing counts)."""
    F, missing = {}, {}
    for arch in ARCHITECTURES:
        for split, d in rows.items():
            M, miss = store.features(arch, split, d.row_id.tolist())
            F[(arch, split)] = pd.DataFrame(M, columns=[f"{arch}_Z{q}" for q in range(ANGLE_N_QUBITS)], index=d.index)
            missing[(arch, split)] = len(miss)
    return F, missing


def export_feature_matrices(F, missing, rows, out_dir):
    """One file per architecture and split with observation_index and Class beside the 17 features (complete matrices only; partial ones get '_partial')."""
    exp = os.path.join(out_dir, "feature_matrices"); os.makedirs(exp, exist_ok=True)
    for (arch, split), df in F.items():
        out = df.copy()
        out.insert(0, "Class", rows[split].Class.values)
        out.insert(0, "observation_index", rows[split].row_id.values)
        out.to_csv(os.path.join(exp, f"quantum_features_{arch}_{split}{'' if missing[(arch, split)] == 0 else '_partial'}.csv"), index=False)


# ------------------------------ 9. quantum feature selection (unchanged logic) ------------------------------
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


# ------------------------------ 10. XGBoost experiments (reuses xgb_baseline.run) ------------------------------
def xgb_prep(Xf, Xv, Xt, rows, eval_split):
    """eval_split is the cohort whose results are computed: 'val' (architecture selection) or 'test' (final)."""
    return dict(X_fit=Xf, y_fit=rows["train"].Class.values, X_val=Xv, y_val=rows["val"].Class.values, X_test=Xt,
                y_test=rows[eval_split].Class.values, test=rows[eval_split])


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
    """Bootstrap of AP(original + quantum) - AP(original) over the evaluated cohort rows (same rows, same resamples for both models)."""
    s1 = pd.read_csv(os.path.join(dir1, "test_predictions.csv"))["score"].values
    s3 = pd.read_csv(os.path.join(dir3, "test_predictions.csv"))["score"].values
    rng, pos, neg = np.random.default_rng(seed), np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        d.append(average_precision_score(y[i], s3[i]) - average_precision_score(y[i], s1[i]))
    return d


def evaluate(eval_split, rows, orig, F, chosen, prep, tag):
    """Experiments A / B / C for every architecture on one cohort: the models are trained on the TRAIN cohort (early stopping on the VALIDATION cohort)."""
    label = {"val": "validation", "test": "test"}[eval_split]
    y = rows[eval_split].Class.values
    base = {s: run_xgb(xgb_prep(orig["train"], orig["val"], orig[eval_split], rows, eval_split), os.path.join(OUT_DIR, "xgb", f"{tag}_A_original_seed{s}"), s) for s in XGB_SEEDS}
    table = []
    for arch in ARCHITECTURES:
        res = {"A": [], "B": [], "C": []}
        for s in XGB_SEEDS:
            d = os.path.join(OUT_DIR, "xgb", f"{tag}_{arch}_%s_seed{s}")
            cols = chosen[arch]
            res["A"].append(base[s])
            res["B"].append(run_xgb(xgb_prep(F[(arch, "train")][cols], F[(arch, "val")][cols], F[(arch, eval_split)][cols], rows, eval_split), d % "B_quantum_only", s))
            aug = lambda sp: pd.concat([orig[sp], F[(arch, sp)][cols]], axis=1)
            res["C"].append(run_xgb(xgb_prep(aug("train"), aug("val"), aug(eval_split), rows, eval_split), d % "C_augmented", s))
        mean = lambda e: {k: float(np.mean([r[k] for r in res[e]])) for k in res[e][0]}
        mA, mB, mC = mean("A"), mean("B"), mean("C")
        boot = paired_delta_ap(os.path.join(OUT_DIR, "xgb", f"{tag}_A_original_seed{XGB_SEEDS[0]}"), os.path.join(OUT_DIR, "xgb", f"{tag}_{arch}_C_augmented_seed{XGB_SEEDS[0]}"), y, BOOTSTRAPS)
        row = dict(cohort=label, architecture=arch, note=ARCHITECTURES[arch]["note"], selected_features=";".join(chosen[arch]), cohort_rows=len(y),
                   cohort_fraud_prevalence=float(y.mean()), AP_original=mA["ap"], AP_quantum_only=mB["ap"], AP_augmented=mC["ap"], delta_AP=mC["ap"] - mA["ap"],
                   delta_AP_relative_pct=100 * (mC["ap"] - mA["ap"]) / max(mA["ap"], 1e-9), delta_AP_ci95_low=float(np.percentile(boot, 2.5)),
                   delta_AP_ci95_high=float(np.percentile(boot, 97.5)), delta_AP_ci_bonferroni_low=float(np.percentile(boot, 2.5 / len(ARCHITECTURES))),
                   delta_AP_ci_bonferroni_high=float(np.percentile(boot, 100 - 2.5 / len(ARCHITECTURES))), source="hardware:" + BACKEND_NAME)
        for k in ("roc_auc", "precision", "recall", "f1", "mcc", "recall_at_1pct_fpr", "precision_at_recall_0.5", "precision_at_recall_0.8"):
            row[f"{k}_original"], row[f"{k}_quantum_only"], row[f"{k}_augmented"], row[f"delta_{k}"] = mA[k], mB[k], mC[k], mC[k] - mA[k]
        table.append(row)
        print(f"  [{label}] {arch}: selected {chosen[arch]} | AP original {mA['ap']:.3f} | quantum only {mB['ap']:.3f} | augmented {mC['ap']:.3f} | delta AP {row['delta_AP']:+.3f} "
              f"(95% CI {row['delta_AP_ci95_low']:+.3f} to {row['delta_AP_ci95_high']:+.3f})")
    out = pd.DataFrame(table)
    out.to_csv(os.path.join(OUT_DIR, f"comparison_{label}.csv"), index=False)
    return out


# ------------------------------ 11. main ------------------------------
def main():
    global OUT_DIR
    OUT_DIR = os.path.join(RESULTS_DIR, RUN_NAME)
    os.makedirs(OUT_DIR, exist_ok=True)
    log = open(os.path.join(OUT_DIR, "log.txt"), "a")
    sys.stdout = Tee(sys.__stdout__, log)
    print(f"\n===== run {RUN_NAME}, {time.strftime('%Y-%m-%d %H:%M:%S')} =====")

    prep, splits = prepare_data()
    print("\nobservation selection (per split, all frauds retained):")
    rows = select_observations(prep, splits)
    inputs = angle_inputs(prep, rows, ANGLE_N_QUBITS)
    budget = execution_budget(rows)

    provider, backend = connect()
    binfo = inspect_backend(backend)
    ctx = make_context(binfo, ANGLE_N_QUBITS)
    print("\ncompiling one representative circuit per architecture for the real backend:")
    stats = compile_statistics(backend, inputs, ctx)
    if not all(s["compiled"] for s in stats.values()):
        raise SystemExit("an architecture did not compile for this backend; see above")

    plan = make_plan(rows, inputs, ctx)
    store = Store(os.path.join(OUT_DIR, "experiment.sqlite"))
    added = store.ensure_plan(plan)
    store.start_run()
    print(f"\ncheckpoint database: {len(plan)} circuits in the plan, {added} new | status {store.status_counts()}")
    json.dump(dict(settings={k: v for k, v in globals().items() if k.isupper()}, architectures=ARCHITECTURES, backend=binfo, compile_statistics=stats,
                   entangling_pairs=ctx["pairs"], layout=ctx["layout"], execution_budget=budget, selected_row_ids={k: d.row_id.tolist() for k, d in rows.items()}),
              open(os.path.join(OUT_DIR, "config.json"), "w"), indent=1, default=str)

    try:
        run_execution(provider, backend, store, plan, ctx, OUT_DIR)
    except KeyboardInterrupt:
        print("\ninterrupted: everything finished is saved; batches already submitted will be re-attached when you run the script again")
        raise SystemExit(130)
    counts = store.status_counts()
    print(f"\nexecution summary: {counts} of {len(plan)} circuits")
    fails = store.failed_report()
    if fails:
        print(f"{len(fails)} circuits are currently 'failed' (attempts so far, last error); they are retried automatically at the next start:")
        for cid, att, err in fails[:15]:
            print(f"  {cid}  attempts so far {att}  last error: {str(err)[:150]}")
    F, missing = feature_matrices(store, rows)
    export_feature_matrices(F, missing, rows, OUT_DIR)
    if counts.get("done", 0) != len(plan):
        print("not all circuits are finished, so the XGBoost experiments are not run yet. Run the script again to continue (only the missing circuits are executed).")
        raise SystemExit(1)
    print("all circuits finished; feature matrices exported to", os.path.join(OUT_DIR, "feature_matrices"))

    # ---- quantum feature selection: fitted on the TRAIN rows only
    orig = {sp: rows[sp][prep["features"]] for sp in rows}
    chosen = {}
    for arch in ARCHITECTURES:
        chosen[arch], tab = select_quantum_features(arch, F[(arch, "train")], rows["train"].Class.values, N_SELECTED_QUANTUM_FEATURES)
        tab.to_csv(os.path.join(OUT_DIR, f"quantum_feature_selection_{arch}.csv"), index=False)

    # ---- stage 1: architecture selection from TRAIN / VALIDATION only
    print("\nSTAGE 1: architecture selection on the validation cohort (the test cohort is not touched)")
    val = evaluate("val", rows, orig, F, chosen, prep, "val")
    frozen_path = os.path.join(OUT_DIR, "frozen_choice.json")
    if os.path.exists(frozen_path):
        frozen = json.load(open(frozen_path))
        print(f"using the choice frozen on {frozen['frozen_utc']}: {frozen['architecture']}")
    else:
        best = val.sort_values(["delta_AP", "architecture"], ascending=[False, True]).iloc[0]
        frozen = dict(architecture=best["architecture"], criterion="largest validation delta-AP (augmented minus original)", validation_delta_AP=float(best["delta_AP"]),
                      selected_quantum_features=chosen, n_selected=N_SELECTED_QUANTUM_FEATURES, frozen_utc=utc(),
                      validation_results=val[["architecture", "AP_original", "AP_quantum_only", "AP_augmented", "delta_AP"]].to_dict("records"))
        json.dump(frozen, open(frozen_path, "w"), indent=1)
        print(f"FROZEN before the test cohort is evaluated: {frozen['architecture']} (validation delta-AP {frozen['validation_delta_AP']:+.3f}); saved to {frozen_path}")

    # ---- stage 2: test cohort
    print("\nSTAGE 2: test cohort (selected cohort, 25% fraud prevalence)")
    test = evaluate("test", rows, orig, F, chosen, prep, "test")
    test["frozen_primary"] = test.architecture == frozen["architecture"]
    test.to_csv(os.path.join(OUT_DIR, "comparison_test.csv"), index=False)
    print(f"\nprimary result (frozen architecture {frozen['architecture']}): delta AP "
          f"{float(test[test.frozen_primary].delta_AP.iloc[0]):+.3f}; the other architectures are secondary.")
    print("Reading guide: cohort prevalence is about 25%, not the original 0.148%; AP and precision here are not population values. The intervals only reflect "
          "cohort-row sampling, and a positive delta is not evidence of quantum advantage.")


if __name__ == "__main__":
    main()
