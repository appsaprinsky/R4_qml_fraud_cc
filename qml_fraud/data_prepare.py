"""Data loading, cleaning, splitting and feature preparation. No models in this file."""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler

NOT_FEATURES = ("row_id", "Time", "Class")


# ------------------------------ loading ------------------------------
def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_arff(path):
    """Reads the OpenML ARFF file; sorted by Time; 'row_id' is the original position in the file."""
    data, _ = arff.loadarff(path)
    df = pd.DataFrame(data)
    df = df.apply(lambda c: c.str.decode("utf-8") if c.dtype == object else c)
    df["Class"] = df["Class"].astype(str).str.strip("'\" ").astype(int)
    df = df.astype(float).astype({"Class": int})
    df.insert(0, "row_id", np.arange(len(df)))
    return df.sort_values("Time", kind="stable").reset_index(drop=True)


def count(df):
    return {"rows": int(len(df)), "frauds": int(df.Class.sum())}


# ------------------------------ cleaning steps ------------------------------
def remove_exact_duplicates(df):
    """Rows identical in ALL columns (Time included). Keeps the first one. Returns (clean, removed)."""
    cols = [c for c in df.columns if c != "row_id"]
    dup = df.duplicated(subset=cols, keep="first")
    return df[~dup].reset_index(drop=True), df[dup]


def remove_repeats_ignoring_time(part, features):
    """Rows identical in V1-V28 + Amount to an earlier row of the same day (Time may differ). Returns (clean, removed)."""
    dup = part.duplicated(subset=features, keep="first")
    return part[~dup], part[dup]


def test_rows_seen_in_train(train, test, features):
    """Boolean mask: day-2 rows whose V1-V28 + Amount also occur in day 1."""
    return pd.MultiIndex.from_frame(test[features]).isin(pd.MultiIndex.from_frame(train[features]))


def add_features(df, log_amount, add_hour):
    df = df.copy()
    if log_amount:
        df["Amount"] = np.log1p(df["Amount"])
    if add_hour:
        df["Hour"] = (df["Time"] % 86400) / 3600       # hour of day, comparable across both days
    return df


# ------------------------------ main entry ------------------------------
def prepare(data_path, split_seconds=86400, dedupe_exact=True, dedupe_within_day_ignoring_time=False,
            drop_test_rows_seen_in_train=True, drop_time=True, add_hour=False, log_amount=False,
            scale_amount=False, val_fraction=0.2, verbose=True):
    """Returns a dict with everything the models need (see the keys at the bottom)."""
    say = print if verbose else (lambda *a, **k: None)
    df = load_arff(data_path)
    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
    say(df.drop(columns="row_id").head(), "\n")
    say("shape:", df.drop(columns="row_id").shape, "| Time range:", df.Time.min(), "to", df.Time.max(),
        "| missing values:", int(df.isna().sum().sum()))
    say("classes:", df.Class.value_counts().to_dict(), f"| fraud rate {100 * df.Class.mean():.3f}%\n")
    assert df.isna().sum().sum() == 0, "missing values found: decide how to handle them before going on"

    features = [c for c in df.columns if c not in NOT_FEATURES]
    log, removed = [{"step": "loaded", **count(df)}], {}

    if dedupe_exact:                                                   # step 1, as in the papers
        df, rem = remove_exact_duplicates(df)
        removed["exact_duplicates"] = rem
        log.append({"step": "exact duplicates removed (all columns)", "removed_rows": len(rem),
                    "removed_frauds": int(rem.Class.sum()), **count(df)})
        ok = (len(rem), len(df), int(df.Class.sum())) == (1081, 283726, 473)
        say(f"step 1, exact duplicates removed: {len(rem)} rows ({int(rem.Class.sum())} frauds) -> {len(df)} rows, {int(df.Class.sum())} frauds")
        say("  papers report 1,081 rows (19 frauds) removed, leaving 283,726 rows and 473 frauds:", "MATCH" if ok else "differs (check your file)")

    train, test = df[df.Time < split_seconds], df[df.Time >= split_seconds]
    log.append({"step": "day 1 (train)", **count(train)}); log.append({"step": "day 2 (test)", **count(test)})
    say(f"split by day -> day 1 (train): {len(train)} rows, {train.Class.sum()} frauds | day 2 (test): {len(test)} rows, {test.Class.sum()} frauds")

    if dedupe_within_day_ignoring_time:                                # optional, stricter than the papers
        train, rem_tr = remove_repeats_ignoring_time(train, features)
        test, rem_te = remove_repeats_ignoring_time(test, features)
        removed["repeats_ignoring_time_day1"], removed["repeats_ignoring_time_day2"] = rem_tr, rem_te
        log.append({"step": "repeats ignoring Time removed", "removed_train": len(rem_tr), "removed_test": len(rem_te),
                    "removed_frauds": int(rem_tr.Class.sum() + rem_te.Class.sum())})
        say(f"extra step, repeats ignoring Time removed: day 1 {len(rem_tr)}, day 2 {len(rem_te)} (frauds {int(rem_tr.Class.sum() + rem_te.Class.sum())})")

    seen = test_rows_seen_in_train(train, test, features)
    say(f"day-2 rows whose V1-V28 + Amount also occur on day 1: {int(seen.sum())} ({int(test[seen].Class.sum())} frauds)")
    if drop_test_rows_seen_in_train:
        removed["test_rows_seen_in_train"] = test[seen]
        test = test[~seen]
        log.append({"step": "day-2 rows seen on day 1 removed", "removed_rows": int(seen.sum()), **count(test)})
        assert not test_rows_seen_in_train(train, test, features).any()
    log.append({"step": "final train (day 1)", **count(train)}); log.append({"step": "final test (day 2)", **count(test)})

    train, test = add_features(train, log_amount, add_hour), add_features(test, log_amount, add_hour)
    cols = features + (["Hour"] if add_hour else []) + ([] if drop_time else ["Time"])
    n_val = int(len(train) * val_fraction)
    fit, val, test = train.iloc[:-n_val].copy(), train.iloc[-n_val:].copy(), test.copy()   # validation = latest part of day 1
    if scale_amount:
        sc = RobustScaler().fit(fit[["Amount"]])                       # fitted on the fitting part only
        for d in (fit, val, test):
            d["Amount"] = sc.transform(d[["Amount"]])
    say(f"\nfit: {len(fit)} rows, {fit.Class.sum()} frauds | validation: {len(val)} rows, {val.Class.sum()} frauds | "
        f"test: {len(test)} rows, {test.Class.sum()} frauds\nfeatures used ({len(cols)}): {cols}\n")
    return dict(fit=fit, val=val, test=test, features=cols, cleaning_log=log, removed=removed,
                data_md5=file_md5(data_path), data_path=data_path,
                X_fit=fit[cols], y_fit=fit.Class.values, X_val=val[cols], y_val=val.Class.values,
                X_test=test[cols], y_test=test.Class.values)


def save_cleaning(prep, out_dir):
    """Cleaning log, file hash, first rows, and every removed row (so you can inspect them)."""
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "cleaning_log.json"), "w") as f:
        json.dump({"data_path": prep["data_path"], "data_md5": prep["data_md5"], "features": prep["features"],
                   "steps": prep["cleaning_log"]}, f, indent=1)
    prep["fit"].head(5).to_csv(os.path.join(out_dir, "data_head.csv"), index=False)
    for name, rows in prep["removed"].items():
        if len(rows):
            rows.to_csv(os.path.join(out_dir, f"removed_{name}.csv"), index=False)


# ------------------------------ tiny sample for the quantum test ------------------------------
def pick_quantum_rows(prep, n_train=5, n_test=2, n_fraud_train=2, n_fraud_test=1, seed=0):
    """The same rows are used by both quantum models. Train rows come from the day-1 fitting part, test rows from day 2."""
    rng = np.random.default_rng(seed)

    def draw(part, n, n_fraud):
        fr = part[part.Class == 1].sample(n_fraud, random_state=int(rng.integers(1 << 30)))
        lg = part[part.Class == 0].sample(n - n_fraud, random_state=int(rng.integers(1 << 30)))
        return pd.concat([fr, lg]).sample(frac=1, random_state=int(rng.integers(1 << 30)))

    return dict(train=draw(prep["fit"], n_train, n_fraud_train), test=draw(prep["test"], n_test, n_fraud_test))


def _model_columns(prep):
    return [c for c in prep["features"] if c != "Time"]


def encode_rotation_pca(prep, rows, n_components=17, standardize=True, verbose=True):
    """Rotation encoding: PCA (fitted on the day-1 fitting part) keeps n_components components, each scaled to an angle in
    [0, pi] using the 1st-99th percentile range of the fitting part. One qubit per component."""
    cols, fit = _model_columns(prep), prep["fit"]
    sc = StandardScaler().fit(fit[cols]) if standardize else None
    prepare_x = (lambda d: sc.transform(d[cols])) if standardize else (lambda d: d[cols].to_numpy())
    pca = PCA(n_components=n_components, random_state=0).fit(prepare_x(fit))
    Z = pca.transform(prepare_x(fit))
    lo, hi = np.percentile(Z, [1, 99], axis=0)
    angles = lambda d: np.clip((pca.transform(prepare_x(d)) - lo) / np.where(hi - lo == 0, 1, hi - lo), 0, 1) * np.pi
    if verbose:
        print(f"PCA to {n_components} components (standardized first: {standardize}): explained variance "
              f"{100 * pca.explained_variance_ratio_.sum():.1f}% (first five: {np.round(100 * pca.explained_variance_ratio_[:5], 1)}%)")
    return dict(X_train=angles(rows["train"]), y_train=rows["train"].Class.to_numpy(), X_test=angles(rows["test"]),
                y_test=rows["test"].Class.to_numpy(), train_row_id=rows["train"].row_id.tolist(), test_row_id=rows["test"].row_id.tolist(),
                description=f"PCA {n_components} components, standardized first: {standardize}, explained variance {pca.explained_variance_ratio_.sum():.3f}")


def encode_amplitude(prep, rows, clip=None, verbose=True):
    """Amplitude encoding: all features of a row (standardized with the fitting-part mean/std, optionally clipped to +-clip)
    become the amplitudes of one quantum state: zero-padded to the next power of two and scaled to length 1."""
    cols, fit = _model_columns(prep), prep["fit"]
    sc = StandardScaler().fit(fit[cols])

    def vectors(d):
        x = sc.transform(d[cols])
        if clip is not None:
            x = np.clip(x, -clip, clip)
        size = 1 << int(np.ceil(np.log2(x.shape[1])))
        x = np.hstack([x, np.zeros((len(x), size - x.shape[1]))])
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    if verbose:
        print(f"amplitude encoding: {len(cols)} features -> {1 << int(np.ceil(np.log2(len(cols))))} amplitudes = {int(np.ceil(np.log2(len(cols))))} qubits (clip {clip})")
    return dict(X_train=vectors(rows["train"]), y_train=rows["train"].Class.to_numpy(), X_test=vectors(rows["test"]),
                y_test=rows["test"].Class.to_numpy(), train_row_id=rows["train"].row_id.tolist(), test_row_id=rows["test"].row_id.tolist(),
                description=f"amplitude encoding of {len(cols)} features, clip {clip}")
