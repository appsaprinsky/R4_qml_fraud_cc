"""Run everything from here:  python main.py   (all settings are the variables below; no command-line arguments)

data_prepare.py        loading, cleaning, day split, features, small quantum sample
xgb_baseline.py        XGBoost baseline + saving of its results
qsvm_quantum_inspire.py QSVM on Quantum Inspire hardware
"""
import json
import os
import sys
import time

import data_prepare
import xgb_baseline

# ------------------------------ settings ------------------------------
DATA_PATH = "phpKo8OWT.arff"
RESULTS_DIR = "results"            # every run gets its own sub-folder here

# data preparation
SPLIT_SECONDS = 86400              # Time < this = day 1 (train), Time >= this = day 2 (test)
DEDUPE_EXACT = True                # drop rows identical in ALL columns (what the papers do)
DEDUPE_WITHIN_DAY_IGNORING_TIME = True    # drop rows identical in V1-V28 + Amount within a day (stricter than the papers; approved for now)
DROP_TEST_ROWS_SEEN_IN_TRAIN = True       # drop day-2 rows whose V1-V28 + Amount also occur on day 1
DROP_TIME = True                   # raw Time is not a feature
ADD_HOUR = False                   # add hour of day as a feature
LOG_AMOUNT = False                 # use log1p(Amount)
SCALE_AMOUNT = False               # RobustScaler on Amount (no effect on XGBoost)
VAL_FRACTION = 0.2                 # last 20% (by time) of day 1 = validation part

# XGBoost
RUN_XGB = True
TUNE_TRIALS = 0                    # 0 = fixed parameters, 20 = random search over 20 parameter sets
IMBALANCE = "none"                 # "none" or "weight" (scale_pos_weight = legit/fraud)
SHUFFLE_CHECK = True
SEED = 42

# QSVM on Quantum Inspire (the same 5 train + 2 test rows are used by both models)
RUN_QSVM_AMPLITUDE = True#False         # model 1: amplitude encoding of all features (29 features -> 32 amplitudes -> 5 qubits)
RUN_QSVM_ROTATION = False          # model 2: rotation (ZZ feature map) encoding of 17 PCA components -> 17 qubits
QI_BACKEND_NAME = "Tuna-17"        # must be one of the names printed by get_backend()
ALLOW_EMULATOR = False
N_TRAIN, N_FRAUD_TRAIN = 15, 2      # 5 training points, 2 of them fraud
N_TEST, N_FRAUD_TEST = 2, 1        # 2 test points from day 2, 1 of them fraud
N_PCA_COMPONENTS = 17              # rotation model: number of PCA components = number of qubits
PCA_STANDARDIZE = True             # rotation model: standardize the features before PCA
AMPLITUDE_CLIP = None              # amplitude model: None = no clipping, e.g. 5 = clip standardized values to +-5 before normalizing
SHOTS = 1024
FEATURE_MAP_REPS = 1               # rotation model only
ENTANGLEMENT = "linear"            # rotation model only: "linear", "full" or "none"
MAX_TWO_QUBIT_GATES = None         # None = no limit (counts are printed); e.g. 40 = stop if a transpiled circuit has more
# ------------------------------------------------------------------------


class Tee:
    """Everything printed goes to the screen and to log.txt."""
    def __init__(self, *files):
        self.files = files
    def write(self, s):
        for f in self.files:
            f.write(s)
    def flush(self):
        for f in self.files:
            f.flush()


out_dir = os.path.join(RESULTS_DIR, time.strftime("%Y-%m-%d_%H%M%S"))
os.makedirs(out_dir, exist_ok=True)
log_file = open(os.path.join(out_dir, "log.txt"), "w")
sys.stdout = Tee(sys.__stdout__, log_file)
settings = {k: v for k, v in globals().items() if k.isupper()}
json.dump(settings, open(os.path.join(out_dir, "settings.json"), "w"), indent=1)
print(f"results will be saved in {out_dir}\n")

prep = data_prepare.prepare(DATA_PATH, SPLIT_SECONDS, DEDUPE_EXACT, DEDUPE_WITHIN_DAY_IGNORING_TIME, DROP_TEST_ROWS_SEEN_IN_TRAIN,
                            DROP_TIME, ADD_HOUR, LOG_AMOUNT, SCALE_AMOUNT, VAL_FRACTION)
data_prepare.save_cleaning(prep, out_dir)

if RUN_XGB:
    xgb_baseline.run(prep, os.path.join(out_dir, "xgb"), tune_trials=TUNE_TRIALS, imbalance=IMBALANCE,
                     shuffle_check=SHUFFLE_CHECK, seed=SEED)

if RUN_QSVM_AMPLITUDE or RUN_QSVM_ROTATION:
    import qsvm_quantum_inspire as qsvm
    rows = data_prepare.pick_quantum_rows(prep, N_TRAIN, N_TEST, N_FRAUD_TRAIN, N_FRAUD_TEST, SEED)
    backend = qsvm.get_backend(QI_BACKEND_NAME, ALLOW_EMULATOR)
    if RUN_QSVM_AMPLITUDE:
        sample = data_prepare.encode_amplitude(prep, rows, AMPLITUDE_CLIP)
        qsvm.run_qsvm(sample, os.path.join(out_dir, "qsvm_amplitude"), backend, "amplitude", SHOTS, max_two_qubit_gates=MAX_TWO_QUBIT_GATES)
    if RUN_QSVM_ROTATION:
        sample = data_prepare.encode_rotation_pca(prep, rows, N_PCA_COMPONENTS, PCA_STANDARDIZE)
        qsvm.run_qsvm(sample, os.path.join(out_dir, "qsvm_rotation"), backend, "rotation", SHOTS, FEATURE_MAP_REPS, ENTANGLEMENT, MAX_TWO_QUBIT_GATES)

print(f"\nall done; everything is in {out_dir}")
log_file.flush()
