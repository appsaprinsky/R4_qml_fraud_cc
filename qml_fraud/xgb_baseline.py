"""XGBoost baseline: training, evaluation and saving of results. Data comes from data_prepare.prepare()."""
import json
import os

import numpy as np
import pandas as pd
import xgboost
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, matthews_corrcoef,
                             precision_recall_curve, roc_auc_score, roc_curve)
from xgboost import XGBClassifier

FIXED_PARAMS = dict(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8)


def random_params(rng):
    return dict(n_estimators=500, max_depth=int(rng.choice([3, 4, 5, 6, 8])),
                learning_rate=float(np.exp(rng.uniform(np.log(0.02), np.log(0.3)))), subsample=float(rng.uniform(0.6, 1)),
                colsample_bytree=float(rng.uniform(0.5, 1)), min_child_weight=int(rng.choice([1, 3, 5, 10])),
                scale_pos_weight=float(rng.choice([1, 10, 100])))


def threshold_results(y, p, thr):
    pred = p >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=float(thr), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), f1=2 * tp / max(2 * tp + fp + fn, 1),
                mcc=matthews_corrcoef(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred), accuracy=(tp + tn) / len(y))


def run(prep, out_dir, params=FIXED_PARAMS, tune_trials=0, imbalance="none", shuffle_check=True, seed=42, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    os.makedirs(out_dir, exist_ok=True)
    Xf, yf, Xv, yv, Xt, yt = (prep[k] for k in ("X_fit", "y_fit", "X_val", "y_val", "X_test", "y_test"))
    rng = np.random.default_rng(seed)

    # ---- train: fixed parameters, or random search scored on the validation part
    weight = float((yf == 0).sum() / max((yf == 1).sum(), 1)) if imbalance == "weight" else 1.0
    candidates = [dict(params, scale_pos_weight=weight)] if tune_trials == 0 else [random_params(rng) for _ in range(tune_trials)]
    best_ap, model, trials = -1, None, []
    for i, p in enumerate(candidates):
        m = XGBClassifier(**p, tree_method="hist", eval_metric="aucpr", early_stopping_rounds=30, random_state=seed)
        m.fit(Xf, yf, eval_set=[(Xv, yv)], verbose=False)
        ap = average_precision_score(yv, m.predict_proba(Xv)[:, 1])
        trials.append(dict(trial=i, val_pr_auc=ap, trees_used=m.best_iteration + 1, **p))
        if tune_trials:
            say(f"  trial {i + 1}/{tune_trials}: validation PR-AUC {ap:.4f}")
        if ap > best_ap:
            best_ap, model, best_params = ap, m, p
    say(f"validation PR-AUC {best_ap:.3f} (best of {len(candidates)} setting(s)), trees used: {model.best_iteration + 1}")

    pt = model.predict_proba(Xt)[:, 1]

    # ---- test (day 2), scored once
    fpr, tpr, _ = roc_curve(yt, pt)
    boot, pos, neg = [], np.where(yt == 1)[0], np.where(yt == 0)[0]
    for _ in range(500):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        boot.append(average_precision_score(yt[i], pt[i]))
    summary = dict(test_pr_auc=average_precision_score(yt, pt), test_pr_auc_ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                   test_roc_auc=roc_auc_score(yt, pt), test_recall_at_1pct_fpr=float(tpr[fpr <= 0.01].max()),
                   val_pr_auc=best_ap, trees_used=int(model.best_iteration + 1), params=best_params, n_test=int(len(yt)),
                   n_test_frauds=int(yt.sum()), n_fit=int(len(yf)), n_val=int(len(yv)), n_val_frauds=int(yv.sum()),
                   xgboost_version=xgboost.__version__, seed=seed)
    say(f"\nTEST (day 2): PR-AUC {summary['test_pr_auc']:.4f} (95% bootstrap CI {summary['test_pr_auc_ci95'][0]:.3f} to {summary['test_pr_auc_ci95'][1]:.3f})  "
        f"ROC-AUC {summary['test_roc_auc']:.4f}  recall at 1% FPR {summary['test_recall_at_1pct_fpr']:.4f}")

    rows = {}
    for name, thr in (("threshold_0.5", 0.5),):                      # fixed threshold 0.5 only
        r = threshold_results(yt, pt, thr); rows[name] = r
        say(f"\n--- {name}: threshold {thr:.4f} ---")
        cm = pd.DataFrame([[r["tn"], r["fp"]], [r["fn"], r["tp"]]], index=["actual legit", "actual fraud"], columns=["pred legit", "pred fraud"])
        say(cm)
        say(f"precision {r['precision']:.4f}  recall {r['recall']:.4f}  F1 {r['f1']:.4f}  MCC {r['mcc']:.4f}  balanced acc {r['balanced_accuracy']:.4f}  accuracy {r['accuracy']:.5f}")
        cm.to_csv(os.path.join(out_dir, f"confusion_matrix_{name}.csv"))
    say(f"\n(accuracy is not informative here: a model that flags nothing already scores {100 * (1 - yt.mean()):.2f}%)")

    if shuffle_check:
        ms = XGBClassifier(**FIXED_PARAMS, tree_method="hist", random_state=seed).fit(Xf, rng.permutation(yf))
        summary["shuffled_label_pr_auc"] = average_precision_score(yt, ms.predict_proba(Xt)[:, 1])
        say(f"\nshuffled-label check: test PR-AUC {summary['shuffled_label_pr_auc']:.4f} (should be close to the test fraud rate {yt.mean():.4f}; much higher would mean leakage)")

    # ---- save everything
    pd.DataFrame(rows).T.rename_axis("operating_point").to_csv(os.path.join(out_dir, "metrics.csv"))
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=float)
    pd.DataFrame(trials).to_csv(os.path.join(out_dir, "tuning_trials.csv"), index=False)
    pred = prep["test"][["row_id", "Time", "Class"]].copy(); pred["score"] = pt
    pred["pred_threshold_0.5"] = (pt >= 0.5).astype(int)
    pred.to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
    pr, rc, _ = precision_recall_curve(yt, pt)
    pd.DataFrame({"precision": pr, "recall": rc}).to_csv(os.path.join(out_dir, "pr_curve.csv"), index=False)
    pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(os.path.join(out_dir, "roc_curve.csv"), index=False)
    imp = model.get_booster().get_score(importance_type="gain")
    pd.Series(imp, name="gain").sort_values(ascending=False).rename_axis("feature").to_csv(os.path.join(out_dir, "feature_importance.csv"))
    model.save_model(os.path.join(out_dir, "xgb_model.json"))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(rc, pr); ax[0].set(xlabel="recall", ylabel="precision", title=f"PR curve (PR-AUC {summary['test_pr_auc']:.3f})")
        ax[1].plot(fpr, tpr); ax[1].set(xlabel="false positive rate", ylabel="recall", title=f"ROC curve (AUC {summary['test_roc_auc']:.3f})")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "curves.png"), dpi=130); plt.close(fig)
    except ImportError:
        say("(matplotlib not installed: curves.png skipped, curve data saved as csv)")
    say(f"\nXGBoost results saved in {out_dir}")
    return summary
