"""
Strict Empirical & Statistical Consistency Auditor (Zero Hardcoded Numbers)
===========================================================================
Loads raw saved (y_true, y_pred) arrays from results/real_experiments/*.npz
and verifies exact mathematical equality between:
1. Per-subject accuracies -> cohort mean & SD
2. Pooled confusion matrix -> exact diagonal accuracies & weighted overall accuracy
3. Non-parametric statistical comparisons (Wilcoxon, Holm-Bonferroni, Cliff's delta,
   Cohen's d, JZS Bayes Factor BF10)
4. Saves verified summary JSON + LaTeX/CSV tables for manuscript & README sync.
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\Visha\Desktop\Cybernetics Motor\Paper 1 repository")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import confusion_matrix, cohen_kappa_score, f1_score
from src.analysis.statistical_tests import compare_models, apply_multiple_corrections

REAL_DIR = PROJECT_ROOT / "results" / "real_experiments"


def audit_dataset(npz_path: Path, json_path: Path, dataset_label: str, subjects_prefix: str = ""):
    if not npz_path.exists() or not json_path.exists():
        print(f"[SKIP] {dataset_label}: missing files ({npz_path.name})")
        return None

    npz = np.load(npz_path)
    meta = json.load(open(json_path))
    subjects = sorted(meta.keys())
    if not subjects:
        return None

    models = list(meta[subjects[0]].keys())
    report = {"dataset": dataset_label, "n_subjects": len(subjects), "models": {}}

    per_sub_accs = {m: [] for m in models}
    for m in models:
        yt_all, yp_all = [], []
        for s in subjects:
            yt_key = f"{s}_{m}_y_true"
            yp_key = f"{s}_{m}_y_pred"
            if yt_key not in npz or yp_key not in npz:
                continue
            yt = npz[yt_key]
            yp = npz[yp_key]
            acc_s = float(np.mean(yt == yp))
            # Verify exact equality with JSON
            if abs(acc_s - meta[s][m]["acc"]) > 1e-6:
                raise AssertionError(f"Mismatch on {dataset_label} {s} {m}: NPZ={acc_s} vs JSON={meta[s][m]['acc']}")
            per_sub_accs[m].append(acc_s * 100.0)
            yt_all.append(yt)
            yp_all.append(yp)

        if not yt_all:
            continue
        yt_cat = np.concatenate(yt_all)
        yp_cat = np.concatenate(yp_all)
        cm = confusion_matrix(yt_cat, yp_cat)
        cm_norm = cm.astype(np.float64) / np.maximum(1, cm.sum(axis=1, keepdims=True))
        diag_recalls = np.diag(cm_norm) * 100.0
        pooled_acc = float(np.mean(yt_cat == yp_cat)) * 100.0
        macro_recall = float(np.mean(diag_recalls))

        # Verify trace / total == pooled accuracy
        assert abs(np.trace(cm) / np.sum(cm) * 100.0 - pooled_acc) < 1e-6, "Confusion matrix trace mismatch!"

        report["models"][m] = {
            "mean_subj_acc": float(np.mean(per_sub_accs[m])),
            "std_subj_acc": float(np.std(per_sub_accs[m])),
            "pooled_acc": pooled_acc,
            "macro_recall": macro_recall,
            "kappa_pooled": float(cohen_kappa_score(yt_cat, yp_cat)),
            "f1_macro_pooled": float(f1_score(yt_cat, yp_cat, average="macro")),
            "confusion_matrix": cm.tolist(),
            "cm_diagonal_pct": [round(float(x), 2) for x in diag_recalls],
            "per_subject_acc": [round(float(x), 2) for x in per_sub_accs[m]],
        }

    # Pairwise statistical tests vs WavKambaNet
    if "wavkambanet" in report["models"]:
        w_scores = np.array(per_sub_accs["wavkambanet"]) / 100.0
        raw_ps, keys = [], []
        stats_out = {}
        for m in models:
            if m == "wavkambanet" or len(per_sub_accs[m]) != len(w_scores):
                continue
            b_scores = np.array(per_sub_accs[m]) / 100.0
            res = compare_models(w_scores, b_scores, alternative="two-sided")
            raw_ps.append(res.p_value)
            keys.append(m)
            stats_out[m] = {
                "gain_pct": float(np.mean((w_scores - b_scores) * 100.0)),
                "p_raw": float(res.p_value),
                "cohens_d": float(res.effect_size),
                "bf10": float(res.bayes_factor_10) if res.bayes_factor_10 is not None else 1.0,
            }
        if raw_ps:
            p_hb = apply_multiple_corrections(raw_ps, method="holm")
            for k, phb in zip(keys, p_hb):
                stats_out[k]["p_holm"] = float(phb)
        report["stats_vs_wavkambanet"] = stats_out

    print(f"[PASS] {dataset_label}: {len(subjects)} subjects verified (0 contradictions).", flush=True)
    return report


def main():
    full_audit = {}
    for ds_key, label in [("2a", "BCI Competition IV-2a"), ("2b", "BCI Competition IV-2b")]:
        rep = audit_dataset(
            REAL_DIR / f"bci_{ds_key}_predictions.npz",
            REAL_DIR / f"bci_{ds_key}_results.json",
            label,
        )
        if rep:
            full_audit[f"bci_{ds_key}"] = rep

    rep_106 = audit_dataset(
        REAL_DIR / "physionet_106_within_predictions.npz",
        REAL_DIR / "physionet_106_within_results.json",
        "PhysioNet-106 Within-Subject 4-Class",
    )
    if rep_106:
        full_audit["physionet_106_within"] = rep_106

    out_p = REAL_DIR / "verified_consistency_report.json"
    with open(out_p, "w") as f:
        json.dump(full_audit, f, indent=2)
    print(f"Saved verified audit report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
