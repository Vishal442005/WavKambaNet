import json, numpy as np
from pathlib import Path

REAL_DIR = Path(r"c:\Users\Visha\Desktop\Cybernetics Motor\Paper 1 repository\results\real_experiments")
rep = json.load(open(REAL_DIR / "verified_consistency_report.json"))
for ds_k, ds_v in rep.items():
    print(f"=== {ds_v['dataset']} (N={ds_v['n_subjects']}) ===")
    for m, mv in ds_v["models"].items():
        print(f"  {m:16s}: mean={mv['mean_subj_acc']:5.2f}% +/- {mv['std_subj_acc']:5.2f}% | pooled={mv['pooled_acc']:5.2f}% | kappa={mv['kappa_pooled']:.3f} | diag={mv['cm_diagonal_pct']}")
    if "stats_vs_wavkambanet" in ds_v:
        print("  Stats vs WavKambaNet:")
        for m, sv in ds_v["stats_vs_wavkambanet"].items():
            ph = sv.get("p_holm", sv["p_raw"])
            print(f"    vs {m:16s}: gain={sv['gain_pct']:+6.2f}% | p_holm={ph:.4e} | d={sv['cohens_d']:+.2f} | BF10={sv['bf10']:.2e}")

ab = json.load(open(REAL_DIR / "ablation_2a_real_results.json"))
print("=== BCI IV-2a Real Ablations (N=9) ===")
keys = list(next(iter(ab.values())).keys())
for k in keys:
    vals = [ab[s][k]["acc"] * 100 for s in sorted(ab)]
    prms = ab[sorted(ab)[0]][k]["params"]
    print(f"  {k:22s}: {np.mean(vals):5.2f}% +/- {np.std(vals):4.2f}% | params={prms:,}")
