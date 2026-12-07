"""
Master Real-Experiment Pipeline for Wav-KambaNet (BSPC Submission)
==================================================================
Executes end-to-end in resumable stages:
1. Re-evaluate pruned Wav-KambaNet (use_wav_kan=False, 12 Morlets, sigma_min=0.015, wd=0)
   on BCI IV-2a (9 subj) & BCI IV-2b (9 subj), updating JSON/NPZ/checkpoints.
2. Run real iso-FLOPs ablations (2a), causal early-detection/ITR (2a),
   and wearable channel pruning (PhysioNet S001-S010).
3. Run PhysioNet-106 4-class within-subject 5-fold CV + 10-fold cross-subject transfer.
4. Run strict mathematical & statistical consistency verification.
"""

import gc
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(r"c:\Users\Visha\Desktop\Cybernetics Motor\Paper 1 repository")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.data.bci_iv_loader import BCIIVDataset
from src.data.alignment import apply_euclidean_alignment
from src.models.wav_kambanet import WavKambaNet
from scripts.run_bci2a_2b_full import train_and_eval, OUT_DIR, CKPT_DIR
from scripts.run_ablations_pruning_itr import (
    run_real_ablations_2a,
    run_early_detection_itr_2a,
    run_channel_pruning_physionet,
)
from scripts.run_physionet_109_full import (
    audit_and_cache_all_109,
    run_within_subject_106,
    run_cross_subject_106,
)
from scripts.verify_consistency import main as verify_all


def refresh_wavkambanet_bci(dataset_key: str):
    marker = OUT_DIR / f".refreshed_wavkamba_v22_{dataset_key}"
    if marker.exists():
        print(f"[SKIP] WavKambaNet v2.2 already refreshed for BCI IV-{dataset_key}", flush=True)
        return

    print("\n" + "=" * 80, flush=True)
    print(f"STEP 1: Evaluating Pruned Wav-KambaNet v2.2 on BCI IV-{dataset_key}", flush=True)
    print("=" * 80, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = BCIIVDataset(dataset_key, cache_dir=PROJECT_ROOT / "data" / "cache_v2")
    n_ch = len(loader.ch_names)
    n_cls = loader.n_classes

    res_json_path = OUT_DIR / f"bci_{dataset_key}_results.json"
    preds_npz_path = OUT_DIR / f"bci_{dataset_key}_predictions.npz"
    all_res = json.load(open(res_json_path)) if res_json_path.exists() else {}
    npz_data = dict(np.load(preds_npz_path)) if preds_npz_path.exists() else {}

    accs = []
    for sub in loader.subject_ids:
        sub_key = f"{'A' if dataset_key == '2a' else 'B'}{sub:02d}"
        d = loader.load_subject(sub)
        X, y = d["X"][..., :1000], d["y"]
        tr_m, te_m = d["train_mask"], d["test_mask"]
        pos, chs = d["electrode_positions"], d["ch_names"]

        X_tr = torch.from_numpy(apply_euclidean_alignment(X[tr_m])).to(device)
        X_te = torch.from_numpy(apply_euclidean_alignment(X[te_m])).to(device)
        y_tr = torch.from_numpy(y[tr_m]).long().to(device)
        y_te = y[te_m].copy()
        del d, X, y
        gc.collect()

        mu = X_tr.mean(dim=(0, 2), keepdim=True)
        sd = X_tr.std(dim=(0, 2), keepdim=True) + 1e-6
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd

        hubs = 8 if n_ch >= 8 else 6
        builder = lambda p=pos, c=chs, h=hubs: WavKambaNet(
            num_channels=n_ch,
            num_classes=n_cls,
            timepoints=1000,
            sampling_rate=250.0,
            electrode_positions=p,
            ch_names=c,
            num_wavelets=12,
            num_spatial_hubs=h,
            use_wav_kan=False,
            d_model=40,
            d_state=8,
            expand_factor=1,
            num_mamba_layers=1,
        )
        ckpt_p = CKPT_DIR / f"bci_{dataset_key}_{sub_key}_wavkambanet.pt"
        res = train_and_eval(
            builder, X_tr, y_tr, X_te, y_te,
            epochs=100, batch_size=32, lr=2.5e-3,
            is_wavkamba=True, save_ckpt_path=ckpt_p
        )
        npz_data[f"{sub_key}_wavkambanet_y_true"] = res.pop("y_true")
        npz_data[f"{sub_key}_wavkambanet_y_pred"] = res.pop("y_pred")
        if sub_key not in all_res:
            all_res[sub_key] = {}
        all_res[sub_key]["wavkambanet"] = res
        accs.append(res["acc"] * 100.0)
        print(f"  {sub_key} | wavkambanet_v2.2 | acc={res['acc']*100:5.2f}% | kappa={res['kappa']:.3f} | {res['train_sec']:.1f}s", flush=True)

        with open(res_json_path, "w") as f:
            json.dump(all_res, f, indent=2)
        np.savez_compressed(preds_npz_path, **npz_data)

    print(f"--- Pruned Wav-KambaNet v2.2 BCI IV-{dataset_key} Mean: {np.mean(accs):.2f}% +/- {np.std(accs):.2f}% ---", flush=True)
    marker.write_text("done")


if __name__ == "__main__":
    refresh_wavkambanet_bci("2a")
    refresh_wavkambanet_bci("2b")
    run_real_ablations_2a()
    run_early_detection_itr_2a()
    run_channel_pruning_physionet()
    ds, valid_subs = audit_and_cache_all_109()
    run_within_subject_106(ds, valid_subs)
    run_cross_subject_106(ds, valid_subs)
    verify_all()
