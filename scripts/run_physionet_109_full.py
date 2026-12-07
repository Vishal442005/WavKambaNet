"""
Full 109-Subject PhysioNet EEGMMIDB Benchmark (4-Class Within-Subject & Cross-Subject)
======================================================================================
1. Audits and caches all 109 subjects (S001-S109, task='4_class', 160 Hz, 0.5-40 Hz).
2. Runs 5-fold within-subject CV across all valid subjects for Wav-KambaNet vs
   canonical baselines (EEGNet, ShallowFBCSPNet, ATCNet, EEGConformer).
3. Runs 10-fold subject-disjoint Cross-Subject Transfer (zero calibration on held-out
   subjects) producing exact zero-shot predictions for every subject.
4. Saves incremental JSON metrics + raw (y_true, y_pred) NPZ files + checkpoints.
"""

import gc
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(r"c:\Users\Visha\Desktop\Cybernetics Motor\Paper 1 repository")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold, KFold

from src.data.physionet_loader import PhysioNetMIDataset
from src.data.alignment import compute_alignment_matrix, apply_euclidean_alignment
from src.data.augmentations import segmentation_and_reconstruction
from src.models.wav_kambanet import WavKambaNet
from src.models.baselines import get_baseline_model

OUT_DIR = PROJECT_ROOT / "results" / "real_experiments"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

MOTOR_DIR = r"c:\Users\Visha\Desktop\Cybernetics Motor\Motor"


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_eval_tensor(
    builder,
    X_tr_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    X_te_t: torch.Tensor,
    y_te_np: np.ndarray,
    epochs: int = 60,
    batch_size: int = 24,
    lr: float = 2.0e-3,
    weight_decay: float = 2e-2,
    seed: int = 42,
    is_wavkamba: bool = False,
    save_ckpt: Path = None,
):
    set_seed(seed)
    device = X_tr_t.device
    m = builder().to(device)
    decay_p, nodecay_p = [], []
    for n, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ["freq_logits", "sigma_logits", "alpha", "bias", "bn", "norm"]):
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW([
        {"params": decay_p, "weight_decay": weight_decay},
        {"params": nodecay_p, "weight_decay": 0.0},
    ], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    for _ in range(epochs):
        m.train()
        X_aug = segmentation_and_reconstruction(X_tr_t, y_tr_t, n_segments=8, p=0.6)
        perm = torch.randperm(len(X_aug), device=device)
        for i in range(0, len(X_aug), batch_size):
            idx = perm[i : i + batch_size]
            bx, by = X_aug[idx], y_tr_t[idx]
            if torch.rand(1, device=device).item() < 0.5:
                bx = bx + 0.05 * torch.randn_like(bx)
            opt.zero_grad()
            loss = crit(m(bx), by)
            if is_wavkamba:
                loss = loss + 0.005 * m.dirichlet_smoothness_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()

    m.eval()
    with torch.no_grad():
        preds = [m(X_te_t[j : j + 64]).argmax(dim=-1).cpu().numpy() for j in range(0, len(X_te_t), 64)]
        y_pred = np.concatenate(preds, axis=0)

    if save_ckpt is not None:
        torch.save(m.state_dict(), save_ckpt)

    del m, opt, sched
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return y_pred


def audit_and_cache_all_109():
    print("=" * 80, flush=True)
    print("STAGE A: Auditing & Caching All 109 PhysioNet Subjects (4-Class, 160 Hz)", flush=True)
    print("=" * 80, flush=True)
    ds = PhysioNetMIDataset(
        root_dir=MOTOR_DIR,
        subjects=list(range(1, 110)),
        exclude_subjects=(),  # Load ALL 109 to audit explicitly
        task="4_class",
        l_freq=0.5,
        h_freq=40.0,
        resample_freq=160.0,
        tmin=0.0,
        tmax=4.0,
        normalize=None,
        cache_dir=PROJECT_ROOT / "data" / "cache_physio_160hz",
    )
    audit_rows = {}
    valid_subs = []
    for sub in ds.subject_ids:
        try:
            d = ds.load_subject(sub)
            X, y = d["X"], d["y"]
            u, c = np.unique(y, return_counts=True)
            is_valid = (X.shape[1] == 64 and X.shape[2] >= 640 and len(u) == 4 and int(sub[1:]) not in (88, 92, 100))
            audit_rows[sub] = {
                "shape": list(X.shape),
                "sfreq": float(d["sfreq"]),
                "class_counts": {int(k): int(v) for k, v in zip(u, c)},
                "included_106": bool(is_valid),
            }
            if is_valid:
                valid_subs.append(sub)
        except Exception as e:
            audit_rows[sub] = {"error": str(e), "included_106": False}

    with open(OUT_DIR / "physionet_109_audit.json", "w") as f:
        json.dump(audit_rows, f, indent=2)
    print(f"Audited {len(audit_rows)} subjects -> {len(valid_subs)} valid 64-ch 4-class subjects.", flush=True)
    return ds, valid_subs


def run_within_subject_106(ds: PhysioNetMIDataset, valid_subs):
    print("\n" + "=" * 80, flush=True)
    print(f"STAGE B: Within-Subject 5-Fold CV Across {len(valid_subs)} PhysioNet Subjects", flush=True)
    print("=" * 80, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = ["wavkambanet", "eegnet", "shallow_convnet", "atcnet"]
    res_path = OUT_DIR / "physionet_106_within_results.json"
    npz_path = OUT_DIR / "physionet_106_within_predictions.npz"

    all_res = json.load(open(res_path)) if res_path.exists() else {}
    npz_data = dict(np.load(npz_path)) if npz_path.exists() else {}

    for idx_s, sub in enumerate(valid_subs, 1):
        if sub in all_res and all(m in all_res[sub] for m in models):
            continue

        if sub not in all_res:
            all_res[sub] = {}

        d = ds.load_subject(sub)
        X, y = d["X"][..., :640], d["y"]
        chs = d["ch_names"]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        t0 = time.time()
        sub_y_true = {m: [] for m in models}
        sub_y_pred = {m: [] for m in models}
        sub_fold_accs = {m: [] for m in models}

        for f_idx, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(y)), y)):
            X_tr_np, y_tr_np = X[tr_i], y[tr_i]
            X_te_np, y_te_np = X[te_i], y[te_i]

            R_inv = compute_alignment_matrix(X_tr_np)
            X_tr = torch.from_numpy(apply_euclidean_alignment(X_tr_np, R_inv_sqrt=R_inv)).to(device)
            X_te = torch.from_numpy(apply_euclidean_alignment(X_te_np, R_inv_sqrt=R_inv)).to(device)
            y_tr = torch.from_numpy(y_tr_np).long().to(device)

            mu, sd = X_tr.mean((0, 2), keepdim=True), X_tr.std((0, 2), keepdim=True) + 1e-6
            X_tr = (X_tr - mu) / sd
            X_te = (X_te - mu) / sd

            for mname in models:
                if mname == "wavkambanet":
                    builder = lambda c=chs: WavKambaNet(
                        64, 4, 640, 160.0, ch_names=c,
                        num_wavelets=12, num_spatial_hubs=8, use_wav_kan=False,
                        envelope_stride_sec=0.18,
                        d_model=40, d_state=8, expand_factor=1, num_mamba_layers=1
                    )
                    ckpt = CKPT_DIR / f"physio_{sub}_fold0_wavkambanet.pt" if (f_idx == 0 and idx_s <= 10) else None
                    yp = train_eval_tensor(
                        builder, X_tr, y_tr, X_te, y_te_np,
                        epochs=65, batch_size=24, lr=2.5e-3, seed=42 + f_idx,
                        is_wavkamba=True, save_ckpt=ckpt
                    )
                else:
                    builder = lambda mn=mname: get_baseline_model(mn, 64, 640, 4, sfreq=160.0)
                    yp = train_eval_tensor(
                        builder, X_tr, y_tr, X_te, y_te_np,
                        epochs=65, batch_size=24, lr=1.5e-3, seed=42 + f_idx,
                        is_wavkamba=False
                    )
                sub_y_true[mname].append(y_te_np)
                sub_y_pred[mname].append(yp)
                sub_fold_accs[mname].append(float(np.mean(yp == y_te_np)))

        for mname in models:
            yt = np.concatenate(sub_y_true[mname])
            yp = np.concatenate(sub_y_pred[mname])
            all_res[sub][mname] = {
                "acc": float(np.mean(yt == yp)),
                "fold_std": float(np.std(sub_fold_accs[mname])),
                "kappa": float(cohen_kappa_score(yt, yp)),
                "f1_macro": float(f1_score(yt, yp, average="macro")),
                "fold_accs": [round(float(x), 4) for x in sub_fold_accs[mname]],
            }
            npz_data[f"{sub}_{mname}_y_true"] = yt
            npz_data[f"{sub}_{mname}_y_pred"] = yp

        with open(res_path, "w") as f:
            json.dump(all_res, f, indent=2)
        np.savez_compressed(npz_path, **npz_data)

        dt = time.time() - t0
        print(
            f"[{idx_s:3d}/{len(valid_subs)}] {sub} ({dt:4.1f}s): "
            f"WavKamba={all_res[sub]['wavkambanet']['acc']*100:5.2f}% | "
            f"EEGNet={all_res[sub]['eegnet']['acc']*100:5.2f}% | "
            f"Shallow={all_res[sub]['shallow_convnet']['acc']*100:5.2f}% | "
            f"ATCNet={all_res[sub]['atcnet']['acc']*100:5.2f}%",
            flush=True,
        )
        del d, X, y
        gc.collect()


def run_cross_subject_106(ds: PhysioNetMIDataset, valid_subs):
    print("\n" + "=" * 80, flush=True)
    print(f"STAGE C: 10-Fold Subject-Disjoint Cross-Subject Transfer ({len(valid_subs)} Subjects)", flush=True)
    print("=" * 80, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = ["wavkambanet", "eegnet", "shallow_convnet", "atcnet"]
    res_path = OUT_DIR / "physionet_106_cross_subject_results.json"
    npz_path = OUT_DIR / "physionet_106_cross_subject_predictions.npz"

    # Load all EA-aligned subject arrays into float32 CPU RAM (~1.5 GB total for 106 subjects x 90 x 64 x 640? Wait: 106*90*64*640*4 = 1.56 GB!)
    # Load fold-by-fold cleanly to keep RAM < 1.2 GB!
    kf = KFold(n_splits=10, shuffle=True, random_state=42)
    subs_arr = np.array(valid_subs)

    all_res = json.load(open(res_path)) if res_path.exists() else {}
    npz_data = dict(np.load(npz_path)) if npz_path.exists() else {}

    for fold_idx, (tr_sub_i, te_sub_i) in enumerate(kf.split(subs_arr)):
        tr_subs = subs_arr[tr_sub_i]
        te_subs = subs_arr[te_sub_i]
        fold_key = f"fold_{fold_idx}"
        if fold_key in all_res and all(m in all_res[fold_key] for m in models):
            print(f"[{fold_key}] Cached — skipping.", flush=True)
            continue

        all_res[fold_key] = {}
        X_tr_list, y_tr_list = [], []
        chs = None
        for s in tr_subs:
            d = ds.load_subject(s)
            if chs is None:
                chs = d["ch_names"]
            X_s = apply_euclidean_alignment(d["X"][..., :640])
            X_tr_list.append(X_s)
            y_tr_list.append(d["y"])

        X_tr_np = np.concatenate(X_tr_list, axis=0)
        y_tr_np = np.concatenate(y_tr_list, axis=0)
        del X_tr_list, y_tr_list
        gc.collect()

        mu = X_tr_np.mean(axis=(0, 2), keepdims=True)
        sd = X_tr_np.std(axis=(0, 2), keepdims=True) + 1e-6
        X_tr_np = ((X_tr_np - mu) / sd).astype(np.float32)

        X_tr_t = torch.from_numpy(X_tr_np)
        y_tr_t = torch.from_numpy(y_tr_np).long()
        del X_tr_np, y_tr_np
        gc.collect()

        # Prepare test subjects individually (unsupervised EA per unseen test subject!)
        te_dict = {}
        for s in te_subs:
            d = ds.load_subject(s)
            X_s = ((apply_euclidean_alignment(d["X"][..., :640]) - mu) / sd).astype(np.float32)
            te_dict[s] = (torch.from_numpy(X_s).to(device), d["y"])

        for mname in models:
            set_seed(42 + fold_idx)
            if mname == "wavkambanet":
                m = WavKambaNet(
                    64, 4, 640, 160.0, ch_names=chs,
                    num_wavelets=12, num_spatial_hubs=10, use_wav_kan=False,
                    envelope_stride_sec=0.18,
                    d_model=48, d_state=12, expand_factor=1, num_mamba_layers=1
                ).to(device)
                lr = 2.0e-3
                is_w = True
            else:
                m = get_baseline_model(mname, 64, 640, 4, sfreq=160.0).to(device)
                lr = 1.5e-3
                is_w = False

            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-2)
            epochs = 35
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)

            t0 = time.time()
            N_tr = len(X_tr_t)
            for _ in range(epochs):
                m.train()
                perm = torch.randperm(N_tr)
                for i in range(0, N_tr, 64):
                    idx = perm[i : i + 64]
                    bx, by = X_tr_t[idx].to(device), y_tr_t[idx].to(device)
                    opt.zero_grad()
                    loss = crit(m(bx), by)
                    if is_w:
                        loss = loss + 0.005 * m.dirichlet_smoothness_loss()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                    opt.step()
                sched.step()

            m.eval()
            per_sub_acc = {}
            yt_all, yp_all = [], []
            with torch.no_grad():
                for s, (xs_t, ys_np) in te_dict.items():
                    yp = m(xs_t).argmax(dim=-1).cpu().numpy()
                    per_sub_acc[str(s)] = float(np.mean(yp == ys_np))
                    yt_all.append(ys_np)
                    yp_all.append(yp)
                    npz_data[f"cross_{s}_{mname}_y_true"] = ys_np
                    npz_data[f"cross_{s}_{mname}_y_pred"] = yp

            yt_cat = np.concatenate(yt_all)
            yp_cat = np.concatenate(yp_all)
            all_res[fold_key][mname] = {
                "mean_acc": float(np.mean(list(per_sub_acc.values()))),
                "kappa": float(cohen_kappa_score(yt_cat, yp_cat)),
                "per_subject": per_sub_acc,
                "train_sec": round(time.time() - t0, 1),
            }
            print(
                f"  [{fold_key}] {mname:16s}: zero-shot acc={all_res[fold_key][mname]['mean_acc']*100:5.2f}% "
                f"(kappa={all_res[fold_key][mname]['kappa']:.3f}, {all_res[fold_key][mname]['train_sec']}s)",
                flush=True,
            )
            del m, opt, sched
            torch.cuda.empty_cache()

        with open(res_path, "w") as f:
            json.dump(all_res, f, indent=2)
        np.savez_compressed(npz_path, **npz_data)
        del X_tr_t, y_tr_t, te_dict
        gc.collect()


if __name__ == "__main__":
    ds, valid_subs = audit_and_cache_all_109()
    run_within_subject_106(ds, valid_subs)
    run_cross_subject_106(ds, valid_subs)
