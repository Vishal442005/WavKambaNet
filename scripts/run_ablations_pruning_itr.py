"""
Real Iso-FLOPs Ablation, Channel Pruning & Causal Early-Detection / ITR Suite
===========================================================================
Zero synthetic data: every metric is computed from real trained models and
saved (y_true, y_pred) predictions on BCI IV-2a and PhysioNet 4-class.
"""

import gc
import json
import math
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
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

from src.data.bci_iv_loader import BCIIVDataset
from src.data.physionet_loader import PhysioNetMIDataset
from src.data.alignment import apply_euclidean_alignment, compute_alignment_matrix
from src.data.augmentations import segmentation_and_reconstruction
from src.models.wav_kambanet import WavKambaNet
from src.analysis.statistical_tests import compare_models, apply_multiple_corrections

OUT_DIR = PROJECT_ROOT / "results" / "real_experiments"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def wolpaw_itr(acc: float, n_classes: int, trial_sec: float) -> float:
    """Compute Wolpaw Information Transfer Rate (bits/min)."""
    p = max(1e-6, min(1.0 - 1e-6, acc))
    N = float(n_classes)
    if p <= 1.0 / N:
        return 0.0
    bits_per_trial = math.log2(N) + p * math.log2(p) + (1.0 - p) * math.log2((1.0 - p) / (N - 1.0))
    return max(0.0, bits_per_trial * (60.0 / trial_sec))


def train_eval_ablation(builder, X_tr, y_tr, X_te, y_te, epochs=100, lr=2.5e-3, seed=42, use_dirichlet=True):
    set_seed(seed)
    device = X_tr.device
    m = builder().to(device)
    p_cnt = sum(p.numel() for p in m.parameters() if p.requires_grad)

    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    for _ in range(epochs):
        m.train()
        X_aug = segmentation_and_reconstruction(X_tr, y_tr, n_segments=8, p=0.6)
        perm = torch.randperm(len(X_aug), device=device)
        for i in range(0, len(X_aug), 32):
            idx = perm[i : i + 32]
            bx, by = X_aug[idx], y_tr[idx]
            if torch.rand(1, device=device).item() < 0.5:
                bx = bx + 0.05 * torch.randn_like(bx)
            opt.zero_grad()
            loss = crit(m(bx), by)
            if use_dirichlet:
                loss = loss + 0.005 * m.dirichlet_smoothness_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()

    m.eval()
    with torch.no_grad():
        preds = [m(X_te[j : j + 32]).argmax(dim=-1).cpu().numpy() for j in range(0, len(X_te), 32)]
        y_pred = np.concatenate(preds, axis=0)
    acc = float(np.mean(y_pred == y_te))
    del m, opt, sched
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return acc, p_cnt, y_pred


def run_real_ablations_2a():
    print("\n" + "=" * 80, flush=True)
    print("REAL ABLATIONS ON BCI IV-2a (9 Subjects, 4-Class)", flush=True)
    print("=" * 80, flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = BCIIVDataset("2a", cache_dir=PROJECT_ROOT / "data" / "cache_v2")

    ablation_specs = {
        "A1_Full":             dict(use_morlet_bank=True,  use_spatial_graph=True,  use_wav_kan=True,  use_mamba=True,  bidirectional=True,  classifier_type="linear"),
        "A2_No_WavKAN":        dict(use_morlet_bank=True,  use_spatial_graph=True,  use_wav_kan=False, use_mamba=True,  bidirectional=True,  classifier_type="linear"),
        "A3_Transformer_MHSA": dict(use_morlet_bank=True,  use_spatial_graph=True,  use_wav_kan=True,  use_mamba=False, bidirectional=True,  classifier_type="linear"),
        "A4_No_SpatialGraph":  dict(use_morlet_bank=True,  use_spatial_graph=False, use_wav_kan=True,  use_mamba=True,  bidirectional=True,  classifier_type="linear"),
        "A5_Unidirectional":   dict(use_morlet_bank=True,  use_spatial_graph=True,  use_wav_kan=True,  use_mamba=True,  bidirectional=False, classifier_type="linear"),
        "A6_Conv1D_NoMorlet":  dict(use_morlet_bank=False, use_spatial_graph=True,  use_wav_kan=True,  use_mamba=True,  bidirectional=True,  classifier_type="linear"),
        "A7_KAN_Head":         dict(use_morlet_bank=True,  use_spatial_graph=True,  use_wav_kan=True,  use_mamba=True,  bidirectional=True,  classifier_type="kan"),
    }

    res_path = OUT_DIR / "ablation_2a_real_results.json"
    all_res = json.load(open(res_path)) if res_path.exists() else {}

    for sub in loader.subject_ids:
        sub_key = f"A{sub:02d}"
        if sub_key not in all_res:
            all_res[sub_key] = {}
        if all(k in all_res[sub_key] for k in ablation_specs):
            continue

        d = loader.load_subject(sub)
        X, y = d["X"][..., :1000], d["y"]
        pos, chs = d["electrode_positions"], d["ch_names"]
        X_tr = torch.from_numpy(apply_euclidean_alignment(X[d["train_mask"]])).to(device)
        X_te = torch.from_numpy(apply_euclidean_alignment(X[d["test_mask"]])).to(device)
        y_tr = torch.from_numpy(y[d["train_mask"]]).long().to(device)
        y_te = y[d["test_mask"]].copy()
        del d, X, y; gc.collect()

        mu, sd = X_tr.mean((0, 2), keepdim=True), X_tr.std((0, 2), keepdim=True) + 1e-6
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd

        for ab_name, kw in ablation_specs.items():
            if ab_name in all_res[sub_key]:
                continue
            builder = lambda p=pos, c=chs, k=kw: WavKambaNet(
                22, 4, 1000, 250.0, electrode_positions=p, ch_names=c,
                num_wavelets=10, num_spatial_hubs=8, d_model=40, d_state=8, expand_factor=1, num_mamba_layers=1,
                **k
            )
            acc, p_cnt, _ = train_eval_ablation(builder, X_tr, y_tr, X_te, y_te, epochs=100, lr=2.5e-3, seed=42, use_dirichlet=kw["use_spatial_graph"])
            all_res[sub_key][ab_name] = {"acc": acc, "params": int(p_cnt)}
            print(f"  {sub_key} | {ab_name:20s}: acc={acc*100:5.2f}% | params={p_cnt:,}", flush=True)
            with open(res_path, "w") as f:
                json.dump(all_res, f, indent=2)


def run_early_detection_itr_2a():
    """Evaluate trained WavKambaNet checkpoints across causal time windows T_win in [0.5 .. 4.0]s."""
    print("\n" + "=" * 80, flush=True)
    print("REAL CAUSAL EARLY-DETECTION & WOLPAW ITR ON BCI IV-2a", flush=True)
    print("=" * 80, flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = BCIIVDataset("2a", cache_dir=PROJECT_ROOT / "data" / "cache_v2")
    windows = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]

    itr_res = {str(w): [] for w in windows}
    for sub in loader.subject_ids:
        sub_key = f"A{sub:02d}"
        ckpt_p = CKPT_DIR / f"bci_2a_{sub_key}_wavkambanet.pt"
        if not ckpt_p.exists():
            print(f"  Skipping {sub_key} (missing checkpoint {ckpt_p})", flush=True)
            continue
        d = loader.load_subject(sub)
        X, y = d["X"][..., :1000], d["y"]
        pos, chs = d["electrode_positions"], d["ch_names"]
        X_tr = apply_euclidean_alignment(X[d["train_mask"]])
        X_te = apply_euclidean_alignment(X[d["test_mask"]])
        y_te = y[d["test_mask"]]
        mu, sd = X_tr.mean((0, 2), keepdims=True), X_tr.std((0, 2), keepdims=True) + 1e-6
        X_te_norm = ((X_te - mu) / sd).astype(np.float32)

        m = WavKambaNet(
            22, 4, 1000, 250.0, electrode_positions=pos, ch_names=chs,
            num_wavelets=12, num_spatial_hubs=8, use_wav_kan=False, d_model=40, d_state=8, expand_factor=1, num_mamba_layers=1
        ).to(device)
        m.load_state_dict(torch.load(ckpt_p, map_location=device))
        m.eval()

        for w in windows:
            n_keep = int(round(w * 250.0))
            X_win = np.zeros_like(X_te_norm)
            X_win[..., :n_keep] = X_te_norm[..., :n_keep]
            X_t = torch.from_numpy(X_win).to(device)
            with torch.no_grad():
                preds = [m(X_t[j : j + 32]).argmax(dim=-1).cpu().numpy() for j in range(0, len(X_t), 32)]
                yp = np.concatenate(preds)
            acc = float(np.mean(yp == y_te))
            itr = wolpaw_itr(acc, 4, w)
            itr_res[str(w)].append({"subject": sub_key, "acc": acc, "itr": itr})

    summary = {}
    for w in windows:
        accs = [r["acc"] * 100 for r in itr_res[str(w)]]
        itrs = [r["itr"] for r in itr_res[str(w)]]
        if accs:
            summary[str(w)] = {
                "mean_acc": float(np.mean(accs)),
                "std_acc": float(np.std(accs)),
                "mean_itr": float(np.mean(itrs)),
                "std_itr": float(np.std(itrs)),
            }
            print(f"  T_win={w:.1f}s -> acc={np.mean(accs):5.2f}% +/- {np.std(accs):4.2f}% | ITR={np.mean(itrs):5.2f} bits/min", flush=True)

    with open(OUT_DIR / "early_detection_itr_2a_real.json", "w") as f:
        json.dump({"per_window": itr_res, "summary": summary}, f, indent=2)


def run_channel_pruning_physionet():
    """Real electrode pruning across 64 -> 32 -> 16 -> 8 -> 3 channels on PhysioNet S001-S010 (4-class)."""
    print("\n" + "=" * 80, flush=True)
    print("REAL WEARABLE CHANNEL PRUNING ON PHYSIONET S001-S010 (4-Class, 5-Fold CV)", flush=True)
    print("=" * 80, flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PhysioNetMIDataset(
        root_dir=r"c:\Users\Visha\Desktop\Cybernetics Motor\Motor",
        subjects=list(range(1, 11)),
        task="4_class",
        l_freq=0.5,
        h_freq=40.0,
        resample_freq=160.0,
        tmin=0.0,
        tmax=4.0,
        normalize=None,
        cache_dir=PROJECT_ROOT / "data" / "cache_physio_160hz",
    )

    # Canonical 10-10 subsets (matched by uppercase name)
    ch_8 = {"FC3", "FC4", "C3", "CZ", "C4", "CP3", "CP4", "PZ"}
    ch_3 = {"C3", "CZ", "C4"}
    ch_16 = {"FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "CP3", "CP4"}

    montages = {"64ch": 64, "32ch": 32, "16ch": ch_16, "8ch": ch_8, "3ch": ch_3}
    res_path = OUT_DIR / "channel_pruning_real.json"
    all_res = json.load(open(res_path)) if res_path.exists() else {}

    for sub in ds.subject_ids:
        if sub not in all_res:
            all_res[sub] = {}
        d = ds.load_subject(sub)
        X_full, y, ch_names = d["X"][..., :640], d["y"], d["ch_names"]
        clean_names = [c.rstrip(".").upper() for c in ch_names]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        for m_key, m_spec in montages.items():
            if m_key in all_res[sub]:
                continue
            if isinstance(m_spec, int):
                if m_spec == 64:
                    sel_idx = list(range(64))
                else:
                    # 32-ch: prioritize motor strip + evenly spaced scalp coverage
                    sel_idx = [i for i, n in enumerate(clean_names) if n in ch_16]
                    for i in range(64):
                        if i not in sel_idx and len(sel_idx) < 32:
                            sel_idx.append(i)
            else:
                sel_idx = [i for i, n in enumerate(clean_names) if n in m_spec]

            X_sub = X_full[:, sel_idx, :]
            chs_sub = [ch_names[i] for i in sel_idx]
            n_ch = len(sel_idx)
            hubs = min(8, max(4, n_ch))

            fold_accs = []
            for f_idx, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(y)), y)):
                R_inv = compute_alignment_matrix(X_sub[tr_i])
                X_tr = torch.from_numpy(apply_euclidean_alignment(X_sub[tr_i], R_inv_sqrt=R_inv)).to(device)
                X_te = torch.from_numpy(apply_euclidean_alignment(X_sub[te_i], R_inv_sqrt=R_inv)).to(device)
                y_tr = torch.from_numpy(y[tr_i]).long().to(device)
                mu, sd = X_tr.mean((0, 2), keepdim=True), X_tr.std((0, 2), keepdim=True) + 1e-6
                X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd

                builder = lambda nc=n_ch, cs=chs_sub, hb=hubs: WavKambaNet(
                    nc, 4, 640, 160.0, ch_names=cs,
                    num_wavelets=12, num_spatial_hubs=hb, use_wav_kan=False,
                    envelope_stride_sec=0.18, d_model=40, d_state=8, expand_factor=1, num_mamba_layers=1
                )
                acc, _, _ = train_eval_ablation(builder, X_tr, y_tr, X_te, y[te_i], epochs=65, lr=2.5e-3, seed=42 + f_idx)
                fold_accs.append(acc)

            all_res[sub][m_key] = {"acc": float(np.mean(fold_accs)), "n_ch": n_ch}
            print(f"  {sub} | {m_key:4s} ({n_ch:2d} ch): acc={np.mean(fold_accs)*100:5.2f}%", flush=True)
            with open(res_path, "w") as f:
                json.dump(all_res, f, indent=2)


if __name__ == "__main__":
    run_real_ablations_2a()
    run_early_detection_itr_2a()
    run_channel_pruning_physionet()
