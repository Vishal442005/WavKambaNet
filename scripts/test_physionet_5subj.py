"""Fast 5-subject PhysioNet 4-class pilot (S001-S005, 5-fold CV): WavKambaNet vs EEGNet vs ATCNet."""
import gc, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(r"c:\Users\Visha\Desktop\Cybernetics Motor\Paper 1 repository")))

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold

from src.data.physionet_loader import PhysioNetMIDataset
from src.data.alignment import compute_alignment_matrix, apply_euclidean_alignment
from src.data.augmentations import segmentation_and_reconstruction
from src.models.wav_kambanet import WavKambaNet
from src.models.baselines import get_baseline_model


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_fold(builder, X_tr, y_tr, X_te, y_te, epochs=70, batch_size=24, lr=2.5e-3, seed=42, is_wavkamba=False):
    set_seed(seed)
    device = X_tr.device
    m = builder().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    for _ in range(epochs):
        m.train()
        X_aug = segmentation_and_reconstruction(X_tr, y_tr, n_segments=8, p=0.6)
        perm = torch.randperm(len(X_aug), device=device)
        for i in range(0, len(X_aug), batch_size):
            idx = perm[i : i + batch_size]
            bx, by = X_aug[idx], y_tr[idx]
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
        pred = m(X_te).argmax(-1).cpu().numpy()
    acc = (pred == y_te).mean() * 100
    del m, opt, sched
    torch.cuda.empty_cache()
    return acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PhysioNetMIDataset(
        root_dir=r"c:\Users\Visha\Desktop\Cybernetics Motor\Motor",
        subjects=[1, 2, 3, 4, 5],
        task="4_class",
        l_freq=0.5,
        h_freq=40.0,
        resample_freq=160.0,
        tmin=0.0,
        tmax=4.0,
        normalize=None,
        cache_dir=Path("data/cache_physio_160hz"),
    )

    scores = {"WavKambaNet": [], "eegnet": [], "atcnet": []}
    for sub in ds.subject_ids:
        d = ds.load_subject(sub)
        X, y = d["X"][..., :640], d["y"]
        chs = d["ch_names"]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        sub_f = {"WavKambaNet": [], "eegnet": [], "atcnet": []}
        t0 = time.time()
        for f_idx, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(y)), y)):
            X_tr_np, y_tr_np = X[tr_i], y[tr_i]
            X_te_np, y_te_np = X[te_i], y[te_i]
            # Strict train-only EA (zero leakage)
            R_inv = compute_alignment_matrix(X_tr_np)
            X_tr_ea = torch.from_numpy(apply_euclidean_alignment(X_tr_np, R_inv_sqrt=R_inv)).to(device)
            X_te_ea = torch.from_numpy(apply_euclidean_alignment(X_te_np, R_inv_sqrt=R_inv)).to(device)
            y_tr_t = torch.from_numpy(y_tr_np).long().to(device)

            mu, sd = X_tr_ea.mean((0, 2), keepdim=True), X_tr_ea.std((0, 2), keepdim=True) + 1e-6
            X_tr_ea = (X_tr_ea - mu) / sd
            X_te_ea = (X_te_ea - mu) / sd

            acc_w = run_fold(
                lambda c=chs: WavKambaNet(
                    64, 4, 640, 160.0, ch_names=c,
                    num_wavelets=10, num_spatial_hubs=8,
                    envelope_stride_sec=0.18,
                    d_model=40, d_state=8, expand_factor=1, num_mamba_layers=1
                ),
                X_tr_ea, y_tr_t, X_te_ea, y_te_np, epochs=70, lr=2.5e-3, seed=42 + f_idx, is_wavkamba=True
            )
            acc_e = run_fold(lambda: get_baseline_model("eegnet", 64, 640, 4, sfreq=160.0), X_tr_ea, y_tr_t, X_te_ea, y_te_np, epochs=70, lr=1.5e-3, seed=42 + f_idx)
            acc_a = run_fold(lambda: get_baseline_model("atcnet", 64, 640, 4, sfreq=160.0), X_tr_ea, y_tr_t, X_te_ea, y_te_np, epochs=70, lr=1.5e-3, seed=42 + f_idx)
            sub_f["WavKambaNet"].append(acc_w)
            sub_f["eegnet"].append(acc_e)
            sub_f["atcnet"].append(acc_a)

        dt = time.time() - t0
        for k in scores:
            scores[k].append(float(np.mean(sub_f[k])))
        print(f"{sub} ({dt:4.1f}s): WavKamba={scores['WavKambaNet'][-1]:5.2f}% | EEGNet={scores['eegnet'][-1]:5.2f}% | ATCNet={scores['atcnet'][-1]:5.2f}%", flush=True)
        del d, X, y; gc.collect()

    print("\n--- PhysioNet S001-S005 (4-class) Mean ---", flush=True)
    for k, v in scores.items():
        print(f"  {k:12s}: {np.mean(v):.2f}% +/- {np.std(v):.2f}%", flush=True)


if __name__ == "__main__":
    main()
