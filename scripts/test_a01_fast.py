import gc, sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
sys.path.insert(0, str(Path(r"c:\Users\Visha\Desktop\Cybernetics Motor\Paper 1 repository")))

import numpy as np
import torch
import torch.nn as nn
from src.data.bci_iv_loader import BCIIVDataset
from src.data.alignment import apply_euclidean_alignment
from src.data.augmentations import segmentation_and_reconstruction
from src.models.wav_kambanet import WavKambaNet
from src.models.baselines import get_baseline_model


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_model(name, builder, X_tr_t, y_tr_t, X_te_t, y_te, epochs=120, lr=1.5e-3, is_wavkamba=False):
    set_seed(42)
    device = X_tr_t.device
    m = builder().to(device)
    p_cnt = sum(p.numel() for p in m.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.time()
    for _ in range(epochs):
        m.train()
        X_aug = segmentation_and_reconstruction(X_tr_t, y_tr_t, n_segments=8, p=0.6)
        perm = torch.randperm(len(X_aug), device=device)
        for i in range(0, len(X_aug), 32):
            idx = perm[i : i + 32]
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
        preds = [m(X_te_t[j : j + 32]).argmax(-1).cpu().numpy() for j in range(0, len(X_te_t), 32)]
        pred = np.concatenate(preds, axis=0)
    acc = (pred == y_te).mean() * 100
    print(f"{name:16s} | params={p_cnt:7,d} | acc={acc:5.2f}% | time={time.time()-t0:5.1f}s", flush=True)
    del m, opt, sched
    torch.cuda.empty_cache()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = BCIIVDataset("2a", cache_dir=Path("data/cache_v2"))
    d = loader.load_subject(1)
    X, y = d["X"][..., :1000], d["y"]
    tr_m, te_m = d["train_mask"], d["test_mask"]
    pos, chs = d["electrode_positions"], d["ch_names"]

    X_tr = torch.from_numpy(apply_euclidean_alignment(X[tr_m])).to(device)
    X_te = torch.from_numpy(apply_euclidean_alignment(X[te_m])).to(device)
    y_tr = torch.from_numpy(y[tr_m]).long().to(device)
    y_te = y[te_m].copy()

    del d, X, y, loader
    gc.collect()

    mu = X_tr.mean(dim=(0, 2), keepdim=True)
    sd = X_tr.std(dim=(0, 2), keepdim=True) + 1e-6
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd
    print(f"A01 Low-RAM Benchmark: train={tuple(X_tr.shape)}, test={tuple(X_te.shape)}", flush=True)

    run_model(
        "WavKambaNet",
        lambda: WavKambaNet(22, 4, 1000, 250.0, electrode_positions=pos, ch_names=chs),
        X_tr, y_tr, X_te, y_te, epochs=120, lr=2e-3, is_wavkamba=True,
    )
    for mname, lr in [("eegnet", 1.5e-3), ("shallow_convnet", 1.5e-3), ("atcnet", 1.5e-3), ("conv_bimamba", 2e-3)]:
        run_model(
            mname,
            lambda mn=mname: get_baseline_model(mn, 22, 1000, 4, sfreq=250.0),
            X_tr, y_tr, X_te, y_te, epochs=120, lr=lr, is_wavkamba=False,
        )


if __name__ == "__main__":
    main()
