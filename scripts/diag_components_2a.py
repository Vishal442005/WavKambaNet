"""Targeted 4-subject ablation diagnostic on BCI IV-2a (A02, A04, A06, A07)."""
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


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def eval_variant(builder, X_tr, y_tr, X_te, y_te, epochs=100, lr=2.5e-3, use_dir=True):
    set_seed(42)
    device = X_tr.device
    m = builder().to(device)
    # Zero weight decay on physical wavelet frequency/sigma and graph alpha parameters!
    decay_p, nodecay_p = [], []
    for n, p in m.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ["freq_logits", "sigma_logits", "alpha", "bias", "bn", "norm"]):
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW([
        {"params": decay_p, "weight_decay": 1.5e-2},
        {"params": nodecay_p, "weight_decay": 0.0},
    ], lr=lr)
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
            if use_dir:
                loss = loss + 0.005 * m.dirichlet_smoothness_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()

    m.eval()
    with torch.no_grad():
        preds = [m(X_te[j : j + 32]).argmax(dim=-1).cpu().numpy() for j in range(0, len(X_te), 32)]
        yp = np.concatenate(preds)
    acc = float(np.mean(yp == y_te)) * 100.0
    del m, opt, sched
    torch.cuda.empty_cache()
    return acc


def main():
    device = torch.device("cuda")
    loader = BCIIVDataset("2a", cache_dir=Path("data/cache_v2"))
    variants = {
        "C1_ConvBiMamba":     dict(use_morlet_bank=False, use_spatial_graph=False, use_wav_kan=False, use_mamba=True),
        "C2_Morlet_Lin_Mamba":dict(use_morlet_bank=True,  use_spatial_graph=False, use_wav_kan=False, use_mamba=True),
        "C3_Morlet_Graph_Lin":dict(use_morlet_bank=True,  use_spatial_graph=True,  use_wav_kan=False, use_mamba=True),
        "C4_Morlet_Graph_KAN":dict(use_morlet_bank=True,  use_spatial_graph=True,  use_wav_kan=True,  use_mamba=True, kan_num_wavelets=3),
    }
    res = {k: [] for k in variants}
    for sub in [2, 4, 6, 7]:
        d = loader.load_subject(sub)
        X, y = d["X"][..., :1000], d["y"]
        pos, chs = d["electrode_positions"], d["ch_names"]
        X_tr = torch.from_numpy(apply_euclidean_alignment(X[d["train_mask"]])).to(device)
        X_te = torch.from_numpy(apply_euclidean_alignment(X[d["test_mask"]])).to(device)
        y_tr = torch.from_numpy(y[d["train_mask"]]).long().to(device)
        y_te = y[d["test_mask"]].copy()
        del d, X, y; gc.collect()
        mu, sd = X_tr.mean((0, 2), keepdim=True), X_tr.std((0, 2), keepdim=True) + 1e-6
        X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd

        line = f"A0{sub}: "
        for vname, kw in variants.items():
            b = lambda p=pos, c=chs, k=kw: WavKambaNet(
                22, 4, 1000, 250.0, electrode_positions=p, ch_names=c,
                num_wavelets=10, num_spatial_hubs=8, d_model=40, d_state=8, expand_factor=1, num_mamba_layers=1,
                **k
            )
            acc = eval_variant(b, X_tr, y_tr, X_te, y_te, epochs=100, lr=2.5e-3, use_dir=kw["use_spatial_graph"])
            res[vname].append(acc)
            line += f"{vname[:10]}={acc:5.2f}% | "
        print(line, flush=True)

    print("\n--- 4-Subject Diagnostic Mean (A02, A04, A06, A07) ---", flush=True)
    for k, v in res.items():
        print(f"  {k:22s}: {np.mean(v):.2f}% +/- {np.std(v):.2f}%", flush=True)


if __name__ == "__main__":
    main()
