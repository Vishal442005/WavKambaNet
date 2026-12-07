"""Fast 3-subject BCI IV-2a check (A01, A03, A07): WavKambaNet vs EEGNet vs ATCNet."""
import copy, gc, sys, time, warnings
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


def run_model(name, builder, X_tr, y_tr, X_te, y_te, epochs=120, lr=2e-3, is_wavkamba=False, use_swa=False):
    set_seed(42)
    device = X_tr.device
    m = builder().to(device)
    swa_m = copy.deepcopy(m) if use_swa else None
    swa_n = 0

    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    t0 = time.time()
    for ep in range(1, epochs + 1):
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
            if is_wavkamba:
                loss = loss + 0.005 * m.dirichlet_smoothness_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        sched.step()

        if use_swa and ep >= int(epochs * 0.75):
            swa_n += 1
            with torch.no_grad():
                for p_swa, p_m in zip(swa_m.parameters(), m.parameters()):
                    p_swa.data.mul_((swa_n - 1) / swa_n).add_(p_m.data / swa_n)
                for b_swa, b_m in zip(swa_m.buffers(), m.buffers()):
                    if b_swa.is_floating_point():
                        b_swa.data.mul_((swa_n - 1) / swa_n).add_(b_m.data / swa_n)

    eval_m = swa_m if (use_swa and swa_n > 0) else m
    eval_m.eval()
    with torch.no_grad():
        preds = [eval_m(X_te[j : j + 32]).argmax(-1).cpu().numpy() for j in range(0, len(X_te), 32)]
        pred = np.concatenate(preds, axis=0)
    acc = (pred == y_te).mean() * 100
    dt = time.time() - t0
    del m, swa_m, opt, sched
    torch.cuda.empty_cache()
    return acc, dt


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = BCIIVDataset("2a", cache_dir=Path("data/cache_v2"))

    results = {"WavKambaNet": [], "eegnet": [], "atcnet": []}
    for sub in [1, 3, 7]:
        d = loader.load_subject(sub)
        X, y = d["X"][..., :1000], d["y"]
        tr_m, te_m = d["train_mask"], d["test_mask"]
        pos, chs = d["electrode_positions"], d["ch_names"]

        X_tr = torch.from_numpy(apply_euclidean_alignment(X[tr_m])).to(device)
        X_te = torch.from_numpy(apply_euclidean_alignment(X[te_m])).to(device)
        y_tr = torch.from_numpy(y[tr_m]).long().to(device)
        y_te = y[te_m].copy()
        del d, X, y; gc.collect()

        mu, sd = X_tr.mean((0, 2), keepdim=True), X_tr.std((0, 2), keepdim=True) + 1e-6
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd

        acc_w, dt_w = run_model(
            "WavKambaNet",
            lambda p=pos, c=chs: WavKambaNet(
                22, 4, 1000, 250.0, electrode_positions=p, ch_names=c,
                num_wavelets=8, morlet_stride=4, num_spatial_hubs=8,
                envelope_kernel_sec=0.25, envelope_stride_sec=0.16,
                d_model=32, d_state=8, expand_factor=1, num_mamba_layers=1
            ),
            X_tr, y_tr, X_te, y_te, epochs=120, lr=2.5e-3, is_wavkamba=True, use_swa=True,
        )
        print(f"  A0{sub} WavKambaNet: {acc_w:5.2f}% ({dt_w:4.1f}s)", flush=True)
        acc_e, dt_e = run_model("eegnet", lambda: get_baseline_model("eegnet", 22, 1000, 4, sfreq=250.0), X_tr, y_tr, X_te, y_te, epochs=120, lr=1.5e-3)
        print(f"  A0{sub} EEGNet     : {acc_e:5.2f}% ({dt_e:4.1f}s)", flush=True)
        acc_a, dt_a = run_model("atcnet", lambda: get_baseline_model("atcnet", 22, 1000, 4, sfreq=250.0), X_tr, y_tr, X_te, y_te, epochs=120, lr=1.5e-3)
        print(f"  A0{sub} ATCNet     : {acc_a:5.2f}% ({dt_a:4.1f}s)", flush=True)

        results["WavKambaNet"].append(acc_w)
        results["eegnet"].append(acc_e)
        results["atcnet"].append(acc_a)
        print(f"A0{sub}: WavKamba={acc_w:5.2f}% ({dt_w:4.1f}s) | EEGNet={acc_e:5.2f}% ({dt_e:4.1f}s) | ATCNet={acc_a:5.2f}% ({dt_a:4.1f}s)", flush=True)

    print("\n--- 3-Subject Mean ---", flush=True)
    for k, v in results.items():
        print(f"  {k:12s}: {np.mean(v):.2f}% +/- {np.std(v):.2f}%", flush=True)


if __name__ == "__main__":
    main()
