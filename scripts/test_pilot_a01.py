"""Fast GPU-resident training/eval loop (zero CPU DataLoader overhead per epoch)."""
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\Visha\Desktop\Cybernetics Motor\Paper 1 repository")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn

from src.data.bci_iv_loader import BCIIVDataset
from src.data.alignment import apply_euclidean_alignment
from src.models.wav_kambanet import WavKambaNet
from src.models.baselines import get_baseline_model


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment_batch(bx: torch.Tensor) -> torch.Tensor:
    scale = 1.0 + 0.1 * (torch.rand(bx.shape[0], 1, 1, device=bx.device) * 2 - 1)
    bx = bx * scale
    if torch.rand(1).item() < 0.5:
        shift = int(torch.randint(-8, 9, (1,)).item())
        if shift != 0:
            bx = torch.roll(bx, shifts=shift, dims=-1)
    if torch.rand(1).item() < 0.5:
        std = bx.std(dim=-1, keepdim=True).clamp(min=1e-6)
        bx = bx + 0.05 * std * torch.randn_like(bx)
    return bx


def fast_gpu_train_eval(
    model_builder, X_train, y_train, X_test, y_test,
    epochs=120, batch_size=32, lr=1.5e-3, weight_decay=1e-2, seed=42, is_wavkamba=False
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mu = X_train.mean(axis=(0, 2), keepdims=True)
    sd = X_train.std(axis=(0, 2), keepdims=True) + 1e-6
    X_tr = torch.from_numpy(((X_train - mu) / sd).astype(np.float32)).to(device)
    y_tr = torch.from_numpy(y_train).long().to(device)
    X_te = torch.from_numpy(((X_test - mu) / sd).astype(np.float32)).to(device)

    N = len(X_tr)
    model = model_builder().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            bx, by = augment_batch(X_tr[idx]), y_tr[idx]
            opt.zero_grad()
            out = model(bx)
            loss = crit(out, by)
            if is_wavkamba:
                loss = loss + 0.01 * model.dirichlet_smoothness_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        preds = [model(X_te[i : i + 64]).argmax(dim=-1).cpu().numpy() for i in range(0, len(X_te), 64)]
    y_pred = np.concatenate(preds, axis=0)
    return float(np.mean(y_pred == y_test)), y_pred


def main():
    loader = BCIIVDataset("2a", cache_dir=PROJECT_ROOT / "data" / "cache_v2")
    d = loader.load_subject(1)
    X, y = d["X"][..., :1000], d["y"]
    X_tr, y_tr = apply_euclidean_alignment(X[d["train_mask"]]), y[d["train_mask"]]
    X_te, y_te = apply_euclidean_alignment(X[d["test_mask"]]), y[d["test_mask"]]
    print(f"A01 GPU-resident test: train={X_tr.shape}, test={X_te.shape}", flush=True)

    for mname in ["wavkambanet", "eegnet", "shallow_convnet", "atcnet", "eegconformer", "conv_bimamba"]:
        t0 = time.time()
        if mname == "wavkambanet":
            b = lambda: WavKambaNet(
                22, 4, 1000, 250.0,
                electrode_positions=d["electrode_positions"],
                ch_names=d["ch_names"],
                num_wavelets=12, num_spatial_hubs=12, d_model=48, num_mamba_layers=2,
            )
            acc, _ = fast_gpu_train_eval(b, X_tr, y_tr, X_te, y_te, epochs=120, lr=1.5e-3, is_wavkamba=True)
        else:
            b = lambda mn=mname: get_baseline_model(mn, 22, 1000, 4, sfreq=250.0)
            acc, _ = fast_gpu_train_eval(b, X_tr, y_tr, X_te, y_te, epochs=120, lr=1e-3, is_wavkamba=False)
        torch.cuda.synchronize()
        print(f"  {mname:16s}: acc={acc*100:5.2f}%, dt={time.time()-t0:4.1f}s", flush=True)


if __name__ == "__main__":
    main()
