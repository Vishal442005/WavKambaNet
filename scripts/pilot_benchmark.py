"""
Fast GPU Pilot Benchmark: Wav-KambaNet v2 vs Canonical Baselines
Tests real training/evaluation on:
1. BCI Competition IV-2a (all 9 subjects, 4 classes, Session 0train -> 1test)
2. PhysioNet EEGMMIDB (S001-S010, 4 classes, 5-fold within-subject CV)
"""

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
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold

from src.data.bci_iv_loader import BCIIVDataset
from src.data.physionet_loader import PhysioNetMIDataset
from src.data.alignment import compute_alignment_matrix, apply_euclidean_alignment
from src.models.wav_kambanet import WavKambaNet
from src.models.baselines import get_baseline_model


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment_batch(bx: torch.Tensor, by: torch.Tensor) -> torch.Tensor:
    """Identical light domain augmentation applied fairly to ALL models during training."""
    # Mild amplitude scaling
    scale = 1.0 + 0.1 * (torch.rand(bx.shape[0], 1, 1, device=bx.device) * 2 - 1)
    bx = bx * scale
    # Small random circular time shift (+/- 8 samples)
    if torch.rand(1).item() < 0.5:
        shift = int(torch.randint(-8, 9, (1,)).item())
        if shift != 0:
            bx = torch.roll(bx, shifts=shift, dims=-1)
    # Mild additive noise (~25 dB)
    if torch.rand(1).item() < 0.5:
        std = bx.std(dim=-1, keepdim=True).clamp(min=1e-6)
        bx = bx + 0.05 * std * torch.randn_like(bx)
    return bx


def train_eval_single_split(
    model_builder,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    is_wavkamba: bool = False,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Channel-wise z-score fitted STRICTLY on X_train
    mu = X_train.mean(axis=(0, 2), keepdims=True)
    sd = X_train.std(axis=(0, 2), keepdims=True) + 1e-6
    X_tr = ((X_train - mu) / sd).astype(np.float32)
    X_te = ((X_test - mu) / sd).astype(np.float32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = model_builder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    X_te_t = torch.from_numpy(X_te).to(device)

    for ep in range(epochs):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            bx = augment_batch(bx, by)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            if is_wavkamba:
                loss = loss + 0.01 * model.dirichlet_smoothness_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, len(X_te_t), 64):
            preds.append(model(X_te_t[i : i + 64]).argmax(dim=-1).cpu().numpy())
        y_pred = np.concatenate(preds, axis=0)
    acc = float(np.mean(y_pred == y_test))
    return acc, y_pred


def run_pilot_2a():
    print("\n" + "=" * 75, flush=True)
    print("PILOT 1: BCI Competition IV-2a (BNCI2014_001, 9 subjects, 4-class)", flush=True)
    print("=" * 75, flush=True)
    loader = BCIIVDataset(
        dataset_name="2a",
        fmin=0.5,
        fmax=40.0,
        tmin=0.0,
        tmax=4.0,
        resample=250.0,
        cache_dir=PROJECT_ROOT / "data" / "cache_v2",
    )
    models = ["eegnet", "shallow_convnet", "fbcnet", "eegconformer", "atcnet", "wavkambanet"]
    scores = {m: [] for m in models}
    t0 = time.time()

    for sub in loader.subject_ids:
        d = loader.load_subject(sub)
        X, y = d["X"][..., :1000], d["y"]
        tr_m, te_m = d["train_mask"], d["test_mask"]
        X_tr, y_tr = X[tr_m], y[tr_m]
        X_te, y_te = X[te_m], y[te_m]

        # Unsupervised session-wise Euclidean Alignment (zero label leakage)
        X_tr_ea = apply_euclidean_alignment(X_tr)
        X_te_ea = apply_euclidean_alignment(X_te)

        row_str = f"A{sub:02d}: "
        for mname in models:
            if mname == "wavkambanet":
                builder = lambda: WavKambaNet(
                    num_channels=22,
                    num_classes=4,
                    timepoints=1000,
                    sampling_rate=250.0,
                    electrode_positions=d["electrode_positions"],
                    ch_names=d["ch_names"],
                    num_wavelets=12,
                    num_spatial_hubs=12,
                    d_model=48,
                    num_mamba_layers=2,
                )
                acc, _ = train_eval_single_split(
                    builder, X_tr_ea, y_tr, X_te_ea, y_te,
                    epochs=120, batch_size=32, lr=1.5e-3, weight_decay=1e-2, seed=42, is_wavkamba=True
                )
            else:
                builder = lambda mn=mname: get_baseline_model(mn, 22, 1000, 4, sfreq=250.0)
                acc, _ = train_eval_single_split(
                    builder, X_tr_ea, y_tr, X_te_ea, y_te,
                    epochs=120, batch_size=32, lr=1e-3, weight_decay=1e-2, seed=42, is_wavkamba=False
                )
            scores[mname].append(acc * 100.0)
            row_str += f"{mname[:6]}={acc*100:5.1f}% | "
        print(row_str, flush=True)

    print(f"\n--- BCI IV-2a Summary ({time.time()-t0:.1f}s) ---", flush=True)
    for mname in models:
        arr = np.array(scores[mname])
        print(f"  {mname:16s}: {arr.mean():.2f}% +/- {arr.std():.2f}%", flush=True)


def run_pilot_physionet():
    print("\n" + "=" * 75, flush=True)
    print("PILOT 2: PhysioNet EEGMMIDB S001-S010 (4-class, 5-fold CV)", flush=True)
    print("=" * 75, flush=True)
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
    models = ["eegnet", "shallow_convnet", "atcnet", "wavkambanet"]
    scores = {m: [] for m in models}
    t0 = time.time()

    for sub in ds.subject_ids:
        d = ds.load_subject(sub)
        X, y = d["X"][..., :640], d["y"]
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        sub_fold_scores = {m: [] for m in models}

        for fold_idx, (tr_i, te_i) in enumerate(skf.split(np.zeros(len(y)), y)):
            X_tr, y_tr = X[tr_i], y[tr_i]
            X_te, y_te = X[te_i], y[te_i]
            # Strict train-only Euclidean alignment matrix (zero leakage)
            R_inv = compute_alignment_matrix(X_tr)
            X_tr_ea = apply_euclidean_alignment(X_tr, R_inv_sqrt=R_inv)
            X_te_ea = apply_euclidean_alignment(X_te, R_inv_sqrt=R_inv)

            for mname in models:
                if mname == "wavkambanet":
                    builder = lambda: WavKambaNet(
                        num_channels=64,
                        num_classes=4,
                        timepoints=640,
                        sampling_rate=160.0,
                        ch_names=d["ch_names"],
                        num_wavelets=12,
                        num_spatial_hubs=12,
                        d_model=48,
                        num_mamba_layers=2,
                        classifier_dropout=0.4,
                    )
                    acc, _ = train_eval_single_split(
                        builder, X_tr_ea, y_tr, X_te_ea, y_te,
                        epochs=100, batch_size=16, lr=1.5e-3, weight_decay=2e-2, seed=42 + fold_idx, is_wavkamba=True
                    )
                else:
                    builder = lambda mn=mname: get_baseline_model(mn, 64, 640, 4, sfreq=160.0)
                    acc, _ = train_eval_single_split(
                        builder, X_tr_ea, y_tr, X_te_ea, y_te,
                        epochs=100, batch_size=16, lr=1e-3, weight_decay=1e-2, seed=42 + fold_idx, is_wavkamba=False
                    )
                sub_fold_scores[mname].append(acc * 100.0)

        row_str = f"{sub}: "
        for mname in models:
            m_mean = float(np.mean(sub_fold_scores[mname]))
            scores[mname].append(m_mean)
            row_str += f"{mname[:6]}={m_mean:5.1f}% | "
        print(row_str, flush=True)

    print(f"\n--- PhysioNet S001-S010 4-Class Summary ({time.time()-t0:.1f}s) ---", flush=True)
    for mname in models:
        arr = np.array(scores[mname])
        print(f"  {mname:16s}: {arr.mean():.2f}% +/- {arr.std():.2f}%", flush=True)


if __name__ == "__main__":
    run_pilot_2a()
    run_pilot_physionet()
