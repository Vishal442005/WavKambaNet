"""
Full Real Benchmark Runner: BCI Competition IV-2a (4-class) & IV-2b (2-class)
=============================================================================
Evaluates Wav-KambaNet against canonical baselines (EEGNet, ShallowFBCSPNet,
Deep4Net, FBCNet, EEGConformer, ATCNet, ConvBiMamba) on identical Session splits
with zero label leakage, saving:
- Per-subject accuracy, kappa, F1-macro, latency (ms/trial), param counts
- Full raw predictions (y_true, y_pred) for exact confusion matrix verification
- Trained Wav-KambaNet checkpoints for neurophysiological XAI extraction
- Incremental JSON/NPZ checkpointing (100% crash-resumable)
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

from src.data.bci_iv_loader import BCIIVDataset
from src.data.alignment import apply_euclidean_alignment
from src.data.augmentations import segmentation_and_reconstruction
from src.models.wav_kambanet import WavKambaNet
from src.models.baselines import get_baseline_model

OUT_DIR = PROJECT_ROOT / "results" / "real_experiments"
CKPT_DIR = OUT_DIR / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_and_eval(
    model_builder,
    X_tr_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    X_te_t: torch.Tensor,
    y_te_np: np.ndarray,
    epochs: int = 120,
    batch_size: int = 32,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    seed: int = 42,
    is_wavkamba: bool = False,
    save_ckpt_path: Path = None,
):
    set_seed(seed)
    device = X_tr_t.device
    m = model_builder().to(device)
    p_cnt = sum(p.numel() for p in m.parameters() if p.requires_grad)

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

    t0 = time.time()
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

    train_time = time.time() - t0

    m.eval()
    # Measure pure single-trial / batch inference latency cleanly
    with torch.no_grad():
        _ = m(X_te_t[:1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf0 = time.time()
        for _ in range(20):
            _ = m(X_te_t[:1])
        if device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.time() - t_inf0) / 20.0 * 1000.0

        logits_list = [m(X_te_t[j : j + 32]).cpu() for j in range(0, len(X_te_t), 32)]
        logits = torch.cat(logits_list, dim=0)
        y_pred = logits.argmax(dim=-1).numpy()

    if save_ckpt_path is not None:
        torch.save(m.state_dict(), save_ckpt_path)

    acc = float(np.mean(y_pred == y_te_np))
    kappa = float(cohen_kappa_score(y_te_np, y_pred))
    f1 = float(f1_score(y_te_np, y_pred, average="macro"))

    del m, opt, sched
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "acc": acc,
        "kappa": kappa,
        "f1_macro": f1,
        "params": int(p_cnt),
        "train_sec": round(train_time, 2),
        "latency_ms": round(latency_ms, 3),
        "y_true": y_te_np,
        "y_pred": y_pred,
    }


def run_dataset(dataset_key: str, models_list):
    print("\n" + "=" * 80, flush=True)
    print(f"RUNNING FULL BENCHMARK: BCI Competition IV-{dataset_key}", flush=True)
    print("=" * 80, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = BCIIVDataset(dataset_key, cache_dir=PROJECT_ROOT / "data" / "cache_v2")
    n_ch = len(loader.ch_names)
    n_cls = loader.n_classes

    res_json_path = OUT_DIR / f"bci_{dataset_key}_results.json"
    preds_npz_path = OUT_DIR / f"bci_{dataset_key}_predictions.npz"

    if res_json_path.exists():
        with open(res_json_path, "r") as f:
            all_res = json.load(f)
    else:
        all_res = {}

    if preds_npz_path.exists():
        npz_data = dict(np.load(preds_npz_path))
    else:
        npz_data = {}

    for sub in loader.subject_ids:
        sub_key = f"{'A' if dataset_key=='2a' else 'B'}{sub:02d}"
        if sub_key not in all_res:
            all_res[sub_key] = {}

        # Skip loading if all models already completed for this subject
        if all(m in all_res[sub_key] for m in models_list):
            print(f"[{sub_key}] Already cached — skipping.", flush=True)
            continue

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

        for mname in models_list:
            if mname in all_res[sub_key]:
                continue

            if mname == "wavkambanet":
                hubs = 8 if n_ch >= 8 else 6
                builder = lambda p=pos, c=chs, h=hubs: WavKambaNet(
                    num_channels=n_ch,
                    num_classes=n_cls,
                    timepoints=1000,
                    sampling_rate=250.0,
                    electrode_positions=p,
                    ch_names=c,
                    num_wavelets=10,
                    num_spatial_hubs=h,
                    d_model=40,
                    d_state=8,
                    expand_factor=1,
                    num_mamba_layers=1,
                )
                ckpt_p = CKPT_DIR / f"bci_{dataset_key}_{sub_key}_wavkambanet.pt"
                res = train_and_eval(
                    builder, X_tr, y_tr, X_te, y_te,
                    epochs=80, batch_size=32, lr=3.0e-3,
                    is_wavkamba=True, save_ckpt_path=ckpt_p
                )
            else:
                builder = lambda mn=mname: get_baseline_model(mn, n_ch, 1000, n_cls, sfreq=250.0)
                lr = 2.0e-3 if mname == "conv_bimamba" else 1.5e-3
                bs = 16 if mname == "eegconformer" else 32
                res = train_and_eval(
                    builder, X_tr, y_tr, X_te, y_te,
                    epochs=80, batch_size=bs, lr=lr,
                    is_wavkamba=False, save_ckpt_path=None
                )

            npz_data[f"{sub_key}_{mname}_y_true"] = res.pop("y_true")
            npz_data[f"{sub_key}_{mname}_y_pred"] = res.pop("y_pred")
            all_res[sub_key][mname] = res

            print(
                f"  {sub_key} | {mname:16s} | acc={res['acc']*100:5.2f}% | "
                f"kappa={res['kappa']:.3f} | {res['train_sec']:5.1f}s | {res['latency_ms']:.2f}ms",
                flush=True,
            )

            with open(res_json_path, "w") as f:
                json.dump(all_res, f, indent=2)
            np.savez_compressed(preds_npz_path, **npz_data)

    print(f"\n--- Summary BCI IV-{dataset_key} ---", flush=True)
    for mname in models_list:
        accs = [all_res[s][mname]["acc"] * 100 for s in sorted(all_res.keys()) if mname in all_res[s]]
        kaps = [all_res[s][mname]["kappa"] for s in sorted(all_res.keys()) if mname in all_res[s]]
        print(f"  {mname:16s}: {np.mean(accs):5.2f}% +/- {np.std(accs):4.2f}% | kappa={np.mean(kaps):.3f}", flush=True)


if __name__ == "__main__":
    models_2a = ["wavkambanet", "eegnet", "shallow_convnet", "deep_convnet", "fbcnet", "eegconformer", "atcnet", "conv_bimamba"]
    run_dataset("2a", models_2a)
    models_2b = ["wavkambanet", "eegnet", "shallow_convnet", "deep_convnet", "eegconformer", "atcnet", "conv_bimamba"]
    run_dataset("2b", models_2b)
