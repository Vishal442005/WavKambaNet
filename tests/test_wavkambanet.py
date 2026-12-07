"""Unit and consistency tests for Wav-KambaNet v2.2."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.wav_kambanet import WavKambaNet


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_wavkambanet_forward_backward_22ch():
    model = WavKambaNet(
        num_channels=22,
        num_classes=4,
        timepoints=1001,
        sampling_rate=250.0,
        use_wav_kan=False,
    )
    x = torch.randn(4, 22, 1001)
    logits = model(x)
    assert logits.shape == (4, 4)
    loss = logits.sum()
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(np.isfinite(g) for g in grad_norms)


def test_wavkambanet_forward_64ch():
    model = WavKambaNet(
        num_channels=64,
        num_classes=4,
        timepoints=640,
        sampling_rate=160.0,
        use_wav_kan=False,
    )
    x = torch.randn(2, 64, 640)
    logits = model(x)
    assert logits.shape == (2, 4)


def test_morlet_zero_dc_and_frequency_response():
    model = WavKambaNet(
        num_channels=22,
        num_classes=4,
        timepoints=1001,
        sampling_rate=250.0,
        use_wav_kan=False,
    )
    freqs, H_norm, freqs_hz, sigmas_sec = model.temporal_bank.get_frequency_response()
    assert freqs.shape == H_norm.shape[1:]
    assert H_norm.shape[0] == 12
    assert freqs_hz.shape == (12,)
    assert sigmas_sec.shape == (12,)
    # Zero-DC enforcement: DC bin (0 Hz) gain must be exactly 0
    assert np.allclose(H_norm[:, 0], 0.0, atol=1e-7)


def test_verified_consistency_report_zero_contradictions():
    report_path = REPO_ROOT / "results" / "real_experiments" / "verified_consistency_report.json"
    if not report_path.exists():
        pytest.skip("verified_consistency_report.json not present")
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)

    for key in ("physionet_106_within", "bci_2a", "bci_2b"):
        assert key in report
        wkn = report[key]["models"]["wavkambanet"]
        cm = np.array(wkn["confusion_matrix"], dtype=float)
        diag_pct = np.array(wkn["cm_diagonal_pct"], dtype=float)
        computed_diag = 100.0 * np.diag(cm) / cm.sum(axis=1)
        assert np.allclose(diag_pct, computed_diag, atol=0.05)
        assert np.isclose(wkn["macro_recall"], computed_diag.mean(), atol=0.05)
