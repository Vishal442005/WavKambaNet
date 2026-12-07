"""
Wav-KambaNet: Quadrature Morlet Wavelet + Dynamic Chebyshev Spatial Graph
+ Bidirectional Selective Mamba Network for EEG Motor Imagery Decoding.

Neurophysiological Inductive Biases (Linear Superposition Before Bandpower):
1. TemporalMorletBank (Stage 1):
   Depthwise learnable quadrature continuous Morlet wavelets (cos, sin) over time t
   parameterized strictly by physical center frequencies f_m in [4, 38] Hz and bandwidths
   sigma_m (only 2*M parameters total), preserving linearity across electrodes.
2. DynamicChebSpatialUnmixer (Stage 2):
   3rd-order Chebyshev spectral graph convolution over 3D 10-10 scalp topology blended
   with symmetric functional affinity + signed CSP-compatible hub projection (H hubs),
   acting linearly on complex quadrature pairs before log-bandpower envelope compression.
3. Cross-Band Wav-KAN & Bidirectional Selective Mamba (Stage 3 & 4):
   Compact Wavelet-KAN mixing models non-linear mu-beta interactions, followed by linear
   O(T) Bidirectional Mamba SSM capturing both ERD onset (forward) and ERS rebound (backward).
4. Temporal Attention Pooling & Regularized Classification Head (Stage 5).
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.mamba_block import BidirectionalMamba, MambaBlock
from src.models.spatial_graph import DynamicChebSpatialUnmixer
from src.models.wav_kan import TemporalMorletBank, WaveletKANLayer, WavKAN


class TemporalAttentionPool(nn.Module):
    """Learnable attention pooling over temporal sequence tokens (B, L, D) -> (B, D)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(d_model, max(8, d_model // 2)),
            nn.Tanh(),
            nn.Linear(max(8, d_model // 2), 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.attn_net(x)  # (B, L, 1)
        weights = F.softmax(scores, dim=1)
        pooled = torch.sum(x * weights, dim=1)
        return pooled, weights.squeeze(-1)


class _MatchedConvTemporalBank(nn.Module):
    """Ablation replacement for TemporalMorletBank: unconstrained Conv1d quadrature bank."""

    def __init__(
        self,
        num_channels: int,
        num_wavelets: int = 12,
        sampling_rate: float = 160.0,
        kernel_seconds: float = 0.12,
        stride: int = 2,
    ) -> None:
        super().__init__()
        self.num_wavelets = num_wavelets
        k_len = int(round(kernel_seconds * sampling_rate))
        if k_len % 2 == 0:
            k_len += 1
        k_len = max(9, min(33, k_len))
        self.conv = nn.Conv1d(
            1, 2 * num_wavelets, kernel_size=k_len, stride=stride, padding=k_len // 2, bias=False
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, T = x.shape
        out = self.conv(x.reshape(B * C, 1, T))
        T_out = out.shape[-1]
        out = out.reshape(B, C, 2 * self.num_wavelets, T_out)
        u_cos, v_sin = torch.split(out, self.num_wavelets, dim=2)
        return u_cos, v_sin


class _TransformerSeqBlock(nn.Module):
    """Ablation replacement for BidirectionalMamba: matched O(T^2) self-attention block."""

    def __init__(self, d_model: int = 48, nhead: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class WavKambaNet(nn.Module):
    """
    Wav-KambaNet v2 for Multi-Class EEG Motor Imagery Decoding.
    Supports full tripartite architecture and modular ablations via constructor flags.
    """

    def __init__(
        self,
        num_channels: int = 64,
        num_classes: int = 4,
        timepoints: int = 640,
        sampling_rate: float = 160.0,
        # Stage 1: Temporal Morlet Wavelet Filterbank
        use_morlet_bank: bool = True,
        num_wavelets: int = 12,
        morlet_stride: Optional[int] = None,
        kernel_seconds: float = 0.40,
        # Stage 2: Dynamic Chebyshev Spatial Graph
        use_spatial_graph: bool = True,
        learnable_edges: bool = True,
        cheb_k: int = 3,
        num_spatial_hubs: int = 8,
        electrode_positions: Optional[np.ndarray] = None,
        ch_names: Optional[List[str]] = None,
        # Log-Bandpower Envelope Smoothing
        envelope_kernel_sec: float = 0.20,
        envelope_stride_sec: float = 0.14,
        spatial_dropout: float = 0.30,
        # Stage 3: Spectral Mixing (Linear+GELU default; Wav-KAN pruned via iso-FLOPs ablation)
        use_wav_kan: bool = False,
        wavelet_type: str = "morlet",
        kan_num_wavelets: int = 4,
        # Stage 4: Bidirectional Mamba Temporal SSM
        use_mamba: bool = True,
        d_model: int = 32,
        d_state: int = 8,
        expand_factor: int = 1,
        d_conv: int = 4,
        num_mamba_layers: int = 1,
        bidirectional: bool = True,
        mamba_dropout: float = 0.20,
        # Stage 5: Classifier Head ('linear' or 'kan')
        classifier_type: str = "linear",
        classifier_dropout: float = 0.35,
    ) -> None:
        super().__init__()
        if morlet_stride is None:
            morlet_stride = max(1, int(round(sampling_rate / 80.0)))
        self.num_channels = int(num_channels)
        self.num_classes = int(num_classes)
        self.timepoints = int(timepoints)
        self.sampling_rate = float(sampling_rate)
        self.use_morlet_bank = bool(use_morlet_bank)
        self.use_spatial_graph = bool(use_spatial_graph)
        self.use_wav_kan = bool(use_wav_kan)
        self.use_mamba = bool(use_mamba)
        self.d_model = int(d_model)
        self.classifier_type = classifier_type.lower()

        # ------------------------------------------------------------------
        # Stage 1: Quadrature Continuous Temporal Morlet Filterbank
        # ------------------------------------------------------------------
        if self.use_morlet_bank:
            self.temporal_bank = TemporalMorletBank(
                num_wavelets=num_wavelets,
                sampling_rate=sampling_rate,
                f_min=2.0,
                f_max=min(36.0, 0.45 * sampling_rate),
                kernel_seconds=kernel_seconds,
                stride=morlet_stride,
            )
        else:
            self.temporal_bank = _MatchedConvTemporalBank(
                num_channels=num_channels,
                num_wavelets=num_wavelets,
                sampling_rate=sampling_rate,
                kernel_seconds=kernel_seconds,
                stride=morlet_stride,
            )

        # ------------------------------------------------------------------
        # Stage 2: Dynamic Chebyshev Spatial Unmixer
        # ------------------------------------------------------------------
        self.spatial_unmixer = DynamicChebSpatialUnmixer(
            num_channels=num_channels,
            num_wavelets=num_wavelets,
            num_hubs=num_spatial_hubs,
            cheb_k=cheb_k,
            electrode_positions=electrode_positions,
            ch_names=ch_names,
            learnable_edges=learnable_edges,
            use_graph=use_spatial_graph,
            dropout=spatial_dropout,
        )

        # ------------------------------------------------------------------
        # Stage 2b: Dual-Scale Quadrature Analytic Log-Bandpower Envelopes
        # ------------------------------------------------------------------
        eff_fs = sampling_rate / max(1, morlet_stride)
        pool_s = max(2, int(round(envelope_stride_sec * eff_fs)))
        pool_k_fast = max(3, int(round(0.12 * eff_fs)))
        pool_k_slow = max(5, int(round(0.36 * eff_fs)))
        # Ensure identical output sequence length L via explicit symmetric padding
        self.env_pool_fast = nn.AvgPool1d(kernel_size=pool_k_fast, stride=pool_s, padding=pool_k_fast // 2)
        self.env_pool_slow = nn.AvgPool1d(kernel_size=pool_k_slow, stride=pool_s, padding=pool_k_slow // 2)

        spatio_spectral_dim = 2 * num_spatial_hubs * num_wavelets
        self.env_bn = nn.BatchNorm1d(spatio_spectral_dim)
        self.env_drop = nn.Dropout(spatial_dropout)

        # ------------------------------------------------------------------
        # Stage 3: Wav-KAN Cross-Band Mixing (or Linear+GELU Ablation)
        # ------------------------------------------------------------------
        if self.use_wav_kan:
            self.spectral_mixer = WaveletKANLayer(
                in_features=spatio_spectral_dim,
                out_features=d_model,
                num_wavelets=kan_num_wavelets,
                wavelet_type=wavelet_type,
                scale_init="log_uniform",
                include_base_weight=True,
                dropout=0.1,
            )
        else:
            self.spectral_mixer = nn.Sequential(
                nn.Linear(spatio_spectral_dim, d_model),
                nn.GELU(),
            )
        self.mixer_norm = nn.LayerNorm(d_model)

        # ------------------------------------------------------------------
        # Stage 4: Bidirectional Selective Mamba SSM (or Transformer Ablation)
        # ------------------------------------------------------------------
        self.seq_layers = nn.ModuleList()
        for _ in range(num_mamba_layers):
            if not self.use_mamba:
                self.seq_layers.append(
                    _TransformerSeqBlock(d_model=d_model, nhead=4, dropout=mamba_dropout)
                )
            elif bidirectional:
                self.seq_layers.append(
                    BidirectionalMamba(
                        d_model=d_model,
                        d_state=d_state,
                        expand_factor=expand_factor,
                        d_conv=d_conv,
                        use_wavkan_projection=False,
                        dropout=mamba_dropout,
                    )
                )
            else:
                self.seq_layers.append(
                    MambaBlock(
                        d_model=d_model,
                        d_state=d_state,
                        expand_factor=expand_factor,
                        d_conv=d_conv,
                        use_wavkan_projection=False,
                        dropout=mamba_dropout,
                    )
                )

        self.final_norm = nn.LayerNorm(d_model)
        self.temporal_pool = TemporalAttentionPool(d_model=d_model)
        self.head_drop = nn.Dropout(classifier_dropout)

        # ------------------------------------------------------------------
        # Stage 5: Regularized Classification Head
        # ------------------------------------------------------------------
        if self.classifier_type == "kan":
            self.classifier = WavKAN(
                layers_hidden=[d_model, max(16, d_model // 2), num_classes],
                num_wavelets=4,
                wavelet_type=wavelet_type,
                dropout=classifier_dropout,
                use_layernorm=True,
            )
        else:
            self.classifier = nn.Linear(d_model, num_classes)

    def extract_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract latent trial representation (B, d_model) and temporal attention weights (B, L).
        """
        B = x.shape[0]
        # 1. Temporal quadrature wavelet filtering -> u_cos, v_sin: (B, C, M, T1)
        u_cos, v_sin = self.temporal_bank(x)

        # 2. Linear spatial graph unmixing -> u_hubs, v_hubs: (B, H, M, T1)
        u_hubs, v_hubs = self.spatial_unmixer(u_cos, v_sin)

        # 3. Analytic instantaneous power & dual-scale log-bandpower envelope compression
        pow_inst = u_hubs.pow(2) + v_hubs.pow(2)
        H, M, T1 = pow_inst.shape[1], pow_inst.shape[2], pow_inst.shape[3]
        pow_flat = pow_inst.reshape(B, H * M, T1)
        p_fast = self.env_pool_fast(pow_flat)
        p_slow = self.env_pool_slow(pow_flat)
        L_min = min(p_fast.shape[-1], p_slow.shape[-1])
        pow_dual = torch.cat([p_fast[..., :L_min], p_slow[..., :L_min]], dim=1)  # (B, 2*H*M, L)
        log_env = torch.log(torch.clamp(pow_dual, min=1e-6))
        log_env = self.env_drop(self.env_bn(log_env))

        # Sequence format: (B, L, H*M)
        seq = log_env.transpose(1, 2).contiguous()

        # 4. Non-linear Wav-KAN cross-band mixing: (B, L, d_model)
        seq = self.mixer_norm(self.spectral_mixer(seq))

        # 5. Bidirectional Mamba temporal trajectory scanning: (B, L, d_model)
        for layer in self.seq_layers:
            seq = layer(seq)
        seq = self.final_norm(seq)

        # 6. Temporal attention pooling
        feats, attn_w = self.temporal_pool(seq)
        return feats, attn_w

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        feats, _ = self.extract_features(x)
        logits = self.classifier(self.head_drop(feats))
        if return_features:
            return logits, feats
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def dirichlet_smoothness_loss(self) -> torch.Tensor:
        """Compute graph Laplacian L1 + structural smoothness penalty on dynamic adjacency."""
        if not self.use_spatial_graph or self.spatial_unmixer.learnable_adj_param is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        adj = self.spatial_unmixer.get_current_adjacency()
        # Penalize deviation from 3D scalp geometry & promote sparse long-range functional links
        fixed = self.spatial_unmixer.fixed_adj
        return F.l1_loss(adj, fixed)

    @classmethod
    def from_config(cls, cfg: Union[Dict[str, Any], Any]) -> "WavKambaNet":
        m_cfg = cfg.get("model", cfg) if isinstance(cfg, dict) else cfg.model
        sp_cfg = m_cfg.get("spatial", {})
        wav_cfg = m_cfg.get("wav_kan", {})
        mb_cfg = m_cfg.get("mamba", {})
        cl_cfg = m_cfg.get("classifier", {})

        return cls(
            num_channels=cfg.get("num_channels", 64),
            num_classes=cfg.get("num_classes", 4),
            timepoints=cfg.get("timepoints", 640),
            sampling_rate=cfg.get("sampling_rate", 160.0),
            use_morlet_bank=wav_cfg.get("use_morlet_bank", True),
            num_wavelets=wav_cfg.get("num_wavelets", 12),
            morlet_stride=m_cfg.get("morlet_stride", 2),
            use_spatial_graph=sp_cfg.get("enabled", True),
            learnable_edges=sp_cfg.get("learnable_edges", True),
            cheb_k=sp_cfg.get("cheb_k", 3),
            num_spatial_hubs=sp_cfg.get("num_hubs", 8),
            spatial_dropout=sp_cfg.get("dropout", 0.25),
            use_wav_kan=wav_cfg.get("enabled", True),
            wavelet_type=wav_cfg.get("wavelet_type", "morlet"),
            kan_num_wavelets=wav_cfg.get("kan_num_wavelets", 6),
            use_mamba=mb_cfg.get("enabled", True),
            d_model=mb_cfg.get("d_model", 48),
            d_state=mb_cfg.get("d_state", 16),
            d_conv=mb_cfg.get("d_conv", 4),
            expand_factor=mb_cfg.get("expand_factor", 2),
            num_mamba_layers=mb_cfg.get("num_layers", 2),
            bidirectional=mb_cfg.get("bidirectional", True),
            mamba_dropout=mb_cfg.get("dropout", 0.15),
            classifier_type=cl_cfg.get("type", "linear"),
            classifier_dropout=cl_cfg.get("dropout", 0.35),
        )
