"""Audio preprocessing, model loading, and genre inference utilities."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import models

VALID_MODES = ("ensemble", "opt_v2", "opt_v2_calibrated", "opt_v6")


def load_config(config_path: Path) -> dict[str, Any]:
    """Load preprocessing and model configuration from JSON."""
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_mobilenetv2(num_classes: int = 8, hidden_dim: int = 256) -> nn.Module:
    """Build MobileNetV2 with the fine-tuned MLP classifier head."""
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.SiLU(),
        nn.Dropout(p=0.2),
        nn.Linear(hidden_dim, num_classes),
    )
    return model


def load_checkpoint(model: nn.Module, ckpt_path: Path, device: torch.device) -> nn.Module:
    """Load trained state_dict checkpoint onto target device in eval mode."""
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def extract_logmel_db(audio_path: Path, audio_cfg: dict[str, Any]) -> np.ndarray:
    """Decode audio, standardize to 30s mono, and compute float16-quantized Log-Mel dB."""
    sr = int(audio_cfg["sample_rate"])
    duration = int(audio_cfg["duration_seconds"])
    target_len = sr * duration

    y, _ = librosa.load(str(audio_path), sr=sr, mono=True, duration=duration)
    if y.size == 0:
        raise ValueError("Berkas audio kosong atau tidak dapat didekode.")

    y = librosa.util.fix_length(y, size=target_len)
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=int(audio_cfg["n_fft"]),
        hop_length=int(audio_cfg["hop_length"]),
        n_mels=int(audio_cfg["n_mels"]),
    )
    # Match training float16 storage precision
    return librosa.power_to_db(mel, ref=np.max, top_db=float(audio_cfg["top_db"])).astype(np.float16)


def slice_segments_tensor(
    mel_db: np.ndarray,
    cfg: dict[str, Any],
    segments_per_track: int,
    stride: int,
    resize_tf: T.Resize,
    norm_tf: T.Normalize,
) -> torch.Tensor:
    """Apply training Z-Score normalization, slice 3s segments, and format MobileNetV2 batch."""
    z_cfg = cfg["z_score"]
    seg_frames = int(cfg["image"]["segment_frames"])
    mel_norm = (mel_db.astype(np.float32) - float(z_cfg["mean"])) / (float(z_cfg["std"]) + float(z_cfg["eps"]))

    batch = []
    for seg_idx in range(segments_per_track):
        start = seg_idx * stride
        end = min(start + seg_frames, mel_norm.shape[1])
        seg = mel_norm[:, start:end]
        if seg.shape[1] < seg_frames:
            seg = np.pad(seg, ((0, 0), (0, seg_frames - seg.shape[1])), mode="constant")
        tensor = torch.from_numpy(seg[np.newaxis, ...]).float().repeat(3, 1, 1)
        batch.append(norm_tf(resize_tf(tensor)))
    return torch.stack(batch, dim=0)


class GenrePredictor:
    """Self-contained local predictor wrapping MobileNetV2 Opt v2 and Opt v6."""

    def __init__(self, models_dir: Path, device: str | None = None) -> None:
        self.models_dir = models_dir
        self.cfg = load_config(models_dir / "config.json")
        self.classes: list[str] = self.cfg["classes"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        img_cfg = self.cfg["image"]
        self.resize_tf = T.Resize(tuple(img_cfg["target_size"]), antialias=True)
        self.norm_tf = T.Normalize(mean=img_cfg["imagenet_mean"], std=img_cfg["imagenet_std"])

        self.models: dict[str, nn.Module] = {}
        for key in ("opt_v2", "opt_v6"):
            m_cfg = self.cfg["models"][key]
            ckpt = models_dir / m_cfg["checkpoint"]
            if ckpt.exists():
                net = build_mobilenetv2(len(self.classes), int(m_cfg["hidden_dim"]))
                self.models[key] = load_checkpoint(net, ckpt, self.device)

        if not self.models:
            raise FileNotFoundError(f"Tidak ditemukan berkas model (.pt) di {models_dir}")

    @torch.inference_mode()
    def _predict_single(self, model_key: str, mel_db: np.ndarray) -> np.ndarray:
        m_cfg = self.cfg["models"][model_key]
        x = slice_segments_tensor(
            mel_db,
            self.cfg,
            segments_per_track=int(m_cfg["segments_per_track"]),
            stride=int(m_cfg["stride"]),
            resize_tf=self.resize_tf,
            norm_tf=self.norm_tf,
        ).to(self.device)
        probs_seg = torch.softmax(self.models[model_key](x), dim=1)
        # Simple Mean Pooling across track segments
        return probs_seg.mean(dim=0).cpu().numpy()

    def predict(self, audio_path: Path, mode: str = "ensemble") -> dict[str, Any]:
        """Run end-to-end audio preprocessing and genre prediction."""
        if mode not in VALID_MODES:
            raise ValueError(f"Mode tidak valid '{mode}'. Pilihan: {', '.join(VALID_MODES)}")

        t0 = time.perf_counter()
        mel_db = extract_logmel_db(audio_path, self.cfg["audio"])
        t_prep = time.perf_counter()

        if mode == "ensemble":
            if "opt_v2" not in self.models or "opt_v6" not in self.models:
                raise RuntimeError("Mode 'ensemble' membutuhkan kedua model opt_v2 dan opt_v6.")
            p_v2 = self._predict_single("opt_v2", mel_db)
            p_v6 = self._predict_single("opt_v6", mel_db)
            w6 = float(self.cfg["ensemble"]["weight_v6"])
            w2 = float(self.cfg["ensemble"]["weight_v2"])
            probs = w6 * p_v6 + w2 * p_v2
        elif mode == "opt_v2_calibrated":
            probs = self._predict_single("opt_v2", mel_db).copy()
            pop_idx = self.classes.index("Pop")
            probs[pop_idx] *= float(self.cfg["calibration"]["pop_alpha"])
            probs = probs / probs.sum()
        else:
            if mode not in self.models:
                raise RuntimeError(f"Model '{mode}' tidak tersedia di folder models.")
            probs = self._predict_single(mode, mel_db)

        t_end = time.perf_counter()

        ranked = sorted(
            ((self.classes[i], float(probs[i])) for i in range(len(self.classes))),
            key=lambda item: item[1],
            reverse=True,
        )
        top_genre, top_conf = ranked[0]

        return {
            "predicted_genre": top_genre,
            "confidence": round(top_conf, 4),
            "mode": mode,
            "device": str(self.device),
            "probabilities": {genre: round(prob, 4) for genre, prob in ranked},
            "timing_ms": {
                "preprocessing": round((t_prep - t0) * 1000, 2),
                "inference": round((t_end - t_prep) * 1000, 2),
                "total": round((t_end - t0) * 1000, 2),
            },
        }
