"""Person Re-ID feature extractors.

Backends
--------
torchreid   PyTorch Re-ID backbones (e.g. osnet_ain_x1_0 / osnet_x1_0) [default]
onnx        ONNX Runtime inference for exported Re-ID backbones (CPU / CUDA / TensorRT)
color_hist  Weight-free HSV color histogram fallback for fast CPU tests and baselines

All backends output L2-normalized float32 embeddings so cosine similarity equals dot product.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("cctrack.reid")

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def l2norm(x: np.ndarray, axis: int = -1) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


def resolve_device(spec: str = "auto") -> str:
    if spec != "auto":
        return spec
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    except Exception:
        return "cpu"


def _preprocess(crops: list[np.ndarray], size_hw: tuple[int, int]) -> np.ndarray:
    """list of BGR uint8 crops -> float32 NCHW, RGB, ImageNet-normalised."""
    h, w = size_hw
    out = np.empty((len(crops), 3, h, w), dtype=np.float32)
    for i, c in enumerate(crops):
        im = cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        im = (im - _IMAGENET_MEAN) / _IMAGENET_STD
        out[i] = im.transpose(2, 0, 1)
    return out


class Embedder:
    dim: int = 0
    name: str = "base"

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


# ----------------------------------------------------------------------
class ColorHistEmbedder(Embedder):
    """Torso/legs HSV histograms (Hellinger-transformed). No weights, no GPU."""

    name = "color_hist"

    def __init__(self, **_):
        self.h_bins, self.s_bins, self.v_bins = 18, 4, 4
        self.dim = 2 * (self.h_bins * self.s_bins + self.v_bins)

    def _stripe(self, hsv: np.ndarray, wmask: np.ndarray) -> np.ndarray:
        h = (hsv[..., 0].astype(np.int32) * self.h_bins // 180).clip(0, self.h_bins - 1)
        s = (hsv[..., 1].astype(np.int32) * self.s_bins // 256).clip(0, self.s_bins - 1)
        v = (hsv[..., 2].astype(np.int32) * self.v_bins // 256).clip(0, self.v_bins - 1)
        sat_w = (hsv[..., 1].astype(np.float32) / 255.0) * (hsv[..., 2].astype(np.float32) / 255.0)
        hs = np.bincount((h * self.s_bins + s).ravel(), weights=(wmask * (0.2 + sat_w)).ravel(),
                         minlength=self.h_bins * self.s_bins).reshape(self.h_bins, self.s_bins)
        # soft, circular smoothing along hue: tolerant to the hue shifts a camera colour cast causes
        hs = 0.25 * np.roll(hs, 1, axis=0) + 0.5 * hs + 0.25 * np.roll(hs, -1, axis=0)
        hs = hs.ravel()
        vv = np.bincount(v.ravel(), weights=wmask.ravel(), minlength=self.v_bins)
        hs = np.sqrt(hs / max(hs.sum(), 1e-9))
        vv = np.sqrt(vv / max(vv.sum(), 1e-9))
        return np.concatenate([hs, 0.5 * vv])

    def _torso_legs_vecs(self, crop: np.ndarray, gx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        im = cv2.resize(crop, (32, 96), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        torso, legs = hsv[14:50], hsv[50:94]
        vt = self._stripe(torso, np.tile(gx, (torso.shape[0], 1)))
        vl = self._stripe(legs, np.tile(gx, (legs.shape[0], 1)))
        return vt, vl

    def embed_parts(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return (N, 152) where [:76] is L2-normed torso HSV and [76:] is L2-normed legs HSV."""
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        xs = np.linspace(-1, 1, 32, dtype=np.float32)
        gx = np.exp(-0.5 * (xs / 0.6) ** 2)
        out = np.empty((len(crops), self.dim), dtype=np.float32)
        half = self.dim // 2
        for i, c in enumerate(crops):
            vt, vl = self._torso_legs_vecs(c, gx)
            out[i, :half] = l2norm(vt.astype(np.float32))
            out[i, half:] = l2norm(vl.astype(np.float32))
        return out

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        feats = []
        xs = np.linspace(-1, 1, 32, dtype=np.float32)
        gx = np.exp(-0.5 * (xs / 0.6) ** 2)  # centre-weighted: ignore background at the sides
        for c in crops:
            vt, vl = self._torso_legs_vecs(c, gx)
            feats.append(np.concatenate([vt, vl]))
        return l2norm(np.asarray(feats, dtype=np.float32))


# ----------------------------------------------------------------------
class TorchReIDEmbedder(Embedder):
    name = "torchreid"

    def __init__(self, model_name, weights, num_classes=1041, input_size=(256, 128),
                 device="auto", half=True, flip_tta=True, batch_size=64,
                 feature_mode="default", part_weight=0.45, **_):
        import torch

        try:
            import torchreid
            from torchreid.utils import load_pretrained_weights
        except Exception:
            try:  # some forks nest everything under torchreid.reid
                import torchreid  # noqa: F401
                from torchreid.reid.utils import load_pretrained_weights
            except Exception as e:
                raise ImportError(
                    "torchreid is not installed. Install torchreid, or use reid.backend='onnx' / 'color_hist'."
                ) from e
        weights = Path(weights)
        if not weights.exists():
            raise FileNotFoundError(
                f"Re-ID weights not found: {weights}\nRun: python scripts/download_models.py"
            )
        self.torch = torch
        self.device = resolve_device(device)
        self.half = bool(half) and self.device.startswith("cuda")
        self.flip = flip_tta
        self.bs = batch_size
        self.size = tuple(input_size)
        self.feature_mode = str(feature_mode or "default")
        self.part_weight = float(part_weight)
        model = torchreid.models.build_model(name=model_name, num_classes=num_classes,
                                             loss="softmax", pretrained=False)
        load_pretrained_weights(model, str(weights))
        model.eval().to(self.device)
        if self.half:
            model.half()
        self.model = model
        self._has_parts_api = (
            hasattr(model, "featuremaps") and hasattr(model, "global_avgpool")
            and hasattr(model, "fc") and len(model.fc) >= 2
        )
        with torch.no_grad():
            probe = torch.zeros(1, 3, *self.size, device=self.device,
                                dtype=torch.float16 if self.half else torch.float32)
            self.dim = int(self._forward_features(probe).shape[-1])
        log.info("TorchReID %s loaded on %s (mode=%s, dim=%d, half=%s)",
                 model_name, self.device, self.feature_mode, self.dim, self.half)

    def _bn_project(self, gap_vec):
        fc = self.model.fc
        return fc[1](fc[0](gap_vec)).float()

    def _forward_features(self, x):
        # pre_relu_bn / pre_relu_parts read the BNNeck projection before ReLU and split
        # upper/lower spatial halves so Re-ID preserves fine-grained clothing separation.
        if self.feature_mode == "default" or not self._has_parts_api:
            return self.model(x).float()
        fm = self.model.featuremaps(x)
        gap = self.model.global_avgpool(fm).view(fm.size(0), -1)
        g = self._bn_project(gap)
        if self.feature_mode == "pre_relu_bn":
            return g
        if self.feature_mode == "pre_relu_parts":
            h_mid = max(1, fm.shape[2] // 2)
            up = self._bn_project(fm[:, :, :h_mid, :].mean(dim=(2, 3)))
            lo = self._bn_project(fm[:, :, h_mid:, :].mean(dim=(2, 3)))
            gn = g / g.norm(dim=1, keepdim=True).clamp(min=1e-6)
            un = up / up.norm(dim=1, keepdim=True).clamp(min=1e-6)
            ln = lo / lo.norm(dim=1, keepdim=True).clamp(min=1e-6)
            return self.torch.cat([gn, self.part_weight * un, self.part_weight * ln], dim=1)
        raise ValueError(f"unknown reid.feature_mode: {self.feature_mode}")

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        torch = self.torch
        outs = []
        with torch.no_grad():
            for i in range(0, len(crops), self.bs):
                x = torch.from_numpy(_preprocess(crops[i:i + self.bs], self.size)).to(self.device)
                if self.half:
                    x = x.half()
                f = self._forward_features(x)
                if self.flip:
                    f = f + self._forward_features(torch.flip(x, dims=[3]))
                outs.append(f.cpu().numpy())
        return l2norm(np.concatenate(outs, 0).astype(np.float32))


# ----------------------------------------------------------------------
class OnnxEmbedder(Embedder):
    name = "onnx"

    def __init__(self, onnx_path, input_size=(256, 128), device="auto", flip_tta=True, batch_size=64, **_):
        import onnxruntime as ort

        p = Path(onnx_path)
        if not p.exists():
            raise FileNotFoundError(f"ONNX Re-ID model not found: {p} (see scripts/export_models.py)")
        avail = ort.get_available_providers()
        want_gpu = device != "cpu"
        providers = []
        if want_gpu and "TensorrtExecutionProvider" in avail and str(device).startswith("trt"):
            providers.append("TensorrtExecutionProvider")
        if want_gpu and "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        self.sess = ort.InferenceSession(str(p), providers=providers)
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        shp = inp.shape  # e.g. ['batch', 3, 256, 128]
        self.fixed_batch = shp[0] if isinstance(shp[0], int) else None
        if isinstance(shp[2], int) and isinstance(shp[3], int):
            input_size = (shp[2], shp[3])
        self.size = tuple(input_size)
        self.flip, self.bs = flip_tta, batch_size
        probe = self.sess.run(None, {self.in_name: np.zeros((self.fixed_batch or 1, 3, *self.size), np.float32)})[0]
        self.dim = int(probe.shape[-1])
        log.info("ONNX Re-ID on %s (dim=%d)", self.sess.get_providers()[0], self.dim)

    def _run(self, x: np.ndarray) -> np.ndarray:
        if self.fixed_batch:
            return np.concatenate([self.sess.run(None, {self.in_name: x[i:i + self.fixed_batch]})[0]
                                   for i in range(0, len(x), self.fixed_batch)], 0)
        return self.sess.run(None, {self.in_name: x})[0]

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        outs = []
        for i in range(0, len(crops), self.bs):
            x = _preprocess(crops[i:i + self.bs], self.size)
            f = self._run(x).astype(np.float32)
            if self.flip:
                f = f + self._run(np.ascontiguousarray(x[..., ::-1])).astype(np.float32)
            outs.append(f)
        return l2norm(np.concatenate(outs, 0))


# ----------------------------------------------------------------------
def build_embedder(cfg_reid) -> Embedder:
    from .config import resolve_path

    kind = cfg_reid.backend
    if kind == "color_hist":
        log.warning("Using the handcrafted colour descriptor. This is a weak baseline - expect many "
                    "false matches on real footage. Use reid.backend=torchreid or onnx for real results.")
        return ColorHistEmbedder()
    if kind == "torchreid":
        return TorchReIDEmbedder(
            model_name=cfg_reid.model_name, weights=resolve_path(cfg_reid.weights),
            num_classes=cfg_reid.num_classes, input_size=tuple(cfg_reid.input_size),
            device=cfg_reid.device, half=cfg_reid.half, flip_tta=cfg_reid.flip_tta,
            batch_size=cfg_reid.batch_size,
            feature_mode=cfg_reid.get("feature_mode", "default"),
            part_weight=float(cfg_reid.get("part_weight", 0.45)))
    if kind == "onnx":
        return OnnxEmbedder(onnx_path=resolve_path(cfg_reid.onnx_path), input_size=tuple(cfg_reid.input_size),
                            device=cfg_reid.device, flip_tta=cfg_reid.flip_tta, batch_size=cfg_reid.batch_size)
    raise ValueError(f"unknown reid.backend: {kind}")
