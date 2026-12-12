"""Chargement des générateurs entraînés et inférence T1 → T2."""
import base64
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch

from src.data.preprocessing import prepare, to_unit
from src.evaluation.metrics import brain_mask, compute_metrics, error_map
from src.models.cyclegan import ResnetGenerator
from src.models.unet import UNetGenerator

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = Path(os.environ.get("BRAINSYNTH_CHECKPOINTS", ROOT / "checkpoints"))
# Test technique uniquement : autorise des poids aléatoires quand aucun checkpoint n'existe.
ALLOW_RANDOM = os.environ.get("BRAINSYNTH_RANDOM_WEIGHTS") == "1"


@dataclass
class ModelSpec:
    key: str
    label: str
    description: str
    build: callable
    model: torch.nn.Module | None = None
    status: str = "missing"  # missing | trained | random
    meta: dict = field(default_factory=dict)


SPECS = {
    "unet": ModelSpec("unet", "U-Net", "Baseline sans discriminateur, perte L1.", lambda: UNetGenerator(dropout=0.0)),
    "pix2pix": ModelSpec("pix2pix", "Pix2Pix", "cGAN apparié : U-Net + PatchGAN, L1 + adversariale.", lambda: UNetGenerator()),
    "cyclegan": ModelSpec("cyclegan", "CycleGAN", "Non apparié : générateur ResNet, cohérence de cycle.", lambda: ResnetGenerator()),
}


def load_models() -> None:
    for spec in SPECS.values():
        ckpt = CHECKPOINT_DIR / f"{spec.key}.pt"
        net = spec.build()
        if ckpt.exists():
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            net.load_state_dict(state.get("generator", state))
            spec.meta = {k: v for k, v in state.items() if k in ("epoch", "metrics", "config")} if isinstance(state, dict) else {}
            spec.status = "trained"
        elif ALLOW_RANDOM:
            spec.status = "random"
        else:
            spec.model, spec.status = None, "missing"
            continue
        spec.model = net.eval()


def status() -> list[dict]:
    return [{"key": s.key, "label": s.label, "description": s.description, "status": s.status,
             "epoch": s.meta.get("epoch"), "metrics": s.meta.get("metrics")} for s in SPECS.values()]


def png_b64(img01: np.ndarray, colormap: int | None = None) -> str:
    u8 = (np.clip(img01, 0, 1) * 255).astype(np.uint8)
    if colormap is not None:
        u8 = cv2.applyColorMap(u8, colormap)
    ok, buf = cv2.imencode(".png", u8)
    return "data:image/png;base64," + base64.b64encode(buf).decode()


@torch.inference_mode()
def translate(t1_raw: np.ndarray, models: list[str], t2_raw: np.ndarray | None = None) -> dict:
    t1 = prepare(t1_raw)
    x = torch.from_numpy(t1)[None, None]
    ref = to_unit(prepare(t2_raw)) if t2_raw is not None else None
    mask = brain_mask(to_unit(t1)) if ref is not None else None

    outputs = []
    for key in models:
        spec = SPECS[key]
        if spec.model is None:
            outputs.append({"model": key, "label": spec.label, "status": spec.status})
            continue
        start = time.perf_counter()
        fake = to_unit(spec.model(x)[0, 0].numpy())
        out = {"model": key, "label": spec.label, "status": spec.status,
               "ms": round((time.perf_counter() - start) * 1000), "image": png_b64(fake)}
        if ref is not None:
            out["metrics"] = compute_metrics(ref, fake, mask)
            err = error_map(ref, fake)
            out["error"] = png_b64(err / max(float(err.max()), 1e-6), cv2.COLORMAP_INFERNO)
        outputs.append(out)

    return {"input": png_b64(to_unit(t1)), "reference": png_b64(ref) if ref is not None else None, "outputs": outputs}
