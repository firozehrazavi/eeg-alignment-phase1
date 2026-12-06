"""Image-free EEG-to-caption inference for a trained TriadicAligner checkpoint.

Only the EEG query array and frozen text gallery are loaded. No visual feature,
image encoder, image gallery, or visual normalizer is accessed on this path.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from .historical_06b import POST17, POST17_INDICES
from .triadic_model import TriadicAligner
from .triadic_v2 import RoutedTriadicAligner


def _load_float_array(path, ndim, name):
    path = Path(path)
    if path.suffix.lower() != ".npy":
        raise ValueError(name + " must be a .npy file")
    array = np.load(path, allow_pickle=False)
    if (array.ndim != ndim or not len(array)
            or not np.issubdtype(array.dtype, np.floating)
            or not np.isfinite(array).all()):
        raise ValueError(name + " must be a nonempty finite floating array")
    return torch.from_numpy(np.asarray(array, dtype=np.float32))


def _normalize(x, mean, std, label):
    mean, std = mean.cpu().float(), std.cpu().float()
    if mean.shape != std.shape or not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("Invalid saved " + label + " normalizer")
    if not (std > 0).all():
        raise ValueError("Nonpositive saved " + label + " standard deviation")
    expected = (1, x.shape[1], 1) if x.ndim == 3 else (1, x.shape[1])
    if tuple(mean.shape) != expected:
        raise ValueError("Saved " + label + " normalizer shape mismatch")
    result = (x - mean) / std
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite normalized " + label)
    return result


@torch.no_grad()
def run(checkpoint, eeg_queries, text_gallery, output, device="cpu", batch=256):
    if batch < 1:
        raise ValueError("batch must be positive")
    output = Path(output)
    if output.suffix.lower() != ".npz":
        raise ValueError("Output must be a .npz file")
    if output.exists():
        raise FileExistsError("Refusing to overwrite inference output")
    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("official_test_opened") is not False:
        raise ValueError("Checkpoint provenance does not explicitly declare test unopened")
    dimensions = saved["model_dimensions"]
    architecture = saved.get("architecture", "triadic_v1")
    if architecture not in {"triadic_v1", "routed_triadic_v2"}:
        raise ValueError("Unsupported checkpoint architecture: " + str(architecture))
    ModelClass = RoutedTriadicAligner if architecture == "routed_triadic_v2" else TriadicAligner
    model = ModelClass(
        **dimensions,
        gamma=float(saved["gamma"]),
        temperature=float(saved["temperature"]),
    ).to(target)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()

    eeg = _load_float_array(eeg_queries, 3, "EEG queries")
    if eeg.shape[1] == 63:
        eeg = eeg[:, list(POST17_INDICES), :]
    elif eeg.shape[1] != len(POST17):
        raise ValueError("EEG must contain 63 source channels or the exact posterior-17 order")
    if eeg[0].numel() != dimensions["n_in"]:
        raise ValueError("EEG channel/time dimensions disagree with checkpoint")
    eeg = _normalize(eeg, saved["eeg_mean"], saved["eeg_std"], "EEG")

    gallery = _load_float_array(text_gallery, 2, "Text gallery")
    if gallery.shape[1] != dimensions["text_dim"]:
        raise ValueError("Text gallery width disagrees with checkpoint")
    gallery = _normalize(gallery, saved["text_mean"], saved["text_std"], "text")

    scores = []
    for start in range(0, len(eeg), batch):
        ze = model.backbone.eeg(eeg[start:start + batch].to(target))
        block = model.student_scores(ze, gallery.to(target)).cpu()
        scores.append(block)
    scores = torch.cat(scores)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite EEG-to-caption scores")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        np.savez_compressed(
            handle,
            scores=scores.numpy(),
            query_count=len(eeg),
            gallery_count=len(gallery),
            modality="image_free_eeg_to_caption",
            eeg_channels=np.asarray(POST17),
        )
    return {
        "output": str(output.resolve()),
        "query_count": len(eeg),
        "gallery_count": len(gallery),
        "modality": "image_free_eeg_to_caption",
        "image_features_loaded": False,
        "image_gallery_required": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eeg-queries", required=True)
    parser.add_argument("--text-gallery", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    print(run(**vars(args)))
