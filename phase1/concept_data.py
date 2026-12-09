"""Concept-level tri-modal data contract.

Text candidates are official THINGS-EEG2 concept identities, exactly one row
per unique concept. Image-specific captions are explicitly rejected: a caption
row per image would duplicate the same retrieval answer and inflate the
gallery. Every artifact is SHA256-bound and every EEG/visual row carries a
concept identity from the dataset metadata.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .core import validate_catalog

TEST_IMAGES = 200
ROUTE_LAYERS = (20, 24, 28, 32, 36)
TEXT_UNITS = ("concept_name", "concept")
EEG_NORMALIZATIONS = {
    "not_split_zscored",
    "historical_train_z16_global_train_channel_time",
}
EEG_LAYOUTS = ("preaveraged", "image_major_repetitions")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _declared_hashes(manifest, key):
    values = manifest.get(key)
    if not isinstance(values, dict) or not values:
        raise ValueError(f"Manifest must declare {key} hashes")
    return {str(name): str(value) for name, value in values.items()}


def _load_array(base, entry, label, rows, partition, channel_indices=None):
    if not isinstance(entry, dict) or "path" not in entry:
        raise ValueError(label + " entry must declare a path")
    if entry.get("partition") != partition:
        raise ValueError(f"{label} must declare partition={partition}")
    path = (base / entry["path"]).resolve()
    lowered = path.name.casefold()
    if partition == "official_training" and ("test" in lowered or "eval" in lowered):
        raise ValueError(f"Test/evaluation-looking training artifact refused: {path.name}")
    expected = str(entry.get("sha256", ""))
    if len(expected) != 64 or digest(path) != expected:
        raise ValueError(f"{label} SHA256 mismatch: {path.name}")
    array = np.load(path, allow_pickle=False, mmap_mode="r")
    if array.ndim < 2 or len(array) != rows or not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{label} must be a finite floating [{rows}, ...] array")
    if channel_indices is not None:
        if array.ndim != 3 or max(channel_indices) >= array.shape[1]:
            raise ValueError(label + " channel selection outside the EEG array")
        array = array[:, list(channel_indices), :]
    values = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32))
    del array
    if not torch.isfinite(values).all():
        raise ValueError(label + " contains non-finite values")
    return values, str(path)


def _channel_indices(manifest, channels):
    if channels is None:
        return None
    declared = manifest.get("eeg_channels")
    if not isinstance(declared, list) or not declared:
        raise ValueError("Manifest must declare eeg_channels to select channels by name")
    missing = [name for name in channels if name not in declared]
    if missing:
        raise ValueError("Requested EEG channels are not in the manifest: " + ", ".join(missing))
    return [declared.index(name) for name in channels]


def _check_text_gallery(gallery, concept_ids, text):
    unique = sorted(set(concept_ids))
    if list(gallery) != unique:
        raise ValueError("Concept gallery must be exactly the sorted unique concept identities")
    if len(text) != len(unique):
        raise ValueError("Concept text rows must equal the unique concept count")
    if len(torch.unique(text, dim=0)) != len(unique):
        raise ValueError("Distinct concepts must have distinct text embeddings")


@dataclass(frozen=True)
class ConceptTraining:
    manifest: dict
    base: Path
    image_ids: list[str]
    concept_ids: list[str]
    content_hashes: list[str]
    gallery: list[str]
    visual: list[torch.Tensor]
    text: torch.Tensor
    eeg: dict[str, torch.Tensor]
    hashes: dict[str, str]

    @property
    def blocks_are_contiguous(self):
        seen, order, last = set(), [], None
        for concept in self.concept_ids:
            if concept != last:
                order.append(concept)
                seen.add(concept)
                last = concept
        return len(seen) == len(order) and len(set(self.concept_ids)) == len(order)


@dataclass(frozen=True)
class ConceptTest:
    manifest: dict
    base: Path
    image_ids: list[str]
    concept_ids: list[str]
    gallery: list[str]
    visual: list[torch.Tensor]
    text: torch.Tensor
    eeg: torch.Tensor
    layout: str
    repetitions: int
    hashes: dict[str, str]


def load_concept_training(manifest_path, subjects, channels=None):
    manifest_path = Path(manifest_path).resolve()
    base = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("partition") != "official_training":
        raise ValueError("Only an explicitly declared official_training manifest is accepted")
    if manifest.get("text_unit") not in TEXT_UNITS:
        raise ValueError(
            "Concept-level training requires text_unit in " + str(list(TEXT_UNITS))
            + "; per-image captions are not the official text unit"
        )
    if not manifest.get("preprocessing_provenance") or not manifest.get("text_provenance"):
        raise ValueError("Document upstream EEG preprocessing and frozen text provenance")
    eeg_norm = manifest.get("eeg_normalization")
    if eeg_norm not in EEG_NORMALIZATIONS:
        raise ValueError("Unsupported EEG normalization declaration")
    if eeg_norm == "historical_train_z16_global_train_channel_time":
        upstream = manifest.get("preprocessing_provenance")
        if (not isinstance(upstream, dict)
                or upstream.get("normalization_scope")
                    != "all_official_training_images_and_time_per_channel"
                or upstream.get("transductive_within_training_split") is not True):
            raise ValueError("Historical z16 requires explicit global-train normalization disclosure")
    if not subjects or len(set(subjects)) != len(subjects):
        raise ValueError("Need unique source subjects")

    catalog = manifest["catalog"]
    image_ids = [str(value) for value in catalog["image_ids"]]
    concept_ids = [str(value) for value in catalog["concept_ids"]]
    content_hashes = [str(value) for value in catalog["content_hashes"]]
    validate_catalog(image_ids, concept_ids, content_hashes)
    gallery = [str(value) for value in manifest["concept_gallery"]]
    rows = len(image_ids)

    if manifest.get("visual_layers") != list(ROUTE_LAYERS) or len(manifest.get("visuals", [])) != 5:
        raise ValueError("Expected five route_c layers in documented order")
    indices = _channel_indices(manifest, channels)
    hashes = {}
    visual = []
    for index, entry in enumerate(manifest["visuals"]):
        values, name = _load_array(base, entry, f"visual layer {ROUTE_LAYERS[index]}",
                                   rows, "official_training")
        visual.append(values)
        hashes[name] = entry["sha256"]
    text, name = _load_array(base, manifest["text"], "concept text gallery",
                             len(gallery), "official_training")
    hashes[name] = manifest["text"]["sha256"]
    _check_text_gallery(gallery, concept_ids, text)

    eeg = {}
    for subject in subjects:
        if subject not in manifest.get("subjects", {}):
            raise ValueError("Missing subject array: " + subject)
        values, name = _load_array(base, manifest["subjects"][subject], f"EEG {subject}",
                                   rows, "official_training", indices)
        if values.ndim != 3:
            raise ValueError("EEG must be rows x channels x time")
        eeg[subject] = values
        hashes[name] = manifest["subjects"][subject]["sha256"]

    counts = Counter(concept_ids)
    if len(counts) != len(gallery) or min(counts.values()) < 2:
        raise ValueError("Each concept needs at least two images for concept-level positives")
    if manifest.get("images_per_concept") not in {None, *counts.values()}:
        raise ValueError("Declared images_per_concept disagrees with the catalog")

    return ConceptTraining(
        manifest=manifest, base=base, image_ids=image_ids, concept_ids=concept_ids,
        content_hashes=content_hashes, gallery=gallery, visual=visual, text=text,
        eeg=eeg, hashes=hashes,
    )


def load_concept_test(manifest_path, subject, channels=None):
    manifest_path = Path(manifest_path).resolve()
    base = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("partition") != "official_test":
        raise ValueError("Test manifests must declare partition=official_test")
    if manifest.get("text_unit") not in TEXT_UNITS:
        raise ValueError("Test text unit must be the official concept identity")
    if not manifest.get("preprocessing_provenance") or not manifest.get("text_provenance"):
        raise ValueError("Document test EEG preprocessing and frozen text provenance")
    catalog = manifest["catalog"]
    image_ids = [str(value) for value in catalog["image_ids"]]
    concept_ids = [str(value) for value in catalog["concept_ids"]]
    content_hashes = [str(value) for value in catalog["content_hashes"]]
    validate_catalog(image_ids, concept_ids, content_hashes)
    if len(image_ids) != TEST_IMAGES:
        raise ValueError(f"THINGS-EEG2 test gallery must contain {TEST_IMAGES} images")
    gallery = [str(value) for value in manifest["concept_gallery"]]

    layout = manifest.get("eeg_layout")
    if layout not in EEG_LAYOUTS:
        raise ValueError("Manifest must declare eeg_layout in " + str(list(EEG_LAYOUTS)))
    repetitions = int(manifest.get("repetitions_per_image", 1))
    if repetitions < 1:
        raise ValueError("repetitions_per_image must be positive")
    expected_rows = TEST_IMAGES * repetitions if layout == "image_major_repetitions" else TEST_IMAGES

    indices = _channel_indices(manifest, channels)
    hashes = {}
    visual = []
    for index, entry in enumerate(manifest["visuals"]):
        values, name = _load_array(base, entry, f"test visual layer {ROUTE_LAYERS[index]}",
                                   TEST_IMAGES, "official_test")
        visual.append(values)
        hashes[name] = entry["sha256"]
    text, name = _load_array(base, manifest["text"], "test concept gallery",
                             len(gallery), "official_test")
    hashes[name] = manifest["text"]["sha256"]
    _check_text_gallery(gallery, concept_ids, text)
    if subject not in manifest.get("subjects", {}):
        raise ValueError("Missing test subject array: " + subject)
    eeg, name = _load_array(base, manifest["subjects"][subject], f"test EEG {subject}",
                            expected_rows, "official_test", indices)
    if eeg.ndim != 3:
        raise ValueError("Test EEG must be rows x channels x time")
    hashes[name] = manifest["subjects"][subject]["sha256"]
    return ConceptTest(
        manifest=manifest, base=base, image_ids=image_ids, concept_ids=concept_ids,
        gallery=gallery, visual=visual, text=text, eeg=eeg, layout=layout,
        repetitions=repetitions, hashes=hashes,
    )


def average_repetitions(eeg, layout, repetitions):
    """Return one query row per test image.

    The historical z16 test cache is already 80-trial averaged, so
    `preaveraged` is a verified identity and never a reshape guess.
    """
    if layout == "preaveraged":
        if repetitions != 1 or len(eeg) != TEST_IMAGES:
            raise ValueError("Pre-averaged test EEG must be exactly one row per test image")
        return eeg
    if layout != "image_major_repetitions":
        raise ValueError("Unknown EEG layout")
    if len(eeg) != TEST_IMAGES * repetitions:
        raise ValueError("Repetition layout row count mismatch")
    return eeg.view(TEST_IMAGES, repetitions, *eeg.shape[1:]).mean(1)
