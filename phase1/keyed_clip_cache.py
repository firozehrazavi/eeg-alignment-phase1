"""TRAIN-partition source-keyed OpenCLIP patch/text cache; no implicit downloads.

Usage (once a locally pinned OpenCLIP checkpoint exists):
 python -m phase1.keyed_clip_cache --metadata /drive/image_metadata.npy \
   --captions /drive/captions_blip_large.json \
   --training-images /drive/images_set/training_images \
   --weights /drive/openclip_vitb32.bin --output /drive/eeg_results/clip_keyed \
   --start 0 --limit 4 --device cpu

The original 06b EEG / InternViT caches are NOT re-extracted or modified.
A signed cache row certifies NEW extraction provenance only; it cannot
retroactively certify previous 06b EEG-to-stimulus row identity.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_string(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _basename(text: str) -> str:
    if not isinstance(text, str) or not text or text in {".", ".."}:
        raise ValueError("empty/unsafe source component")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", text):
        raise ValueError("unsafe source component")
    return text


def _resolve_original(root: Path, concept: str, filename: str) -> Path:
    root = root.resolve(strict=True)
    file = (root / _basename(concept) / _basename(filename)).resolve(strict=True)
    if not file.is_relative_to(root) or file.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("refusing nontraining image or unsafe path")
    if not file.is_file():
        raise FileNotFoundError(str(file))
    return file


def caption_chunks(caption: str, *, width: int = 3, max_chunks: int = 8) -> list[str]:
    """Auditable contiguous word chunks, NOT linguistically verified phrases."""
    if width < 1 or max_chunks < 1 or not isinstance(caption, str):
        raise ValueError("invalid caption chunk arguments")
    words = re.findall(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*", caption)
    if not words:
        raise ValueError("empty/unsupported caption")
    chunks = [" ".join(words[i:i + width]) for i in range(0, len(words), width)]
    if len(chunks) > max_chunks:
        chunks = chunks[:max_chunks - 1] + [" ".join(words[(max_chunks - 1) * width:])]
    return chunks


def source_records(metadata_path: Path, caption_path: Path, training_images: Path,
                   *, start: int = 0, limit: int = 4,
                   expected_total: int = 16540) -> list[dict]:
    """Read only official TRAIN metadata keys; bind JPEG and text at extraction."""
    if limit < 1 or start < 0 or expected_total < 1 or start + limit > expected_total:
        raise ValueError("invalid TRAIN row window")
    meta = np.load(metadata_path, allow_pickle=True).item()
    concepts = [str(s) for s in meta["train_img_concepts"]]
    filenames = [str(s) for s in meta["train_img_files"]]
    cap = json.loads(Path(caption_path).read_text(encoding="utf-8"))
    captions = cap["train"]
    if any(len(x) != expected_total for x in (concepts, filenames, captions)):
        raise ValueError("original TRAIN metadata/caption length mismatch")
    if len(set((concepts[i], filenames[i]) for i in range(expected_total))) != expected_total:
        raise ValueError("duplicate image file identity")
    if (concepts != sorted(concepts) or
        any(filenames[i:i + 10] != sorted(filenames[i:i + 10])
            for i in range(0, expected_total, 10))):
        raise ValueError("unexpected original concept/image ordering")
    records = []
    for row in range(start, start + limit):
        concept, name, caption = concepts[row], filenames[row], captions[row]
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError("invalid source caption")
        path = _resolve_original(training_images, concept, name)
        segments = caption_chunks(caption)
        records.append({
            "row": row,
            "split": "development" if row % 10 == 9 else "fit",
            "concept": concept,
            "image_relative": f"training_images/{concept}/{name}",
            "jpeg_sha256": sha256_file(path),
            "caption": caption,
            "caption_sha256": _sha_string(caption),
            "chunks": segments,
            "chunks_sha256": [_sha_string(s) for s in segments],
            "_image_path": str(path),
        })
    return records


@torch.no_grad()
def extract_with_encoder(records: list[dict], model, preprocess, tokenizer,
                         *, device: str = "cpu", intermediate_layer: int = 6,
                         max_chunks: int = 8) -> dict[str, torch.Tensor]:
    """Model can be a frozen OpenCLIP model or an API-compatible test double."""
    from PIL import Image
    if not records:
        raise ValueError("no records")
    if model.training:
        raise ValueError("extractor requires eval-mode frozen encoder")
    images = []
    for record in records:
        path = Path(record["_image_path"])
        if sha256_file(path) != record["jpeg_sha256"]:
            raise ValueError("source JPEG changed after provenance record creation")
        with Image.open(path) as image:
            images.append(preprocess(image.convert("RGB")))
    x = torch.stack(images).to(device)
    output = model.visual.forward_intermediates(
        x, indices=[intermediate_layer], intermediates_only=True,
        output_fmt="NLC", output_extra_tokens=False)
    patches = output["image_intermediates"][0]
    if patches.ndim != 3 or patches.shape[0] != len(records) or patches.shape[1] < 2:
        raise ValueError("incorrect OpenCLIP patch tensor shape")
    captions = model.encode_text(tokenizer([r["caption"] for r in records]).to(device))
    chunks = [c for record in records for c in record["chunks"]]
    encoded = model.encode_text(tokenizer(chunks).to(device))
    if captions.ndim != 2 or encoded.ndim != 2 or captions.shape[1] != encoded.shape[1]:
        raise ValueError("OpenCLIP text representation shape mismatch")
    phrases = torch.zeros(len(records), max_chunks, captions.shape[1], device=device)
    mask = torch.zeros(len(records), max_chunks, dtype=torch.bool, device=device)
    offset = 0
    for i, record in enumerate(records):
        n = len(record["chunks"])
        if n < 1 or n > max_chunks:
            raise ValueError("invalid phrase chunk count")
        phrases[i, :n] = encoded[offset:offset + n]
        mask[i, :n] = True
        offset += n
    if offset != len(encoded):
        raise ValueError("phrase offset mismatch")
    result = {"image_patches": patches, "caption_vectors": captions,
              "caption_phrases": phrases, "phrase_mask": mask}
    if any(not bool(torch.isfinite(value).all()) for key, value in result.items()
           if key != "phrase_mask"):
        raise ValueError("nonfinite embeddings")
    return {key: value.cpu().to(torch.float16) if key != "phrase_mask"
            else value.cpu() for key, value in result.items()}


def store_shard(output_dir: Path, records: list[dict], tensors: dict,
                *, source_hashes: dict, model_id: str,
                model_weights_sha256: str, intermediate_layer: int) -> dict:
    """Fail closed; create new files only, never overwrite original source/cache."""
    directory = Path(output_dir).resolve()
    if not records or any(records[i]["row"] != records[0]["row"] + i
                          for i in range(len(records))):
        raise ValueError("only contiguous original TRAIN row shards allowed")
    n = len(records)
    if any(tensors[key].shape[0] != n for key in
           ("image_patches", "caption_vectors", "caption_phrases", "phrase_mask")):
        raise ValueError("shard tensors and original rows disagree")
    if tuple(tensors["caption_phrases"].shape[:2]) != tuple(tensors["phrase_mask"].shape):
        raise ValueError("phrase dimensions/mask mismatch")
    if any(record["split"] != ("development" if record["row"] % 10 == 9 else "fit")
           for record in records):
        raise ValueError("unexpected training row role")
    directory.mkdir(parents=True, exist_ok=True)
    key = f"train_{records[0]['row']:05d}_{records[-1]['row']:05d}"
    tensor_path = directory / (key + ".pt")
    manifest_path = directory / (key + ".json")
    if tensor_path.exists() or manifest_path.exists():
        raise FileExistsError("refusing to overwrite existing source-keyed shard")
    safe_rows = [{key: value for key, value in record.items()
                  if key != "_image_path"} for record in records]
    # A tensor-only checkpoint permits safe weights_only=True reads.
    try:
        with tensor_path.open("xb") as handle:
            torch.save({key: value.contiguous() for key, value in tensors.items()}, handle)
        manifest = {
            "partition": "official_training", "official_test_opened": False,
            "range": [safe_rows[0]["row"], safe_rows[-1]["row"]],
            "source_hashes": source_hashes,
            "encoder": {"model_id": model_id, "weights_sha256": model_weights_sha256,
                        "intermediate_layer": intermediate_layer,
                        "text_method": "full-caption and contiguous word chunk CLIP encoding"},
            "feature_file": tensor_path.name, "feature_sha256": sha256_file(tensor_path),
            "rows": safe_rows,
        }
        with manifest_path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except BaseException:
        if tensor_path.exists() and not manifest_path.exists():
            tensor_path.unlink()
        raise
    return manifest


def read_shard(manifest_file: Path) -> tuple[dict, dict]:
    """Verify tensor bytes and row identities before using source-keyed features."""
    manifest = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    if manifest.get("partition") != "official_training" or manifest.get("official_test_opened") is not False:
        raise ValueError("nontrain feature manifest refused")
    rows = manifest["rows"]
    a, b = manifest["range"]
    if (len(rows) != b - a + 1 or
        any(row["row"] != a + i or row["split"] !=
            ("development" if row["row"] % 10 == 9 else "fit")
            for i, row in enumerate(rows))):
        raise ValueError("source row order mismatch")
    for row in rows:
        if row["caption_sha256"] != _sha_string(row["caption"]):
            raise ValueError("caption identity mismatch")
        if row["chunks_sha256"] != [_sha_string(c) for c in row["chunks"]]:
            raise ValueError("chunk identity mismatch")
        if not row["image_relative"].startswith("training_images/"):
            raise ValueError("nontrain image path")
    tensor_path = Path(manifest_file).parent / manifest["feature_file"]
    if tensor_path.name != manifest["feature_file"] or sha256_file(tensor_path) != manifest["feature_sha256"]:
        raise ValueError("feature shard hash mismatch")
    tensors = torch.load(tensor_path, weights_only=True, map_location="cpu")
    for key in ("image_patches", "caption_vectors", "caption_phrases", "phrase_mask"):
        if not isinstance(tensors[key], torch.Tensor) or tensors[key].shape[0] != len(rows):
            raise ValueError("feature shape/row mismatch")
    if tensors["phrase_mask"].dtype != torch.bool:
        raise ValueError("invalid phrase mask")
    if any(not bool(torch.isfinite(value).all()) for key, value in tensors.items()
           if key != "phrase_mask"):
        raise ValueError("nonfinite features")
    return manifest, tensors



def load_verified_openai_b32(weights: Path):
    """Load only SHA-pinned official OpenAI TorchScript, never HF safetensors.

    Official OpenAI .pt is a TorchScript archive. Importing it with
    safetensors.load_file or implicit HF fallback is incorrect. Use the exact
    OpenCLIP QuickGELU architecture and a strict state-dict load.
    """
    import open_clip
    path = Path(weights)
    cfg = open_clip.get_pretrained_cfg("ViT-B-32", "openai")
    url = cfg.get("url", "")
    expected_sha = url.rstrip("/").split("/")[-2]
    if (not url.startswith("https://openaipublic.azureedge.net/clip/models/") or
            len(expected_sha) != 64 or
            path.name != "ViT-B-32.pt" or
            not path.is_file() or sha256_file(path) != expected_sha):
        raise ValueError("Official OpenAI ViT-B-32.pt SHA-256 verification failed")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained=None, device="cpu",
        image_mean=cfg["mean"], image_std=cfg["std"],
        image_interpolation=cfg["interpolation"])
    loaded = torch.jit.load(str(path), map_location="cpu")
    state = loaded.state_dict()
    # Original OpenAI JIT archive may carry integer metadata buffers not
    # part of the OpenCLIP module's learnable state.
    for key in ("input_resolution", "context_length", "vocab_size"):
        state.pop(key, None)
    model.load_state_dict(state, strict=True)
    del loaded, state
    model.eval()
    return model, preprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "captions", "training-images", "weights", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--layer", type=int, default=6)
    args = parser.parse_args()
    if not args.weights.is_file():
        raise FileNotFoundError("Provide pre-downloaded, pinned OpenCLIP weights (no model download)")
    if args.limit > 4:
        raise ValueError("Pre-GPU gate: at most four original training rows in this version")
    # Pin the exact locally audited inputs; source revisions must not drift.
    trusted = {
        "image_metadata.npy": "681a75633c59a356a66ca19a277429c1d48a00a98405ff96e53ee0b9f00b397c",
        "captions_blip_large.json": "67db4197c2aa0f75a21261fa97fd97d9cde35648b4d191a4e3ff723cffd94014",
    }
    source = {
        "image_metadata.npy": sha256_file(args.metadata),
        "captions_blip_large.json": sha256_file(args.captions),
    }
    if source != trusted:
        raise ValueError("Original TRAIN metadata/caption input hashes changed; stop for audit")
    records = source_records(args.metadata, args.captions, args.training_images,
                             start=args.start, limit=args.limit)
    # Hard stop before any imports/downloads if a manifest already exists.
    key = f"train_{records[0]['row']:05d}_{records[-1]['row']:05d}"
    if (args.output / (key + ".pt")).exists() or (args.output / (key + ".json")).exists():
        raise FileExistsError("refusing to overwrite an existing shard")
    root = args.training_images.resolve()
    dest = args.output.resolve()
    if dest == root or dest in root.parents or root in dest.parents:
        raise ValueError("output must be separate from original images")
    import importlib.metadata
    import open_clip
    if importlib.metadata.version("open_clip_torch") != "3.3.0":
        raise ValueError("OpenCLIP version mismatch; expected open_clip_torch==3.3.0")
    model, preprocess = load_verified_openai_b32(args.weights)
    model = model.to(args.device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    result = extract_with_encoder(records, model, preprocess, tokenizer,
                                  device=args.device, intermediate_layer=args.layer)
    manifest = store_shard(args.output, records, result, source_hashes=source,
                           model_id="open_clip_torch:3.3.0:ViT-B-32",
                           model_weights_sha256=sha256_file(args.weights),
                           intermediate_layer=args.layer)
    read_shard(args.output / manifest["feature_file"].replace(".pt", ".json"))
    print(json.dumps({"status": "CPU_SOURCE_KEYED_SMOKE_READY",
                      "rows": manifest["range"],
                      "patch_shape": list(result["image_patches"].shape),
                      "text_shape": list(result["caption_vectors"].shape),
                      "official_test_opened": False, "gpu_used": False}))


if __name__ == "__main__":
    main()
