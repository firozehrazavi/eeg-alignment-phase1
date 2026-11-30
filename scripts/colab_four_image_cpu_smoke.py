"""Single existing-Colab CPU smoke for 4 verified THINGS-EEG2 TRAIN images only.

Requires an existing mounted Google Drive at /content/drive/MyDrive.
Run explicitly with --allow-checkpoint-download ONCE (OpenAI CLIP B/32 weights
are cached on Drive afterwards). No EEG tensors, official test files or GPU.
This is source-feature extraction, not training or evaluation.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

from phase1.keyed_clip_cache import read_shard, sha256_file, source_records


TRUSTED = {
    "image_metadata.npy": "681a75633c59a356a66ca19a277429c1d48a00a98405ff96e53ee0b9f00b397c",
    "captions_blip_large.json": "67db4197c2aa0f75a21261fa97fd97d9cde35648b4d191a4e3ff723cffd94014",
}


def find_verified_cached_blob(cache: Path, *, expected: str = "4bf58da5aef166635862f87a1d2bbacd26b7add3448f773610d166b83b879101", min_bytes: int = 500_000_000) -> Path:
    """Find real HF blob *recursively*, never the Drive-saved symlink text.

    HF large-file blob names are full SHA-256 ETags. Matching filename is not
    sufficient: compute the actual byte digest before loading a checkpoint.
    """
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected) or min_bytes < 0:
        raise ValueError("Invalid expected SHA256 or minimum size")
    cache_root = cache.resolve(strict=True)
    candidates = [
        p for p in cache_root.rglob(expected)
        if p.is_file() and not p.is_symlink()
        and p.parent.name == expected[:2] and p.parent.parent.name == "blobs"
        and p.resolve().is_relative_to(cache_root)
        and p.stat().st_size > min_bytes
    ]
    if len(candidates) != 1:
        raise FileNotFoundError(
            "Expected exactly one >500MB HF SHA-named blob within cached "
            "models--timm--vit_base_patch32_clip_224.openai; found "
            + str(len(candidates)) + ". No download attempted."
        )
    blob = candidates[0]
    # Check source repository identity as well as the blob's full digest.
    if "models--timm--vit_base_patch32_clip_224.openai" not in blob.parts:
        raise ValueError("Cached blob is not from the pinned timm OpenAI CLIP repository")
    if blob.parent.name != expected[:2] or blob.parent.parent.name != "blobs":
        raise ValueError("Unrecognized Hugging Face cache layout")
    if sha256_file(blob) != expected:
        raise ValueError("HF checkpoint bytes do not match their SHA256 blob name")
    return blob


def run(drive_root: Path, allow_checkpoint_download: bool, reuse_cached_hf: bool = False) -> dict:
    root = drive_root.resolve()
    meta = root / "THINGS-EEG2/images_set/image_metadata.npy"
    images = root / "THINGS-EEG2/images_set/training_images"
    captions = root / "eeg_results/cache/captions_blip_large.json"
    output = root / "eeg_results/clip_keyed_cpu_v1"
    checks = {"image_metadata.npy": sha256_file(meta),
              "captions_blip_large.json": sha256_file(captions)}
    if checks != TRUSTED:
        raise ValueError("Verified source hashes differ; do not download/train")
    records = source_records(meta, captions, images, start=0, limit=4)
    expected_names = ("aardvark_01b.jpg", "aardvark_02s.jpg",
                      "aardvark_03s.jpg", "aardvark_04s.jpg")
    names = tuple(Path(record["image_relative"]).name for record in records)
    if names != expected_names:
        raise ValueError("Unexpected first-four ORIGINAL training image names")
    target = output / "train_00000_00003.json"
    if target.is_file():
        manifest, tensors = read_shard(target)
        if manifest["source_hashes"] != checks:
            raise ValueError("Existing output source hashes differ")
        return {"status": "already_verified_do_not_redownload", "rows": manifest["range"],
                "source_hashes": checks, "patch_shape": list(tensors["image_patches"].shape),
                "caption_shape": list(tensors["caption_vectors"].shape),
                "weights_sha256": manifest["encoder"]["weights_sha256"],
                "official_test_opened": False, "gpu_used": False}
    if reuse_cached_hf:
        # Drive mount stores an HF symlink as a *plain text pointer*.
        # open_clip_model.safetensors is NOT the checkpoint: use its real blob.
        # This is the public OpenAI CLIP B/32 conversion from timm; the
        # expected SHA256 is the 64-character HF blob ETag.
        import open_clip
        from safetensors.torch import load_file
        from phase1.keyed_clip_cache import extract_with_encoder, store_shard
        cache = root / "eeg_results/cache/openclip_openai_b32_weights"
        blob = find_verified_cached_blob(cache)
        expected = "4bf58da5aef166635862f87a1d2bbacd26b7add3448f773610d166b83b879101"
        actual = expected  # Full SHA256 already computed by find_verified_cached_blob().
        if importlib.metadata.version("open_clip_torch") != "3.3.0":
            raise ValueError("Requires pinned open_clip_torch==3.3.0")
        cfg = open_clip.get_pretrained_cfg("ViT-B-32", "openai")
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32-quickgelu", pretrained=None, device="cpu",
            image_mean=cfg["mean"], image_std=cfg["std"],
            image_interpolation=cfg["interpolation"])
        model.load_state_dict(load_file(str(blob), device="cpu"), strict=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        tensors = extract_with_encoder(records, model, preprocess, tokenizer,
                                       device="cpu", intermediate_layer=6)
        manifest = store_shard(
            output, records, tensors, source_hashes=checks,
            model_id="open_clip_torch:3.3.0:ViT-B-32-quickgelu:timm/vit_base_patch32_clip_224.openai",
            model_weights_sha256=actual, intermediate_layer=6)
        read_manifest, reread = read_shard(target)
        if read_manifest["encoder"]["weights_sha256"] != expected:
            raise ValueError("Saved manifest weights hash mismatch")
        return {"status": "real_four_training_images_extracted_and_hashed",
                "checkpoint": "verified_existing_hf_blob_no_download",
                "rows": read_manifest["range"], "source_hashes": checks,
                "patch_shape": list(reread["image_patches"].shape),
                "caption_shape": list(reread["caption_vectors"].shape),
                "weights_sha256": actual,
                "official_test_opened": False, "gpu_used": False}
    if not allow_checkpoint_download:
        raise ValueError("Pinned weights not yet cached; explicitly pass --allow-checkpoint-download")
    if importlib.metadata.version("open_clip_torch") != "3.3.0":
        raise ValueError("Requires open_clip_torch==3.3.0")
    import open_clip
    cfg = open_clip.get_pretrained_cfg("ViT-B-32", "openai")
    if not cfg or not cfg.get("url"):
        raise RuntimeError("Official OpenAI ViT-B-32 checkpoint URL unavailable")
    cache_dir = root / "eeg_results/cache/openclip_openai_b32_weights"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # OpenCLIP 3.3.0 prefers Hugging Face .safetensors when both sources
    # exist. The earlier HF cache failed with "header too large". Select the
    # exact official OpenAI TorchScript .pt URL with built-in SHA-256 checking.
    # Keep the failed Hugging Face cache intact; never silently retry it.
    expected_sha = cfg["url"].rstrip("/").split("/")[-2]
    if len(expected_sha) != 64 or not all(c in "0123456789abcdef" for c in expected_sha):
        raise ValueError("Unpinned OpenAI checkpoint URL")
    weights = open_clip.download_pretrained(
        cfg, prefer_hf_hub=False, cache_dir=str(cache_dir))
    if not weights or not Path(weights).is_file() or Path(weights).name != "ViT-B-32.pt":
        raise RuntimeError("Expected official OpenAI ViT-B-32.pt, not a Hugging Face file")
    weights_sha = sha256_file(Path(weights))
    if weights_sha != expected_sha:
        raise ValueError("Official OpenAI CLIP checkpoint SHA-256 mismatch")
    print(json.dumps({"checkpoint": str(weights),
                      "checkpoint_sha256": weights_sha,
                      "source": "official_openai_url_not_huggingface",
                      "cpu_only": True}), flush=True)
    from phase1 import keyed_clip_cache
    argv = sys.argv
    try:
        sys.argv = [
            "keyed_clip_cache",
            "--metadata", str(meta),
            "--captions", str(captions),
            "--training-images", str(images),
            "--weights", str(weights),
            "--output", str(output),
            "--start", "0", "--limit", "4", "--device", "cpu", "--layer", "6",
        ]
        keyed_clip_cache.main()
    finally:
        sys.argv = argv
    manifest, tensors = read_shard(target)
    if manifest["encoder"]["weights_sha256"] != weights_sha:
        raise ValueError("Weights hash changed across original feature extraction")
    return {"status": "real_four_training_images_extracted_and_hashed",
            "rows": manifest["range"], "source_hashes": checks,
            "patch_shape": list(tensors["image_patches"].shape),
            "caption_shape": list(tensors["caption_vectors"].shape),
            "weights_sha256": weights_sha, "official_test_opened": False, "gpu_used": False}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive"))
    p.add_argument("--allow-checkpoint-download", action="store_true")
    p.add_argument("--reuse-cached-hf", action="store_true", help="Use verified cached 577MB safetensors blob without any download")
    args = p.parse_args()
    print(json.dumps(run(args.drive_root, args.allow_checkpoint_download, args.reuse_cached_hf),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
