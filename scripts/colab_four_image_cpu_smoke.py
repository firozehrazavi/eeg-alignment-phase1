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


def run(drive_root: Path, allow_checkpoint_download: bool) -> dict:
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
    args = p.parse_args()
    print(json.dumps(run(args.drive_root, args.allow_checkpoint_download),
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
