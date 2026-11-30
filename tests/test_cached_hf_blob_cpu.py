"""Offline CPU tests for Drive/HF cache pointer regression, no model weights."""
import hashlib
import tempfile
import unittest
from pathlib import Path

from scripts.colab_four_image_cpu_smoke import find_verified_cached_blob


class TestCachedHFBlob(unittest.TestCase):
    def test_nested_valid_real_blob_and_tiny_symlink_pointer(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            payload = b"synthetic safetensors payload, not a model"
            digest = hashlib.sha256(payload).hexdigest()
            repo = cache / "models--timm--vit_base_patch32_clip_224.openai"
            blobs = repo / "blobs" / digest[:2]
            blobs.mkdir(parents=True)
            actual = blobs / digest
            actual.write_bytes(payload)
            pointer = repo / "snapshots" / "main" / "open_clip_model.safetensors"
            pointer.parent.mkdir(parents=True)
            pointer.write_text("../../blobs/" + digest[:2] + "/" + digest)
            got = find_verified_cached_blob(cache, expected=digest, min_bytes=4)
            self.assertEqual(got, actual)
            # Neither a text pointer nor a bad model file is loaded.
            actual.write_bytes(payload + b"tampered")
            with self.assertRaisesRegex(ValueError, "bytes do not match"):
                find_verified_cached_blob(cache, expected=digest, min_bytes=4)

    def test_wrong_repo_identity_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            payload = b"other"
            digest = hashlib.sha256(payload).hexdigest()
            blob = cache / "models--untrusted--weights" / "blobs" / digest[:2] / digest
            blob.parent.mkdir(parents=True)
            blob.write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "not from the pinned"):
                find_verified_cached_blob(cache, expected=digest, min_bytes=0)

    def test_pointer_alone_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            digest = hashlib.sha256(b"x").hexdigest()
            alias = cache / "models--timm--vit_base_patch32_clip_224.openai" / "snapshots" / "main" / digest
            alias.parent.mkdir(parents=True)
            alias.write_text("../../blobs/" + digest[:2] + "/" + digest)
            with self.assertRaises(FileNotFoundError):
                find_verified_cached_blob(cache, expected=digest, min_bytes=0)


if __name__ == "__main__":
    unittest.main()
