"""CPU-only cache locator regressions: Xet ID != SHA256, no real weights."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from scripts.colab_four_image_cpu_smoke import find_verified_cached_blob


class TestCachedHFBlob(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.cache = Path(self.temp.name)
        self.payload = b"synthetic non-model safetensors fixture"
        self.sha = hashlib.sha256(self.payload).hexdigest()
        self.xet = hashlib.sha256(b"a deliberately different Xet identity").hexdigest()
        self.assertNotEqual(self.sha, self.xet)

    def make_blob(self, folder="HF_CACHE/blobs/4b"):
        path = self.cache / folder / self.xet
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.payload)
        return path

    def test_nested_real_blob_with_distinct_xet_and_sha(self):
        actual = self.make_blob("arbitrary/extra/nesting/blobs/4b")
        alias = self.cache / "snapshots/main/open_clip_model.safetensors"
        alias.parent.mkdir(parents=True)
        alias.write_text("../../blobs/4b/" + self.xet)
        got = find_verified_cached_blob(
            self.cache, xet_id=self.xet, expected_sha256=self.sha, min_bytes=4
        )
        self.assertEqual(got, actual)

    def test_mutated_model_bytes_rejected_by_real_sha(self):
        actual = self.make_blob()
        actual.write_bytes(self.payload + b"tamper")
        with self.assertRaisesRegex(ValueError, "published SHA256"):
            find_verified_cached_blob(
                self.cache, xet_id=self.xet, expected_sha256=self.sha, min_bytes=4
            )

    def test_missing_full_file_and_text_pointer_only_rejected(self):
        p = self.cache / "snapshots/main/open_clip_model.safetensors"
        p.parent.mkdir(parents=True)
        p.write_text("../../blobs/4b/" + self.xet)
        with self.assertRaises(FileNotFoundError):
            find_verified_cached_blob(
                self.cache, xet_id=self.xet, expected_sha256=self.sha, min_bytes=4
            )

    def test_ambiguous_blob_files_rejected(self):
        self.make_blob("a/blobs/4b")
        self.make_blob("b/blobs/4b")
        with self.assertRaises(FileNotFoundError):
            find_verified_cached_blob(
                self.cache, xet_id=self.xet, expected_sha256=self.sha, min_bytes=4
            )

    def test_malformed_pins_rejected(self):
        with self.assertRaises(ValueError):
            find_verified_cached_blob(self.cache, xet_id="not64", expected_sha256=self.sha)


if __name__ == "__main__":
    unittest.main()
