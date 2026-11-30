"""Synthetic original-row identity tests; no EEG/test tensors/GPU/model downloads."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image

from phase1.keyed_clip_cache import (
    _resolve_original, caption_chunks, extract_with_encoder, read_shard,
    sha256_file, source_records, store_shard,
)


class FakeTokenizer:
    def __call__(self, texts):
        return torch.tensor([[len(s), sum(ord(c) for c in s) % 101] for s in texts])


class FakeVisual(torch.nn.Module):
    def forward_intermediates(self, x, **kwargs):
        assert kwargs["output_extra_tokens"] is False
        assert kwargs["output_fmt"] == "NLC"
        return {"image_intermediates": [x.flatten(2).transpose(1, 2).contiguous()]}


class FakeFrozenEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = FakeVisual()

    def encode_text(self, tokens):
        values = tokens.float()
        return torch.stack((values[:, 0], values[:, 1], values[:, 0] + 1, values[:, 1] + 3), dim=1)


class TestSourceKeyedCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.images = self.root / "images_set" / "training_images"
        self.concept = "00001_cat"
        (self.images / self.concept).mkdir(parents=True)
        self.names = []
        for i in range(10):
            name = f"cat_{i:02d}.jpg"
            self.names.append(name)
            Image.new("RGB", (4, 4), color=(i * 10, 100, 0)).save(self.images / self.concept / name)
        self.meta = self.root / "image_metadata.npy"
        np.save(self.meta, {
            "train_img_concepts": [self.concept] * 10,
            "train_img_files": self.names,
            "test_img_files": ["NOT_TO_OPEN.jpg"],
        }, allow_pickle=True)
        self.captions = self.root / "captions_blip_large.json"
        self.captions.write_text(json.dumps({
            "train": [f"a red cat number {i}" for i in range(10)],
            "test": ["FORBIDDEN"],
        }))
        self.records = source_records(
            self.meta, self.captions, self.images, start=0, limit=4, expected_total=10)

    @staticmethod
    def preprocess(image):
        return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float()

    def test_source_only_original_rows_and_hashes(self):
        self.assertEqual([r["row"] for r in self.records], [0, 1, 2, 3])
        self.assertEqual({r["split"] for r in self.records}, {"fit"})
        self.assertTrue(all(r["image_relative"].startswith("training_images/") for r in self.records))
        self.assertEqual(self.records[0]["jpeg_sha256"],
                         sha256_file(self.images / self.concept / self.names[0]))

    def test_dev_role_computed_from_original_index(self):
        records = source_records(
            self.meta, self.captions, self.images, start=8, limit=2, expected_total=10)
        self.assertEqual([r["split"] for r in records], ["fit", "development"])

    def test_unsafe_path_and_test_input_rejected(self):
        with self.assertRaises(ValueError):
            _resolve_original(self.images, "..", "cat_00.jpg")
        with self.assertRaises(ValueError):
            _resolve_original(self.images, self.concept, "../../test.jpg")
        with self.assertRaises(ValueError):
            caption_chunks("")

    def test_source_jpeg_mutation_rejected_after_record_build(self):
        Image.new("RGB", (4, 4), color=(0, 0, 0)).save(
            self.images / self.concept / self.names[0])
        with self.assertRaises(ValueError):
            extract_with_encoder(self.records, FakeFrozenEncoder().eval(),
                                 self.preprocess, FakeTokenizer())

    def test_realistic_encoder_contract_shapes(self):
        tensors = extract_with_encoder(
            self.records, FakeFrozenEncoder().eval(), self.preprocess, FakeTokenizer())
        self.assertEqual(tensors["image_patches"].shape, (4, 16, 3))
        self.assertEqual(tensors["caption_vectors"].shape, (4, 4))
        self.assertEqual(tensors["caption_phrases"].shape, (4, 8, 4))
        self.assertEqual(tensors["phrase_mask"].shape, (4, 8))
        self.assertTrue(tensors["phrase_mask"].any(dim=1).all())

    def test_shard_roundtrip_hashes_and_refuses_overwrite(self):
        tensors = extract_with_encoder(self.records, FakeFrozenEncoder().eval(),
                                       self.preprocess, FakeTokenizer())
        output = self.root / "features"
        manifest = store_shard(output, self.records, tensors,
                               source_hashes={"metadata": "mock", "captions": "mock"},
                               model_id="fake", model_weights_sha256="mock", intermediate_layer=6)
        read_manifest, recovered = read_shard(output / "train_00000_00003.json")
        self.assertEqual(read_manifest["feature_sha256"], manifest["feature_sha256"])
        torch.testing.assert_close(recovered["image_patches"], tensors["image_patches"])
        with self.assertRaises(FileExistsError):
            store_shard(output, self.records, tensors, source_hashes={},
                        model_id="fake", model_weights_sha256="mock", intermediate_layer=6)

    def test_tampered_feature_bytes_rejected(self):
        tensors = extract_with_encoder(self.records, FakeFrozenEncoder().eval(),
                                       self.preprocess, FakeTokenizer())
        output = self.root / "features"
        store_shard(output, self.records, tensors, source_hashes={},
                    model_id="fake", model_weights_sha256="mock", intermediate_layer=6)
        with (output / "train_00000_00003.pt").open("ab") as handle:
            handle.write(b"tamper")
        with self.assertRaises(ValueError):
            read_shard(output / "train_00000_00003.json")

    def test_manifest_caption_and_row_tampering_rejected(self):
        tensors = extract_with_encoder(self.records, FakeFrozenEncoder().eval(),
                                       self.preprocess, FakeTokenizer())
        output = self.root / "features"
        store_shard(output, self.records, tensors, source_hashes={},
                    model_id="fake", model_weights_sha256="mock", intermediate_layer=6)
        manifest_path = output / "train_00000_00003.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["rows"][0]["caption"] = "wrong caption"
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            read_shard(manifest_path)
        manifest["rows"][0]["caption"] = self.records[0]["caption"]
        manifest["rows"][1]["row"] = 3
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError):
            read_shard(manifest_path)

    def test_wrong_record_order_and_training_roles_rejected(self):
        tensors = extract_with_encoder(self.records, FakeFrozenEncoder().eval(),
                                       self.preprocess, FakeTokenizer())
        wrong = copy.deepcopy(self.records)
        wrong[1], wrong[2] = wrong[2], wrong[1]
        with self.assertRaises(ValueError):
            store_shard(self.root / "features", wrong, tensors, source_hashes={},
                        model_id="fake", model_weights_sha256="mock", intermediate_layer=6)
        wrong = copy.deepcopy(self.records)
        wrong[0]["split"] = "test"
        with self.assertRaises(ValueError):
            store_shard(self.root / "features", wrong, tensors, source_hashes={},
                        model_id="fake", model_weights_sha256="mock", intermediate_layer=6)


if __name__ == "__main__":
    unittest.main()
