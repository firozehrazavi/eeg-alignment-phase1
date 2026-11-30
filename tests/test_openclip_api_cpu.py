"""Real OpenCLIP-3.3.0 API contract, random weights and synthetic pixel input only.

Do NOT load pretrained models, any dataset records, GPU or network model files.
"""
import unittest
import torch
from PIL import Image

from phase1.keyed_clip_cache import extract_with_encoder


class TestOpenCLIPVisionTextAPI(unittest.TestCase):
    def test_vit_b32_native_intermediates_and_caption_shape(self):
        import open_clip
        torch.manual_seed(1)
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained=None)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from phase1.keyed_clip_cache import sha256_file
        with TemporaryDirectory() as d:
            path = Path(d) / "dummy.jpg"
            Image.new("RGB", (224, 224), color=(77, 90, 120)).save(path)
            record = [{"row": 0, "caption": "a red and white object",
                       "chunks": ["a red and", "white object"],
                       "jpeg_sha256": sha256_file(path), "_image_path": str(path)}]
            result = extract_with_encoder(
                record, model, preprocess, tokenizer, device="cpu", intermediate_layer=6)
        self.assertEqual(tuple(result["image_patches"].shape), (1, 49, 768))
        self.assertEqual(tuple(result["caption_vectors"].shape), (1, 512))
        self.assertEqual(tuple(result["caption_phrases"].shape), (1, 8, 512))
        self.assertEqual(tuple(result["phrase_mask"].shape), (1, 8))
        self.assertEqual(int(result["phrase_mask"].sum()), 2)

    def test_bad_hf_safetensors_is_rejected_without_loading(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from phase1.keyed_clip_cache import load_verified_openai_b32
        with TemporaryDirectory() as d:
            fake = Path(d) / "open_clip_model.safetensors"
            fake.write_bytes(b"not-a-valid-safetensors-checkpoint")
            with patch("torch.jit.load") as jit_load:
                with self.assertRaises(ValueError):
                    load_verified_openai_b32(fake)
                jit_load.assert_not_called()

    def test_official_verified_pt_uses_quickgelu_and_strict_jit_state(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from types import SimpleNamespace
        import open_clip
        from phase1.keyed_clip_cache import load_verified_openai_b32
        cfg = open_clip.get_pretrained_cfg("ViT-B-32", "openai")
        expected_sha = cfg["url"].rstrip("/").split("/")[-2]
        tiny = torch.nn.Linear(2, 2)
        state = {"weight": torch.eye(2), "bias": torch.zeros(2)}
        checkpoint = SimpleNamespace(state_dict=lambda: state)
        with TemporaryDirectory() as d:
            fake = Path(d) / "ViT-B-32.pt"
            fake.write_bytes(b"synthetic-test-only")
            with patch("phase1.keyed_clip_cache.sha256_file", return_value=expected_sha), \
                 patch("open_clip.create_model_and_transforms", return_value=(tiny, None, "preprocess")) as maker, \
                 patch("torch.jit.load", return_value=checkpoint) as jit_loader:
                model, preprocessor = load_verified_openai_b32(fake)
                self.assertIs(model, tiny)
                self.assertEqual(preprocessor, "preprocess")
                self.assertEqual(maker.call_args.args[0], "ViT-B-32-quickgelu")
                jit_loader.assert_called_once_with(str(fake), map_location="cpu")
                torch.testing.assert_close(model.weight, torch.eye(2))


if __name__ == "__main__":
    unittest.main()
