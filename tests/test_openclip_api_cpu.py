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


if __name__ == "__main__":
    unittest.main()
