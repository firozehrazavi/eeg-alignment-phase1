import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from phase1.models import Aligner
from phase1.triadic_experiment import concept_balanced_batches, run
from phase1.triadic_inference import run as run_image_free_inference


class TriadicExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        np.random.seed(11)

    @staticmethod
    def _entry(root, name, array):
        path = root / name
        np.save(path, array.astype(np.float32))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"path": name, "partition": "official_training", "sha256": digest}

    def test_concept_balanced_batches_avoid_within_batch_concept_collisions(self):
        concepts = ["a"] * 4 + ["b"] * 4 + ["c"] * 4 + ["d"] * 4
        batches = concept_balanced_batches(list(range(16)), concepts, 4, 17)
        self.assertEqual(sum(map(len, batches)), 16)
        for batch in batches:
            batch_concepts = [concepts[i] for i in batch]
            self.assertEqual(len(batch_concepts), len(set(batch_concepts)))

    def test_end_to_end_train_only_five_arm_cpu_smoke(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            n = 12
            concepts = [f"concept-{i // 2}" for i in range(n)]
            catalog = {
                "image_ids": [f"image-{i}" for i in range(n)],
                "concept_ids": concepts,
                "content_hashes": [f"content-{i}" for i in range(n)],
                "caption_ids": [f"caption-{i}" for i in range(n)],
            }
            rng = np.random.default_rng(42)
            visuals = [
                self._entry(root, f"visual-{layer}.npy", rng.normal(size=(n, 6)))
                for layer in (20, 24, 28, 32, 36)
            ]
            text = self._entry(root, "text.npy", rng.normal(size=(n, 8)))
            eeg = self._entry(root, "eeg.npy", rng.normal(size=(n, 63, 4)))
            manifest = {
                "partition": "official_training",
                "eeg_normalization": "not_split_zscored",
                "preprocessing_provenance": {"source": "synthetic smoke test"},
                "text_provenance": {"source": "synthetic smoke test"},
                "text_unit": "image_caption",
                "visual_layers": [20, 24, 28, 32, 36],
                "catalog": catalog,
                "visuals": visuals,
                "text": text,
                "subjects": {"sub-01": eeg},
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            init_checkpoint = root / "historical-06b-best.pt"
            historical = Aligner(
                17 * 4, [6] * 5, [-2.0, -1.0, 0.0, -1.0, -2.0]
            )
            torch.save(historical.state_dict(), init_checkpoint)
            config = {
                "setting": "within_subject",
                "require_06b_init": True,
                "subjects": ["sub-01"],
                "seeds": [0],
                "arms": ["I", "A", "J", "J_cross", "J_noKD"],
                "epochs": 1,
                "batch": 4,
                "lr": 1e-4,
                "weight_decay": 1e-4,
                "device": "cpu",
                "max_seconds": 120,
                "split_seed": 3,
                "rank": 4,
                "torch_threads": 1,
            }
            config_path = root / "config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            output = root / "run"
            rows = run(
                manifest_path, config_path, output,
                init_06b_checkpoint=init_checkpoint,
            )
            self.assertEqual({row["arm"] for row in rows},
                             {"I", "A", "J", "J_cross", "J_noKD"})
            self.assertTrue((output / "results.csv").is_file())
            provenance = json.loads((output / "provenance.json").read_text())
            self.assertEqual(provenance["status"], "complete_development_only")
            self.assertFalse(provenance["official_test_opened"])
            self.assertTrue(provenance["initialization"]["loaded"])
            self.assertEqual(
                provenance["initialization"]["checkpoint_sha256"],
                hashlib.sha256(init_checkpoint.read_bytes()).hexdigest(),
            )
            for arm in config["arms"]:
                self.assertTrue((output / f"sub-01_seed0_{arm}_best.pt").is_file())

            query_path = root / "queries.npy"
            gallery_path = root / "caption-gallery.npy"
            np.save(query_path, rng.normal(size=(2, 63, 4)).astype(np.float32))
            np.save(gallery_path, rng.normal(size=(5, 8)).astype(np.float32))
            inference_result = run_image_free_inference(
                output / "sub-01_seed0_J_best.pt",
                query_path,
                gallery_path,
                output / "image-free-scores.npz",
                device="cpu",
                batch=1,
            )
            self.assertFalse(inference_result["image_features_loaded"])
            self.assertFalse(inference_result["image_gallery_required"])
            with np.load(output / "image-free-scores.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["scores"].shape, (2, 5))
                self.assertEqual(str(archive["modality"]), "image_free_eeg_to_caption")

            # Exercise the complete routed-v2 training, checkpoint, and
            # image-free inference path on the same deterministic CPU fixture.
            config_v2 = dict(config)
            config_v2.update({
                "architecture": "routed_triadic_v2",
                "heads": 2,
                "head_dim": 2,
            })
            config_v2.pop("rank", None)
            config_v2_path = root / "config-v2.json"
            config_v2_path.write_text(json.dumps(config_v2), encoding="utf-8")
            output_v2 = root / "run-v2"
            rows_v2 = run(
                manifest_path, config_v2_path, output_v2,
                init_06b_checkpoint=init_checkpoint,
            )
            self.assertEqual({row["arm"] for row in rows_v2},
                             {"I", "A", "J", "J_cross", "J_noKD"})
            provenance_v2 = json.loads((output_v2 / "provenance.json").read_text())
            self.assertEqual(provenance_v2["status"], "complete_development_only")
            self.assertTrue(provenance_v2["initialization"]["loaded"])
            v2_inference = run_image_free_inference(
                output_v2 / "sub-01_seed0_J_best.pt",
                query_path,
                gallery_path,
                output_v2 / "image-free-scores.npz",
                device="cpu",
                batch=1,
            )
            self.assertFalse(v2_inference["image_features_loaded"])
            self.assertFalse(v2_inference["image_gallery_required"])
            with np.load(output_v2 / "image-free-scores.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["scores"].shape, (2, 5))


if __name__ == "__main__":
    unittest.main()
