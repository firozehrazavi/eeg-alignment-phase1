"""Focused synthetic guards; not independent extraction provenance."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from diagnostics import row_identity_audit as audit


class RowIdentityAuditTests(unittest.TestCase):
    def setUp(self):
        concepts = ['00001_cat'] * 3 + ['00002_dog'] * 3
        filenames = ['cat_1.jpg', 'cat_2.jpg', 'cat_3.jpg', 'dog_1.jpg', 'dog_2.jpg', 'dog_3.jpg']
        captions = ['shared', 'cat', 'shared', 'dog', 'animal', 'dog']
        hashes = {'meta_v6.pt': 'meta', 'captions_blip_large.json': 'captions',
                  'train_only_manifest.json': 'manifest'}
        self.args = dict(concepts=concepts, filenames=filenames,
            meta={'train_files': filenames.copy(), 'train_rel': [
                f'images_set/training_images/{c}/{f}' for c, f in zip(concepts, filenames)]},
            captions=captions, ids=captions.copy(),
            provenance={'partition': 'official_training', 'source_image_partition': 'official_training',
                        'used_test': False, 'source_sha256': {'meta_v6.pt': 'meta', 'captions_blip_large.json': 'captions'}},
            manifest={'partition': 'official_training', 'official_test_opened': False, 'source_hashes': {'train.npy': 'tensor'}},
            baseline={'status': 'complete_training_only', 'official_test_opened': False,
                      'signature': {'manifest_sha256': 'manifest'}, 'input_sha256': {'train.npy': 'tensor'},
                      'fit_rows': [0, 1, 3, 4], 'validation_rows': [2, 5],
                      'checkpoint_sha256': audit.TRUSTED_CHECKPOINT},
            hashes=hashes, n_concepts=2, per_concept=3)

    def test_exact_sequences_and_split_overlap_are_measured_without_identity_claim(self):
        before = copy.deepcopy(self.args)
        report = audit.check_records(**self.args)
        self.assertEqual(report['failed_checks'], [])
        self.assertEqual(report['fit_development_image_overlap'], 0)
        self.assertEqual(report['fit_development_concept_overlap'], 2)
        self.assertEqual(report['fit_development_exact_caption_overlap'], 2)
        self.assertEqual(report['development_rows_with_fit_caption'], 2)
        self.assertEqual(before, self.args)
        self.assertNotIn('independent_identity_verified', report)

    def test_equal_length_permutations_do_not_pass_identity_checks(self):
        self.args['meta']['train_files'].reverse()
        self.args['ids'].reverse()
        report = audit.check_records(**self.args)
        self.assertIn('meta_v6_training_filenames_equal_original', report['failed_checks'])
        self.assertIn('caption_ids_equal_blip_training_rows', report['failed_checks'])

    def test_development_leakage_and_test_paths_are_rejected(self):
        self.args['baseline']['fit_rows'] = [0, 1, 2, 4]
        self.args['meta']['train_rel'][0] = 'images_set/test_images/00001_cat/cat_1.jpg'
        self.args['provenance']['used_test'] = True
        failed = audit.check_records(**self.args)['failed_checks']
        for key in ('baseline_exact_fit_and_development_rows', 'meta_v6_training_paths_equal_original',
                    'caption_partition_train_only'):
            self.assertIn(key, failed)

    def test_declared_hash_changes_are_not_silently_accepted(self):
        self.args['hashes']['meta_v6.pt'] = 'changed'
        self.args['hashes']['train_only_manifest.json'] = 'changed'
        self.args['baseline']['input_sha256'] = {'train.npy': 'changed'}
        failed = audit.check_records(**self.args)['failed_checks']
        for key in ('caption_source_hashes_match', 'baseline_manifest_hash_bound', 'baseline_input_hashes_bound'):
            self.assertIn(key, failed)

    def test_missing_provenance_stops_without_tensor_or_model_access(self):
        with tempfile.TemporaryDirectory() as temporary, patch('torch.load') as load:
            report = audit.run(temporary)
            self.assertEqual(report['status'], 'BLOCKED_PROVENANCE')
            self.assertEqual(len(report['missing_audit_inputs']), len(audit.FILES))
            self.assertFalse(report['gpu_used'])
            load.assert_not_called()

    def test_report_cannot_overwrite_or_write_into_source_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            existing = root/'existing.json'
            existing.write_text('preserved')
            for output in (existing, root/'new.json'):
                with patch('sys.argv', ['audit', '--data-dir', str(root), '--output', str(output)]), \
                        patch.object(audit, 'run') as run, self.assertRaises(ValueError):
                    audit.main()
                run.assert_not_called()
            self.assertEqual(existing.read_text(), 'preserved')


if __name__ == '__main__':
    unittest.main()
