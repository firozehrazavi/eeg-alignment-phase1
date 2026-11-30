"""Issue #10 step 0 only: read-only training row identity and leakage audit.

Metadata-container training keys are inspected; EEG/image tensors, model
weights and test partitions are never loaded. Missing extraction evidence is
BLOCKED_PROVENANCE, never inferred from matching row counts or a new sidecar.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


TRUSTED_CHECKPOINT = '18c7ca1cd1299fc0cb30f10fd65cd0328a54a40add5061d98f79385ba5b7479e'
FILES = ('image_metadata.npy', 'meta_v6.pt', 'captions_blip_large.json',
         'caption_ids_train_only.json', 'caption_provenance_train_only.json',
         'train_only_manifest.json', 'baseline_run.json', 'DESCRIPTION.md')


def digest(path, *, source=False):
    data = Path(path).read_bytes()
    return hashlib.sha256(data.replace(b'\r\n', b'\n') if source else data).hexdigest()


def check_records(concepts, filenames, meta, captions, ids, provenance,
                  manifest, baseline, hashes, *, n_concepts=1654, per_concept=10):
    """Check explicit sequences and partition declarations, not inferred IDs."""
    count = n_concepts * per_concept
    if (len(concepts) != count or len(filenames) != count or len(captions) != count
            or len(ids) != count or not all(isinstance(x, str) and x for x in
                                           [*concepts, *filenames, *captions, *ids])):
        raise ValueError('Invalid training metadata rows')
    unique = sorted(set(concepts))
    fit = [i for i in range(count) if i % per_concept != per_concept - 1]
    dev = list(range(per_concept - 1, count, per_concept))
    relative = meta.get('train_rel', [])
    paths_match = len(relative) == count
    for value, concept, filename in zip(relative, concepts, filenames):
        p = PurePosixPath(str(value).replace('\\', '/'))
        paths_match &= (not p.is_absolute() and '..' not in p.parts and ':' not in str(value)
                        and 'test_images' not in p.parts and 'training_images' in p.parts
                        and p.parent.name == concept and p.name == filename)
    checks = {
        'unique_training_filenames': len(set(filenames)) == count,
        'sorted_concept_blocks': len(unique) == n_concepts and concepts ==
            [c for c in unique for _ in range(per_concept)],
        'sorted_images_within_concept': all(filenames[i:i+per_concept] ==
            sorted(filenames[i:i+per_concept]) for i in range(0, count, per_concept)),
        'meta_v6_training_filenames_equal_original': meta.get('train_files') == filenames,
        'meta_v6_training_paths_equal_original': bool(paths_match),
        'caption_ids_equal_blip_training_rows': ids == captions,
        'caption_partition_train_only': provenance.get('partition') == 'official_training'
            and provenance.get('source_image_partition') == 'official_training'
            and provenance.get('used_test') is False,
        'caption_source_hashes_match': all(provenance.get('source_sha256', {}).get(name) == hashes[name]
            for name in ('meta_v6.pt', 'captions_blip_large.json')),
        'manifest_partition_train_only': manifest.get('partition') == 'official_training'
            and manifest.get('official_test_opened') is False,
        'baseline_partition_train_only': baseline.get('status') == 'complete_training_only'
            and baseline.get('official_test_opened') is False,
        'baseline_manifest_hash_bound': baseline.get('signature', {}).get('manifest_sha256') ==
            hashes['train_only_manifest.json'],
        'baseline_input_hashes_bound': bool(manifest.get('source_hashes')) and
            baseline.get('input_sha256') == manifest.get('source_hashes'),
        'baseline_exact_fit_and_development_rows': baseline.get('fit_rows') == fit
            and baseline.get('validation_rows') == dev,
        'recorded_checkpoint_matches_issue10': baseline.get('checkpoint_sha256') == TRUSTED_CHECKPOINT,
    }
    fit_captions = {ids[i] for i in fit}
    dev_captions = {ids[i] for i in dev}
    return {'checks': checks, 'failed_checks': [k for k, v in checks.items() if not v],
            'rows': count, 'fit_rows': len(fit), 'development_rows': len(dev),
            'fit_development_image_overlap': len(set(filenames[i] for i in fit) & set(filenames[i] for i in dev)),
            'fit_development_concept_overlap': len(set(concepts[i] for i in fit) & set(concepts[i] for i in dev)),
            'fit_development_exact_caption_overlap': len(fit_captions & dev_captions),
            'development_rows_with_fit_caption': sum(ids[i] in fit_captions for i in dev)}


def run(data_dir):
    directory = Path(data_dir).resolve()
    paths = {name: directory/name for name in FILES}
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        return {'status': 'BLOCKED_PROVENANCE', 'missing_audit_inputs': missing,
                'official_test_tensors_opened': False, 'gpu_used': False}
    before = {name: digest(path) for name, path in paths.items()}
    # Trusted original metadata containers can include unused test metadata.
    # Only the named training fields below are selected; no test arrays/images.
    original = np.load(paths['image_metadata.npy'], allow_pickle=True).item()
    meta = torch.load(paths['meta_v6.pt'], map_location='cpu', weights_only=True)
    read = lambda name: json.loads(paths[name].read_text(encoding='utf-8'))
    manifest, baseline = read('train_only_manifest.json'), read('baseline_run.json')
    report = check_records(list(original['train_img_concepts']), list(original['train_img_files']),
                           meta, read('captions_blip_large.json')['train'], read('caption_ids_train_only.json'),
                           read('caption_provenance_train_only.json'), manifest, baseline, before)
    repo = Path(__file__).resolve().parents[1]
    from phase1.historical_06b import CH63, POST17, PARTS, ROUTE_LAYERS
    report['checks']['historical_training_manifest_layout'] = (
        manifest.get('train_images') == 16540 and manifest.get('train_concepts') == 1654
        and manifest.get('images_per_concept') == 10
        and manifest.get('eeg_file') == 'sub-01_train_z16.npy'
        and manifest.get('feature_parts') == list(PARTS)
        and set(manifest.get('source_hashes', {})) == {'sub-01_train_z16.npy', *PARTS}
        and manifest.get('eeg_channels') == CH63 and manifest.get('selected_channels') == POST17
        and manifest.get('route_layers') == list(ROUTE_LAYERS))
    signed = {name: digest(repo/'phase1'/name, source=True)
              for name in ('historical_06b.py', 'models.py', 'core.py')}
    report['checks']['baseline_signed_sources_match_lf'] = baseline.get('signature', {}).get('code_hashes') == signed
    report['failed_checks'] = [k for k, v in report['checks'].items() if not v]
    after = {name: digest(path) for name, path in paths.items()}
    if before != after:
        raise RuntimeError('Audit inputs changed during read-only checks')
    report.update(status='BLOCKED_PROVENANCE', official_test_tensors_opened=False, gpu_used=False,
                  input_sha256=before, inputs_unchanged=True, baseline_weights_rehashed=False,
                  feature_and_eeg_tensors_rehashed=False,
                  source_sha256_lf={name: digest(repo/name, source=True) for name in (
                      'diagnostics/row_identity_audit.py', 'phase1/historical_06b.py',
                      'phase1/trimodal_06b.py', 'notebooks/06b_internvit_sota.ipynb')},
                  missing_independent_evidence=[
                      'Original EEG preprocessing export: per-output-row stimulus/event IDs tied to sub-01_train_z16.npy hash and original training EEG source hash',
                      'Executed InternViT extraction log: per-chunk/per-row original training JPEG identity/hash tied to train_000.pt through train_008.pt hashes',
                      'Executed BLIP generation input list: per-caption original training JPEG identity/hash tied to captions_blip_large.json training rows'],
                  limitations=[
                      'Metadata sequence equality and intended extraction source do not prove identities of rows actually saved',
                      'Historical visual normalization fits all 16540 training-partition rows, including development: historical_06b.py:245',
                      'Known concepts and repeated exact caption strings cross fit/development; this is development retrieval, not unseen-concept generalization',
                      'Caption normalization and residualizer fit use optimizer rows: trimodal_06b.py:372-377',
                      'Recorded tensor/checkpoint hashes were compared as declarations; absent tensor files were not rehashed'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.data_dir.resolve()):
        raise ValueError('Use a new report path outside the source data directory')
    report = run(args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'failed_checks': report.get('failed_checks', []),
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
