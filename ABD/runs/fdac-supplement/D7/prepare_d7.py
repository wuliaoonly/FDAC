"""Prepare observed ds002748 AAL90 series and frozen D7 interpolation inputs."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import image, signal
from nilearn.maskers import NiftiLabelsMasker
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ABD = HERE.parents[2]
PROJECT = ABD.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT))

from scripts.extract_external_ds002748_fc import confound_columns, motion_qc

BIDS = PROJECT / 'data/external/openneuro_ds002748'
DERIVATIVES = PROJECT / 'outputs/external_ds002748/fmriprep'
ATLAS = PROJECT / 'data/atlas/AAL90_labels.nii.gz'
ATLAS_MANIFEST = ATLAS.with_name('AAL90_labels_manifest.json')
REGISTRATION = PROJECT / '外部验证预注册.md'
EXTRACTOR = PROJECT / 'scripts/extract_external_ds002748_fc.py'
DOI = '10.18112/openneuro.ds002748.v1.0.5'
TR = 2.5
NATIVE_FRAMES = 100
MODEL_FRAMES = 140
SPACE = 'MNI152NLin6Asym_res-2'


def checksum(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def subject_inventory(bids, derivatives):
    with (bids / 'participants.tsv').open(encoding='utf-8-sig', newline='') as stream:
        participants = list(csv.DictReader(stream, delimiter='\t'))
    ids = [row['participant_id'] for row in participants]
    if len(ids) != 72 or len(set(ids)) != len(ids):
        raise ValueError('Expected 72 unique participants from ds002748 v1.0.5')
    if set(derivatives.glob('sub-*/func/*_space-' + SPACE + '_desc-preproc_bold.nii.gz')) != {
        derivatives / subject / 'func' / f'{subject}_task-rest_space-{SPACE}_desc-preproc_bold.nii.gz'
        for subject in ids
    }:
        raise ValueError('Preprocessed BOLD coverage differs from the ds002748 participant inventory')

    records = []
    for row in participants:
        subject = row['participant_id']
        label = {'control': 0, 'depr': 1}[row['group']]
        func = derivatives / subject / 'func'
        prefix = f'{subject}_task-rest'
        bold_path = func / f'{prefix}_space-{SPACE}_desc-preproc_bold.nii.gz'
        sidecar = func / f'{prefix}_space-{SPACE}_desc-preproc_bold.json'
        confound_path = func / f'{prefix}_desc-confounds_timeseries.tsv'
        bold = nib.load(bold_path)
        table = pd.read_csv(confound_path, sep='\t')
        tr = read_json(sidecar).get('RepetitionTime')
        if (bold.ndim != 4 or bold.shape[-1] != NATIVE_FRAMES or len(table) != NATIVE_FRAMES or tr != TR or
                not np.isclose(bold.header.get_zooms()[-1], TR) or bold.header.get_xyzt_units()[1] != 'sec'):
            raise ValueError(f'{subject}: expected 100 BOLD/confound frames and a {TR}-second TR')
        columns = confound_columns(table)
        keep, mean_fd, n_scrubbed = motion_qc(table)
        if not np.isfinite(mean_fd):
            raise ValueError(f'{subject}: invalid mean framewise displacement')
        reasons = []
        if mean_fd > .2:
            reasons.append('mean_fd_gt_0.2')
        if len(keep) < 80:
            reasons.append('retained_frames_lt_80')
        records.append({'subject_id': subject, 'label': label, 'icd10': row['ICD-10'], 'bold': bold_path,
                        'sidecar': sidecar, 'confounds': confound_path, 'nuisance_columns': columns,
                        'nuisance': table[columns].fillna(0.).to_numpy(dtype=float), 'keep': keep,
                        'mean_fd': mean_fd, 'n_scrubbed': n_scrubbed, 'reasons': reasons})
    return records


def resample_cleaned(observed, original_indices):
    """Interpolate on the observed acquisition times with the measured endpoints."""
    times = np.asarray(original_indices, dtype=np.float64) * TR
    if len(times) != len(observed) or len(times) < 2 or not np.all(np.diff(times) > 0):
        raise ValueError('Original retained-frame indices must be strictly increasing')
    grid = np.linspace(times[0], times[-1], MODEL_FRAMES)
    interpolated = np.asarray([np.interp(grid, times, roi) for roi in observed.T], dtype=np.float32)
    if not np.array_equal(interpolated[:, [0, -1]], observed[[0, -1]].T.astype(np.float32)):
        raise FloatingPointError('Linear interpolation changed measured endpoints')
    return interpolated


def prepare_subject(record, atlas):
    file_hashes = {key: checksum(record[key]) for key in ('bold', 'confounds', 'sidecar')}
    if record['reasons']:
        return file_hashes, None, None
    bold = nib.load(record['bold'])
    labels = image.resample_to_img(atlas, bold, interpolation='nearest', force_resample=True, copy_header=True)
    if not np.array_equal(np.unique(np.asarray(labels.dataobj)), np.arange(91)):
        raise ValueError(f"{record['subject_id']}: resampled AAL90 atlas lost a label")
    masker = NiftiLabelsMasker(labels_img=labels, background_label=0, strategy='mean',
                               resampling_target=None, standardize=False, reports=False)
    raw = masker.fit_transform(bold)
    if raw.shape != (NATIVE_FRAMES, 90) or [masker.region_ids_[i] for i in range(90)] != list(range(1, 91)):
        raise ValueError(f"{record['subject_id']}: the extracted ROI column order is incompatible with AAL90")
    cleaned = signal.clean(raw, confounds=record['nuisance'], sample_mask=record['keep'],
                           detrend=True, standardize='zscore_sample', low_pass=.10, high_pass=.01,
                           t_r=TR, ensure_finite=True)
    if cleaned.shape != (len(record['keep']), 90) or not np.isfinite(cleaned).all():
        raise FloatingPointError(f"{record['subject_id']}: denoised rows do not match retained frame indices")
    observed = cleaned.astype(np.float32)
    return file_hashes, observed, resample_cleaned(observed, record['keep'])


def pack(records, answers, description, atlas_info, output):
    outcomes, data, originals, indices, y, ids, inputs = [], [], [], [], [], [], []
    for record, (hashes, observed, model_input) in zip(records, answers, strict=True):
        keep = record['keep']
        subject = record['subject_id']
        outcomes.append({'subject_id': subject, 'label': record['label'], 'icd10': record['icd10'],
                         'mean_fd_mm': record['mean_fd'], 'scrubbed_frames': record['n_scrubbed'],
                         'retained_frames': len(keep), 'retained_first_index': int(keep[0]) if len(keep) else None,
                         'retained_last_index': int(keep[-1]) if len(keep) else None,
                         'eligible': observed is not None, 'exclusion_reasons': '|'.join(record['reasons'])})
        inputs.append({'subject_id': subject, 'sha256': hashes})
        if observed is not None:
            data.append(model_input)
            originals.append(observed)
            indices.append(keep.astype(np.int64))
            y.append(record['label'])
            ids.append(subject)
    if not data:
        raise RuntimeError('No ds002748 subject passed fixed external QC')
    x = np.stack(data)
    y = np.asarray(y, dtype=np.int64)
    ids = np.asarray(ids, dtype=str)
    native_lengths = np.array([len(value) for value in originals], dtype=np.int64)
    example_frame_ends = np.cumsum(np.r_[0, native_lengths])
    counts = np.bincount(y, minlength=2)
    before = np.bincount([record['label'] for record in records], minlength=2)
    np.savez_compressed(output / 'ds002748_aal90_linear140.npz', bold=x, labels=y, subject_ids=ids)
    np.savez_compressed(output / 'ds002748_aal90_observed.npz', observed=np.concatenate(originals),
                        frame_index=np.concatenate(indices), offsets=example_frame_ends, subject_ids=ids)
    with (output / 'ds002748_qc.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(outcomes[0]))
        writer.writeheader()
        writer.writerows(outcomes)
    files = ['ds002748_aal90_linear140.npz', 'ds002748_aal90_observed.npz', 'ds002748_qc.csv']
    provenance = {
        'dataset': 'OpenNeuro ds002748', 'snapshot': '1.0.5', 'doi': DOI,
        'raw_description': read_json(BIDS / 'dataset_description.json'),
        'derivative_description': description, 'image_container_digest': None,
        'space': SPACE, 'native_frames': NATIVE_FRAMES, 'native_tr_seconds': TR,
        'motion_qc': {'framewise_displacement_censor_mm': .5, 'nonsteady_state_censored': True,
                      'mean_framewise_displacement_limit_mm': .2, 'min_retained_frames': 80,
                      'diagnostic_order': ['control', 'depr'], 'counts_before': before.tolist(),
                      'counts_eligible': counts.tolist(), 'min_15_per_group': bool(min(counts) >= 15)},
        'denoising': {'detrend': True, 'standardize': 'zscore_sample', 'filter': 'Butterworth',
                      'band_pass_hz': [.01, .10], 'confounds': records[0]['nuisance_columns'],
                      'coordinate_contract': 'retained frame indices from the preregistered motion_qc mask'},
        'atlas': {'artifact': atlas_info['artifact'], 'sha256': atlas_info['nifti_sha256'],
                  'ordered_labels': atlas_info['labels'], 'resampling': 'nearest', 'roi_reduction': 'voxel mean'},
        'interpolation': {'method': 'per-ROI linear on original retained index times 2.5 seconds',
                          'frames': MODEL_FRAMES, 'grid': 'uniform between first and last retained timestamps',
                          'endpoints_preserved_exactly': True, 'missing_interior_frames_bridged': True,
                          'native_temporal_resolution_increased': False, 'extra_per_scan_v06_preprocessing_applied': False},
        'model_input_fields': {'bold': 'float32 [subject,90,140]', 'labels': 'int64 [subject], 0=control, 1=depr',
                               'subject_ids': 'Unicode [subject]'},
        'observed_fields': {'observed': 'float32 [sum of retained frames,90]', 'frame_index': 'int64 original 0-based volume',
                            'offsets': 'int64 [subject+1], partitioning observed/frame_index in subject_ids order'},
        'outcomes_evaluated': False,
        'prereg_context': 'D7 follows existing motion/ROI/denoising QC. Its dynamic interpolation is an approved adaptation.',
        'dependencies': {name: version(name) for name in ('nibabel', 'nilearn', 'numpy', 'pandas', 'scipy')},
        'source_document_sha256': {path.name: checksum(path) for path in (REGISTRATION, EXTRACTOR, Path(__file__))},
        'input_sha256': inputs,
        'output_sha256': {name: checksum(output / name) for name in files},
    }
    (output / 'ds002748_provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, allow_nan=False, indent=2),
                                                   encoding='utf-8')
    with np.load(output / 'ds002748_aal90_linear140.npz', allow_pickle=False) as saved:
        if (set(saved.files) != {'bold', 'labels', 'subject_ids'} or saved['bold'].dtype != np.float32 or
                saved['bold'].shape != (len(y), 90, MODEL_FRAMES) or not np.isfinite(saved['bold']).all() or
                saved['labels'].dtype != np.int64 or not np.array_equal(saved['labels'], y) or
                not np.array_equal(saved['subject_ids'], ids)):
            raise ValueError('Saved D7 model NPZ does not satisfy the frozen input contract')
    print(f'[D7_READY] {len(y)}/{len(records)} eligible; control={counts[0]} depr={counts[1]}; shape={x.shape}', flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    description = read_json(DERIVATIVES / 'dataset_description.json')
    if (not any(row.get('Name') == 'fMRIPrep' and row.get('Version') == '25.2.5' for row in description['GeneratedBy']) or
            DOI not in {row.get('DOI') for row in description['SourceDatasets']} or
            read_json(BIDS / 'dataset_description.json')['DatasetDOI'] != DOI):
        raise ValueError('The existing derivatives do not match preregistered fMRIPrep and ds002748 versions')
    atlas_info = read_json(ATLAS_MANIFEST)
    if checksum(ATLAS) != atlas_info['nifti_sha256'] or len(atlas_info['labels']) != 90:
        raise ValueError('Frozen AAL90 atlas manifest does not match image')
    atlas = nib.load(ATLAS)
    records = subject_inventory(BIDS, DERIVATIVES)
    print(f'[D7_QC] screened {len(records)} subjects;',
          {label: sum(r['label'] == label and not r['reasons'] for r in records) for label in (0, 1)}, flush=True)
    answers = []
    with threadpool_limits(limits=2), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, answer in enumerate(pool.map(lambda r: prepare_subject(r, atlas), records), start=1):
            answers.append(answer)
            if i % 8 == 0:
                print(f'[D7_PREP] {i}/{len(records)}', flush=True)
    pack(records, answers, description, atlas_info, HERE)


if __name__ == '__main__':
    main()
