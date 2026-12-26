#!/usr/bin/env python
"""Extract the preregistered AAL90 FC representation from fMRIPrep outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import image, signal
from nilearn.maskers import NiftiLabelsMasker


ROOT = Path(__file__).resolve().parents[1]
MOTION = ["trans_x", "trans_y", "trans_z", "rot_x", "rot_y", "rot_z"]


def confound_columns(frame: pd.DataFrame) -> list[str]:
    """Return the frozen REST-meta-MDD-compatible nuisance model.

    Friston-24 contains the six rigid-body parameters, their first
    derivatives, and the squared terms of both sets.  Tissue and global
    signals are added as single mean regressors, matching the documented
    DPARSF source preprocessing as closely as fMRIPrep permits.
    """
    columns: list[str] = []
    for base in MOTION:
        derivative = f"{base}_derivative1"
        columns.extend(
            [base, derivative, f"{base}_power2", f"{derivative}_power2"]
        )
    columns.extend(["white_matter", "csf", "global_signal"])
    missing = [col for col in columns if col not in frame]
    if missing:
        raise ValueError(f"missing preregistered confounds: {missing}")
    return columns


def motion_qc(frame: pd.DataFrame) -> tuple[np.ndarray, float, int]:
    fd = frame["framewise_displacement"].to_numpy(dtype=float)
    mean_fd = float(np.nanmean(fd))
    bad = np.nan_to_num(fd, nan=0.0) > 0.5
    for column in frame:
        if column.startswith("non_steady_state_outlier"):
            bad |= frame[column].to_numpy(dtype=float) > 0.0
    keep = np.flatnonzero(~bad)
    return keep, mean_fd, int(bad.sum())


def fisher_fc_features(timeseries: np.ndarray) -> np.ndarray:
    if timeseries.ndim != 2 or timeseries.shape[1] != 90:
        raise ValueError(f"expected (time, 90), got {timeseries.shape}")
    correlation = np.corrcoef(timeseries, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    correlation = np.clip(correlation, -0.999999, 0.999999)
    upper = correlation[np.triu_indices(90, 1)]
    return np.arctanh(upper).astype(np.float32)


def _participants(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def extract(
    bids_dir: Path,
    derivatives_dir: Path,
    atlas_path: Path,
) -> tuple[dict, dict]:
    rows = _participants(bids_dir / "participants.tsv")
    atlas = nib.load(atlas_path)
    records = []
    excluded = []
    for row in rows:
        subject = row["participant_id"]
        func_dir = derivatives_dir / subject / "func"
        bolds = sorted(
            func_dir.glob(
                f"{subject}_task-rest_space-MNI152NLin6Asym_res-2_desc-preproc_bold.nii.gz"
            )
        )
        confounds = sorted(func_dir.glob(f"{subject}_task-rest_desc-confounds_timeseries.tsv"))
        if len(bolds) != 1 or len(confounds) != 1:
            raise FileNotFoundError(
                f"{subject}: expected one BOLD and one confounds file; "
                f"got {len(bolds)}, {len(confounds)}"
            )
        bold = nib.load(bolds[0])
        if bold.shape[-1] != 100:
            raise ValueError(f"{subject}: expected 100 volumes, got {bold.shape[-1]}")
        table = pd.read_csv(confounds[0], sep="\t")
        if len(table) != 100:
            raise ValueError(f"{subject}: confound rows {len(table)} != 100")
        keep, mean_fd, n_scrubbed = motion_qc(table)
        reasons = []
        if mean_fd > 0.2:
            reasons.append("mean_fd_gt_0.2")
        if len(keep) < 80:
            reasons.append("retained_frames_lt_80")
        if reasons:
            excluded.append(
                {
                    "subject_id": subject,
                    "group": row["group"],
                    "mean_fd": mean_fd,
                    "retained_frames": int(len(keep)),
                    "reasons": reasons,
                }
            )
            continue

        labels = image.resample_to_img(
            atlas,
            bold,
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        present = np.unique(np.asarray(labels.dataobj))
        if not np.array_equal(present, np.arange(91)):
            raise ValueError(f"{subject}: resampled atlas lost labels: {present}")
        masker = NiftiLabelsMasker(
            labels_img=labels,
            background_label=0,
            strategy="mean",
            resampling_target=None,
            standardize=False,
        )
        raw = masker.fit_transform(bold)
        nuisance = table[confound_columns(table)].fillna(0.0).to_numpy(dtype=float)
        cleaned = signal.clean(
            raw,
            confounds=nuisance,
            sample_mask=keep,
            detrend=True,
            standardize="zscore_sample",
            low_pass=0.10,
            high_pass=0.01,
            t_r=2.5,
            ensure_finite=True,
        )
        records.append(
            {
                "subject_id": subject,
                "y": 1 if row["group"] == "depr" else 0,
                "group": row["group"],
                "icd10": row["ICD-10"],
                "age": float(row["age"]),
                "sex": row["gender"],
                "mean_fd": mean_fd,
                "scrubbed_frames": n_scrubbed,
                "retained_frames": int(len(keep)),
                "features": fisher_fc_features(cleaned),
            }
        )

    if not records:
        raise RuntimeError("no subject passed external preprocessing/QC")
    arrays = {
        "X": np.stack([item.pop("features") for item in records]).astype(np.float32),
        "subject_id": np.asarray([item["subject_id"] for item in records]),
        "y": np.asarray([item["y"] for item in records], dtype=np.int64),
        "icd10": np.asarray([item["icd10"] for item in records]),
        "age": np.asarray([item["age"] for item in records], dtype=np.float32),
        "sex": np.asarray([item["sex"] for item in records]),
        "mean_fd": np.asarray([item["mean_fd"] for item in records], dtype=np.float32),
        "retained_frames": np.asarray(
            [item["retained_frames"] for item in records], dtype=np.int64
        ),
    }
    group_counts = {
        "depression": int(arrays["y"].sum()),
        "control": int((arrays["y"] == 0).sum()),
    }
    audit = {
        "representation": "AAL90 full-valid-session Pearson Fisher upper triangle",
        "shape": list(arrays["X"].shape),
        "qc": {
            "fd_censor_threshold_mm": 0.5,
            "mean_fd_exclusion_threshold_mm": 0.2,
            "minimum_retained_frames": 80,
            "passed": len(records),
            "excluded": len(excluded),
            "passed_groups": group_counts,
            "excluded_subjects": excluded,
        },
        "denoising": {
            "motion": "Friston-24 (6 rigid-body, derivatives, and both squared)",
            "tissue": ["white_matter", "csf"],
            "global_signal_regression": True,
            "cosine_high_pass_terms": False,
            "band_pass_hz": [0.01, 0.10],
            "detrend": True,
            "standardize": "zscore_sample",
            "compatibility_target": "REST-meta-MDD standardized DPARSF ROI signals",
            "contract_revision": "2026-08-05-pre-outcome-r1",
        },
        "external_outcomes_evaluated": False,
    }
    return arrays, audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract preregistered external AAL90 FC")
    parser.add_argument(
        "--bids-dir",
        default=str(ROOT / "data" / "external" / "openneuro_ds002748"),
    )
    parser.add_argument(
        "--derivatives-dir",
        default=str(ROOT / "outputs" / "external_ds002748" / "fmriprep"),
    )
    parser.add_argument(
        "--atlas", default=str(ROOT / "data" / "atlas" / "AAL90_labels.nii.gz")
    )
    parser.add_argument(
        "--output", default=str(ROOT / "outputs" / "external_ds002748_fc.npz")
    )
    parser.add_argument(
        "--audit", default=str(ROOT / "outputs" / "external_ds002748_fc_audit.json")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arrays, audit = extract(
        Path(args.bids_dir), Path(args.derivatives_dir), Path(args.atlas)
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    audit_path = Path(args.audit)
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f"Saved: {output}")
    print(f"Saved: {audit_path}")


if __name__ == "__main__":
    main()
