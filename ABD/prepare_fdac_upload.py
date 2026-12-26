"""Package only the 140 × 90 MAT input windows used by frozen FDAC."""

import argparse
from io import BytesIO
from pathlib import Path
import re
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from scipy.io import loadmat, savemat

from v41_runner import FULL

ARCHIVE = "fdac_rest_mdd_roi90.zip"
RAW_ARCHIVE = "raw.zip"
MAT_NAME = re.compile(r"ROISignals_S0*(\d+)-(1|2)-(\d+)\.mat", re.IGNORECASE)


def build(raw, destination):
    files = []
    for p in sorted(raw.rglob("ROISignals_*.mat")):
        match = MAT_NAME.fullmatch(p.name)
        if match and f"S{int(match[1])}" in FULL:
            files.append(p)
    if not files or len({p.name for p in files}) != len(files):
        raise ValueError("No eligible files found, or duplicate MAT filenames")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        temp = Path(temp_dir) / destination.name
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            for p in files:
                raw = loadmat(p, variable_names=["ROISignals"])["ROISignals"]
                if raw.ndim != 2 or raw.shape[0] < 140 or raw.shape[1] < 90:
                    raise ValueError("An eligible frozen-site MAT is shorter than 140 × 90")
                buffer = BytesIO()
                savemat(buffer, {"ROISignals": raw[:140, :90]}, do_compression=False)
                archive.writestr(p.name, buffer.getvalue())
        with ZipFile(temp) as archive:
            if archive.testzip() is not None:
                raise ValueError("Generated archive failed CRC")
        temp.replace(destination)
    print(f"{len(files)} input MATs in {destination}, {destination.stat().st_size} bytes", flush=True)


def extract(archive, root):
    with ZipFile(archive) as z:
        names = set()
        selected = []
        raw_archive = archive.name == RAW_ARCHIVE
        for member in (info for info in z.infolist() if not info.is_dir()):
            name = member.filename.rsplit("/", 1)[-1]
            match = MAT_NAME.fullmatch(name)
            if not match or name in names or member.file_size > (16_000_000 if raw_archive else 150_000):
                raise ValueError("Archive must contain only unique REST-meta-MDD MAT files")
            names.add(name)
            if f"S{int(match[1])}" in FULL:
                selected.append((member, name))
        if not selected or sum(info.file_size for info, _ in selected) > 8_000_000_000:
            raise ValueError("FDAC archive is empty or exceeds the extraction size limit")
        for member, name in selected:
            with z.open(member) as source, (root / name).open("xb") as target:
                copyfileobj(source, target, length=1024 * 1024)
        print(f"Extracted {len(selected)} frozen-cohort MAT candidates from {archive.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "raw")
    parser.add_argument("--output", type=Path, default=Path("private_data") / ARCHIVE)
    args = parser.parse_args()
    build(args.raw, args.output)
