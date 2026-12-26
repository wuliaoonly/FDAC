"""Prepare the pinned upstream files for the FDSyn-GNN and BiGRU baselines."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from train_fdsyn import HERE, REVISION, UPSTREAM_FILES, fetch_upstream, upstream_modules


def install(source):
    upstream_modules(source)
    files = {}
    for relative in UPSTREAM_FILES:
        content = (source / relative).read_bytes()
        files[HERE / "upstream-fdsyn" / relative] = content
        files[HERE / f"fdac_b08_upstream_{Path(relative).name}"] = content

    for path, content in files.items():
        if path.exists() and path.read_bytes().replace(b"\r\n", b"\n") != content.replace(b"\r\n", b"\n"):
            raise FileExistsError(f"Different local file already exists: {path}")
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(content)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Existing checkout of the pinned upstream revision")
    args = parser.parse_args()
    if args.source:
        install(args.source)
    else:
        with TemporaryDirectory(prefix="fdsyn-upstream-") as temp:
            source = Path(temp)
            fetch_upstream(source)
            install(source)
    print(f"FDSyn-GNN upstream ready at revision {REVISION}")


if __name__ == "__main__":
    main()
