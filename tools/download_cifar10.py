"""Download the official CIFAR-10 Python archive and cache individual gzipped batches."""
import argparse
import gzip
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
BATCH_FILES = (
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
    "data_batch_5",
    "test_batch",
)


def download_cifar10(target_dir: Path, force: bool = False) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((target_dir / f"{name}.gz").exists() for name in BATCH_FILES):
        print(f"CIFAR-10 batches already present in {target_dir}")
        return

    with tempfile.TemporaryDirectory() as tmp:
        archive_path = Path(tmp) / "cifar-10-python.tar.gz"
        print(f"Downloading {CIFAR10_URL} ...")
        urllib.request.urlretrieve(CIFAR10_URL, archive_path)
        with tarfile.open(archive_path, "r:gz") as tar:
            for name in BATCH_FILES:
                member = tar.getmember(f"cifar-10-batches-py/{name}")
                src = tar.extractfile(member)
                if src is None:
                    raise RuntimeError(f"Missing {name} in CIFAR-10 archive")
                dest = target_dir / f"{name}.gz"
                with src, gzip.open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        print(f"Saved {len(BATCH_FILES)} gzipped batches to {target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Redownload even if cached files exist.")
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    download_cifar10(repo_root / "data_cache" / "cifar10", force=args.force)


if __name__ == "__main__":
    main()
