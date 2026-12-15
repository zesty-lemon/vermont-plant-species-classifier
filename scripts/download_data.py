"""
Download the iNaturalist 2021 images and annotations used by this project.

Downloads into the data directory one level above the project root (../data):

    ../data/2021_train/                         training images
    ../data/2021_valid/                         validation images
    ../data/2021_train_annotations/train.json   training annotations (GPS coordinates)
    ../data/2021_valid_annotations/val.json     validation annotations

Splits that are already present are skipped, so the script is safe to re-run.
The full download is large (~230 GB) and takes several hours; run it in the
background while doing other work.

Usage (from the project root):
    python -m scripts.download_data              # 2021_train + 2021_valid
    python -m scripts.download_data --mini       # also download 2021_train_mini
"""
import argparse
import sys
from pathlib import Path

from torchvision.datasets import INaturalist
from torchvision.datasets.utils import download_and_extract_archive

# Allow running as a plain script as well as with `python -m`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import constants as c  # noqa: E402

ANNOTATION_URL = "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/{name}.json.tar.gz"

# dataset version -> annotation file name inside the archive
ANNOTATION_FILES = {
    c.FULL_DATASET: "train",
    c.VAL_DATASET: "val",
    c.MINI_DATASET: "train_mini",
}


def download_images(data_dir: Path, version: str) -> None:
    """Download and extract one split's images to data_dir/<version> (skipped if present)."""
    print(f"------ Images: {version} ------")
    INaturalist(root=str(data_dir), version=version, target_type="full", download=True)


def download_annotations(data_dir: Path, version: str) -> None:
    """Download and extract one split's annotation JSON to data_dir/<version>_annotations/."""
    name = ANNOTATION_FILES[version]
    target_dir = data_dir / f"{version}_annotations"
    if (target_dir / f"{name}.json").exists():
        print(f"------ Annotations: {version} (already present) ------")
        return

    print(f"------ Annotations: {version} ------")
    download_and_extract_archive(ANNOTATION_URL.format(name=name),
                                 download_root=str(target_dir),
                                 remove_finished=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download iNaturalist 2021 data for the species classifier.")
    parser.add_argument("--mini", action="store_true", help="also download the 2021_train_mini split")
    parser.add_argument("--data-dir", type=Path, default=c.LOCAL_DATA_DIR,
                        help=f"where to store the data (default: {c.LOCAL_DATA_DIR})")
    args = parser.parse_args()

    versions = [c.FULL_DATASET, c.VAL_DATASET]
    if args.mini:
        versions.append(c.MINI_DATASET)

    data_dir = args.data_dir.resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading to {data_dir}")

    for version in versions:
        download_images(data_dir, version)
        download_annotations(data_dir, version)

    print("------ Download complete ------")


if __name__ == "__main__":
    main()
