"""Download BIRD Mini-Dev (SQLite) and the HotpotQA distractor dev set into data/.

Run from the repository root:

    python -m pipelines.download_data             # download, keep only what the project uses
    python -m pipelines.download_data --prune     # tidy a download made before pruning existed
    python -m pipelines.download_data --keep-all  # keep the MySQL/PostgreSQL dumps too

The raw data is ignored by git (see .gitignore); only the sampled files are committed.
See data/README.md for the layout.
"""
import argparse
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

BIRD_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"
BIRD_DIR = Path("data/bird")
HOTPOT_FILE = Path("data/hotpot/hotpot_dev_distractor_v1.json")
# The BIRD zip ships the same databases as MySQL and PostgreSQL dumps (about 1.9 GB).
# The project only uses SQLite, so these are removed unless --keep-all is given.
UNUSED_BIRD_DIRS = ("MINIDEV_mysql", "MINIDEV_postgresql")


def prune_unused(bird_dir=BIRD_DIR):
    """Delete the MySQL/PostgreSQL dumps under bird_dir/minidev. Returns the removed paths."""
    removed = []
    for name in UNUSED_BIRD_DIRS:
        path = Path(bird_dir) / "minidev" / name
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(path)
    return removed


def download_bird(keep_all=False):
    if (BIRD_DIR / "minidev" / "MINIDEV" / "mini_dev_sqlite.json").exists():
        print("BIRD already downloaded")
        return
    BIRD_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = Path("minidev.zip")
    print("Downloading BIRD Mini-Dev (about 760 MB)...")
    urllib.request.urlretrieve(BIRD_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(BIRD_DIR)
    zip_path.unlink()
    if not keep_all:
        for path in prune_unused():
            print("removed unused", path)
    print("BIRD ready in", BIRD_DIR)


def download_hotpot():
    # The original CMU host was unreachable when we tried it, so we use the
    # Hugging Face copy of the same dataset. Its ID field is "id", not "_id".
    if HOTPOT_FILE.exists():
        print("HotpotQA already downloaded")
        return
    from datasets import load_dataset

    HOTPOT_FILE.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    json.dump([dict(x) for x in ds], open(HOTPOT_FILE, "w"))
    print("HotpotQA ready:", len(ds), "questions")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download BIRD Mini-Dev and HotpotQA into data/.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--prune", action="store_true",
                       help="only delete the unused MySQL/PostgreSQL dumps from an existing download")
    group.add_argument("--keep-all", action="store_true",
                       help="keep the MySQL/PostgreSQL dumps that come in the BIRD zip")
    args = parser.parse_args(argv)
    if args.prune:
        removed = prune_unused()
        for path in removed:
            print("removed unused", path)
        if not removed:
            print("nothing to prune")
        return
    download_bird(keep_all=args.keep_all)
    download_hotpot()


if __name__ == "__main__":
    main()
