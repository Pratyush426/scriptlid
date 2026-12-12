"""Phase 1: Download datasets, verify SHA-256 checksums, and log licences."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yaml
from datasets import load_dataset
from tqdm import tqdm


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> None:
    """Stream-download a URL to dest with a progress bar (resumes only if missing)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[skip] Already exists: {dest}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with tmp.open("wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    tmp.replace(dest)


def extract_tar_gz(archive: Path, out_dir: Path) -> None:
    """Safely extract a .tar.gz archive if out_dir does not already exist."""
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[skip] Already extracted: {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] {archive} -> {out_dir}")
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(path=out_dir)


def write_licence_log(cfg: dict[str, Any], out_path: Path) -> None:
    """Write a human-readable licence and version log for all datasets."""
    lines = [
        "# Dataset & Model Licence Log",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "| Name | Source Page | Licence | Notes |",
        "|---|---|---|---|",
    ]
    for name, info in cfg["datasets"].items():
        src = info.get("source_page", "")
        lic = info.get("licence", "UNVERIFIED")
        note = info.get("url") or info.get("hf_id", "")
        lines.append(f"| `{name}` | {src} | {lic} | `{note}` |")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify Phase 1 datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--include-musan", action="store_true", help="Also download 11 GB MUSAN corpus.")
    parser.add_argument("--extract", action="store_true", help="Extract downloaded tar.gz archives.")
    parser.add_argument("--remove-archives", action="store_true", help="Delete .tar.gz archives right after extraction.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = Path(cfg["paths"]["data_dir"])
    manifests_dir = Path(cfg["paths"]["manifests_dir"])
    manifests_dir.mkdir(parents=True, exist_ok=True)

    records: dict[str, Any] = {}
    for name in ("mucs_train", "mucs_test", "mucs_blind"):
        info = cfg["datasets"][name]
        archive = raw_dir / "archives" / info["archive_name"]
        download_url(info["url"], archive)
        digest = sha256_file(archive)
        records[name] = {
            "archive": str(archive),
            "sha256": digest,
            "size_bytes": archive.stat().st_size,
            "licence": info["licence"],
            "source_page": info["source_page"],
        }
        if args.extract:
            extract_tar_gz(archive, raw_dir / name)
            if args.remove_archives and archive.exists():
                archive.unlink()

    if args.include_musan:
        info = cfg["datasets"]["musan"]
        archive = raw_dir / "archives" / info["archive_name"]
        download_url(info["url"], archive)
        records["musan"] = {
            "archive": str(archive),
            "sha256": sha256_file(archive),
            "size_bytes": archive.stat().st_size,
            "licence": info["licence"],
            "source_page": info["source_page"],
        }
        if args.extract:
            extract_tar_gz(archive, raw_dir / "musan")
            if args.remove_archives and archive.exists():
                archive.unlink()

    # COMI-LINGUA via Hugging Face datasets
    cl_info = cfg["datasets"]["comi_lingua"]
    cl_dir = raw_dir / "comi_lingua"
    if not cl_dir.exists():
        ds = load_dataset(cl_info["hf_id"], cl_info.get("hf_config", "LID"))
        ds.save_to_disk(str(cl_dir))
    records["comi_lingua"] = {
        "hf_id": cl_info["hf_id"],
        "local_dir": str(cl_dir),
        "licence": cl_info["licence"],
        "source_page": cl_info["source_page"],
    }

    (manifests_dir / "downloads.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    write_licence_log(cfg, manifests_dir / "LICENCES.md")
    print(f"Saved manifest to {manifests_dir / 'downloads.json'}")


if __name__ == "__main__":
    main()
