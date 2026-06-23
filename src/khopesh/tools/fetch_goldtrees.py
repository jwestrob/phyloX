from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile


TREEFAM_URL = "https://dataverse.harvard.edu/api/access/datafile/11564365"
TREEBASE_URL = "https://dataverse.harvard.edu/api/access/datafile/11564367"

_DOWNLOADS = {
    "treefam": {"url": TREEFAM_URL, "filename": "treefam.pkl"},
    "treebase": {"url": TREEBASE_URL, "filename": "treebase.zip"},
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_sha256_sidecar(path: Path) -> str:
    digest = _sha256_file(path)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return digest


def _download(url: str, dest: Path, force: bool) -> dict[str, object]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        digest = _write_sha256_sidecar(dest)
        return {
            "path": str(dest),
            "size_bytes": int(dest.stat().st_size),
            "sha256": digest,
            "downloaded": False,
        }

    tmp = dest.with_suffix(dest.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) phylox/0.2",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(request) as response, tmp.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    tmp.replace(dest)
    digest = _write_sha256_sidecar(dest)
    return {
        "path": str(dest),
        "size_bytes": int(dest.stat().st_size),
        "sha256": digest,
        "downloaded": True,
    }


def _unpack_treebase(zip_path: Path, raw_root: Path, force: bool) -> dict[str, object]:
    unpack_root = raw_root / "treebase"
    if unpack_root.exists() and force:
        for child in sorted(unpack_root.rglob("*"), reverse=True):
            if child.is_file() or child.is_symlink():
                child.unlink()
            elif child.is_dir():
                child.rmdir()
        if unpack_root.exists():
            unpack_root.rmdir()
    unpack_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(unpack_root)

    seq_dirs = sorted(p for p in unpack_root.rglob("*") if p.is_dir() and p.name.lower() == "sequences")
    tree_dirs = sorted(p for p in unpack_root.rglob("*") if p.is_dir() and p.name.lower() == "trees")
    return {
        "unpacked_root": str(unpack_root),
        "sequence_dirs": [str(p) for p in seq_dirs],
        "tree_dirs": [str(p) for p in tree_dirs],
    }


def fetch_goldtrees(out_dir: Path, downloads: list[str], force: bool) -> dict[str, object]:
    raw_root = out_dir / "raw"
    manifest: dict[str, object] = {"out_dir": str(out_dir), "downloads": {}}

    for name in downloads:
        meta = _DOWNLOADS[name]
        dest_dir = raw_root / name
        dest_path = dest_dir / str(meta["filename"])
        payload = _download(str(meta["url"]), dest_path, force=force)
        if name == "treebase":
            payload["unpack"] = _unpack_treebase(dest_path, raw_root, force=force)
        manifest["downloads"][name] = payload

    manifest_path = out_dir / "fetch_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="phylox-fetch-goldtrees",
        description="Download TreeFam and TreeBASE gold-tree benchmark payloads into a local raw-data layout.",
    )
    parser.add_argument("--out-dir", default="data/goldtrees")
    parser.add_argument("--download", default="treefam,treebase")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    requested = [part.strip().lower() for part in str(args.download).split(",") if part.strip()]
    if not requested:
        raise ValueError("no downloads requested")
    unknown = sorted(set(requested) - set(_DOWNLOADS))
    if unknown:
        raise ValueError(f"unknown download targets: {', '.join(unknown)}")

    payload = fetch_goldtrees(Path(args.out_dir), requested, force=bool(args.force))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
