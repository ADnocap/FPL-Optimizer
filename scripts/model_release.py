#!/usr/bin/env python3
"""Publish the model of record as a GitHub release, and fetch it where it is missing.

``models/`` is gitignored and lives only on the PCs, so a cloud session used to
train a stand-in model (gameweek 14 of 2026-27: it rated defenders a point too
high and a defender was captained). The model of record is now published after
every retrain and fetched by any machine that does not have it::

    python scripts/model_release.py publish      # after a retrain, on the PC that trained it
    python scripts/model_release.py fetch        # cloud session or a fresh clone
    python scripts/model_release.py status       # is the model on disk the published one?

``publish`` zips ``models/prod_2026-27`` (file order and timestamps fixed, so the
same model gives the same archive), uploads it with the GitHub CLI to a release
tagged ``model-<training date>`` and writes ``MODEL_OF_RECORD.json`` (tag, URL,
SHA-256, training time, holdout scores). Commit and push that file: it is what
``fetch`` reads. ``fetch`` downloads the archive from the public release URL (no
login), checks the SHA-256, and swaps it in (an existing model moves to
``.prev``). Nothing here needs the FPL login or the Odds API key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "prod_2026-27"
MANIFEST = REPO_ROOT / "MODEL_OF_RECORD.json"
GITHUB_REPO = "ADnocap/FPL-Optimizer"
_ZIP_DATE = (2026, 1, 1, 0, 0, 0)  # fixed, so the archive depends only on the files


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PRIVATE_SUFFIXES = {".log", ".tmp"}
_LOCAL_PATH_MARKERS = (b":\\Users\\", b":/Users/", b"/home/", b"OneDrive")


def _has_local_path(p: Path) -> bool:
    """True when a small text file (JSON) of the model quotes a path of this machine."""
    if p.suffix.lower() not in {".json", ".txt", ".md", ".yaml", ".yml"}:
        return False
    data = p.read_bytes()
    return any(m in data or m.replace(b"\\", b"\\\\") in data for m in _LOCAL_PATH_MARKERS)


def build_archive(model_dir: Path, out_zip: Path) -> str:
    """Zip *model_dir* reproducibly (sorted paths, fixed timestamps); return its SHA-256."""
    if not (model_dir / "metadata.json").exists():
        raise SystemExit(f"{model_dir} is not a model directory (no metadata.json)")
    # Logs stay on the PC: a training log quotes local paths, and the archive is public.
    files = sorted(p for p in model_dir.rglob("*")
                   if p.is_file() and p.suffix.lower() not in PRIVATE_SUFFIXES)
    leaks = [p.relative_to(model_dir).as_posix() for p in files if _has_local_path(p)]
    if leaks:
        raise SystemExit(f"local paths found in {leaks}: the archive is public, nothing built")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            info = zipfile.ZipInfo(p.relative_to(model_dir).as_posix(), date_time=_ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, p.read_bytes())
    return sha256_of(out_zip)


def install_archive(zip_path: Path, model_dir: Path, sha256: str | None = None) -> None:
    """Unpack *zip_path* into *model_dir* through a staging dir; an existing model moves to .prev."""
    if sha256 and sha256_of(zip_path) != sha256:
        raise SystemExit(f"{zip_path}: SHA-256 does not match the manifest; nothing installed")
    staging = model_dir.with_name(model_dir.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise SystemExit(f"unsafe path in archive: {name}")
        z.extractall(staging)
    if not (staging / "metadata.json").exists():
        raise SystemExit("archive holds no metadata.json; nothing installed")
    if model_dir.exists():
        prev = model_dir.with_name(model_dir.name + ".prev")
        if prev.exists():
            shutil.rmtree(prev)
        model_dir.rename(prev)
    staging.rename(model_dir)


def model_summary(model_dir: Path) -> dict:
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    out = {
        "kind": meta.get("kind"),
        "trained_utc": meta.get("trained_utc"),
        "current_season": meta.get("current_season"),
        "current_season_gws": meta.get("current_season_gws"),
        "n_features": meta.get("n_features"),
    }
    report = model_dir / "training_report.json"
    if report.exists():
        r = json.loads(report.read_text(encoding="utf-8"))
        out["holdout_gw_spearman"] = {k.split("_")[-1]: round(v["gw_spearman"], 4)
                                      for k, v in r.items() if k.startswith("eval") and "gw_spearman" in v}
    return out


def local_matches_manifest(model_dir: Path = DEFAULT_MODEL_DIR, manifest: Path = MANIFEST) -> bool | None:
    """True/False: the model on disk is / is not the published one; None: nothing to compare."""
    if not manifest.exists() or not (model_dir / "metadata.json").exists():
        return None
    published = json.loads(manifest.read_text(encoding="utf-8")).get("trained_utc")
    local = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8")).get("trained_utc")
    return published == local


def cmd_publish(args: argparse.Namespace) -> None:
    summary = model_summary(args.model_dir)
    if not summary["trained_utc"]:
        raise SystemExit("metadata.json has no trained_utc")
    tag = args.tag or f"model-{summary['trained_utc'][:10]}"
    asset = f"{args.model_dir.name}.zip"
    out_zip = REPO_ROOT / "runs" / "model_release" / asset
    digest = build_archive(args.model_dir, out_zip)
    size_mb = out_zip.stat().st_size / 1e6
    gws = summary.get("current_season_gws") or []
    notes = (f"Model of record for the live season ({summary['kind']}, {summary['n_features']} features), "
             f"trained {summary['trained_utc']} on the complete seasons plus {summary['current_season']} "
             f"gameweeks {gws[0] if gws else '-'} to {gws[-1] if gws else '-'}. "
             f"Per-gameweek Spearman on the holdouts: {summary.get('holdout_gw_spearman', {})}. "
             f"Install with `python scripts/model_release.py fetch`. SHA-256 {digest}.")
    print(f"{asset}: {size_mb:.1f} MB, sha256 {digest}")
    if args.dry_run:
        print(f"dry run: would publish as release {tag}")
        return
    exists = subprocess.run(["gh", "release", "view", tag, "--repo", GITHUB_REPO],
                            capture_output=True, text=True).returncode == 0
    if exists:
        subprocess.run(["gh", "release", "upload", tag, str(out_zip), "--repo", GITHUB_REPO, "--clobber"],
                       check=True)
        subprocess.run(["gh", "release", "edit", tag, "--repo", GITHUB_REPO, "--notes", notes], check=True)
    else:
        subprocess.run(["gh", "release", "create", tag, str(out_zip), "--repo", GITHUB_REPO,
                        "--title", f"Model of record, trained {summary['trained_utc'][:10]}",
                        "--notes", notes, "--latest=false"], check=True)
    manifest = {"tag": tag, "asset": asset,
                "url": f"https://github.com/{GITHUB_REPO}/releases/download/{tag}/{asset}",
                "sha256": digest, "size_bytes": out_zip.stat().st_size, **summary}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"published {tag}; {MANIFEST.name} written: commit and push it")


def cmd_fetch(args: argparse.Namespace) -> None:
    if not MANIFEST.exists():
        raise SystemExit(f"{MANIFEST.name} is missing: nothing has been published")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if local_matches_manifest(args.model_dir) and not args.force:
        print(f"{args.model_dir} is already the published model (trained {manifest['trained_utc']})")
        return
    tmp = REPO_ROOT / "runs" / "model_release" / ("fetched_" + manifest["asset"])
    tmp.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {manifest['url']} ({manifest['size_bytes'] / 1e6:.1f} MB)")
    req = urllib.request.Request(manifest["url"], headers={"User-Agent": "fpl-optimizer"})
    with urllib.request.urlopen(req, timeout=300) as r, tmp.open("wb") as f:
        shutil.copyfileobj(r, f)
    install_archive(tmp, args.model_dir, manifest["sha256"])
    print(f"installed the model of record trained {manifest['trained_utc']} into {args.model_dir}")


def cmd_status(args: argparse.Namespace) -> None:
    same = local_matches_manifest(args.model_dir)
    if same is None:
        print("nothing to compare (no manifest or no model on disk)")
    elif same:
        print("the model on disk is the published model of record")
    else:
        print("the model on disk is NOT the published one: publish it (after a retrain) or fetch it")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, func in (("publish", cmd_publish), ("fetch", cmd_fetch), ("status", cmd_status)):
        sp = sub.add_parser(name)
        sp.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
        sp.set_defaults(func=func)
        if name == "publish":
            sp.add_argument("--tag", default=None, help="release tag (default model-<training date>)")
            sp.add_argument("--dry-run", action="store_true", help="build the archive, upload nothing")
        if name == "fetch":
            sp.add_argument("--force", action="store_true", help="download even if the model matches")
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
