#!/usr/bin/env python3
"""The bulk files: not in git, on the NREC archive, pinned by a manifest that is in git.

    python bulk_files.py list                 # what counts as bulk, and what is on disk
    python bulk_files.py manifest             # (re)write BULK_MANIFEST.txt from disk
    python bulk_files.py verify               # disk against the manifest
    python bulk_files.py push                 # disk -> NREC (add-only; re-push is a no-op)
    python bulk_files.py pull [PREFIX ...]    # NREC -> disk, then verify

Until December 2026 this repository used git LFS, and its history held 36 GB of LFS objects
against GitHub's quota. LFS is gone: small data files are plain git, and the few large ones are
*bulk*. Their bytes live on the NREC archive (``demokratibasen-data``, see the Finetune
project's ``docs/claude/data-storage.md`` for the three aliases and why the add-only one cannot
overwrite) and their *identity* lives here: ``BULK_MANIFEST.txt`` lists every bulk file with
its size and sha256, so ``pull`` + ``verify`` reproduces the state on any machine.

What is bulk is decided by :data:`BULK_PATTERNS` alone; ``.gitignore`` carries the same patterns
so git never sees the files. Same tool as ``checkpoint_selection/scripts/bulk_files.py`` in
Demokratibasen-Evaluate.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
MANIFEST = REPO_ROOT / "BULK_MANIFEST.txt"

#: Repo-relative glob patterns (``**`` = any depth). Keep in step with .gitignore.
BULK_PATTERNS = (
    "case_documents_summary/baseline/baseline_case_documents.jsonl",
    "case_documents_summary/cleaning_preprocessing/baseline_case_documents_cleaned.jsonl",
)

NREC_READ = "demokratibasen-data"
NREC_ADD = "demokratibasen-data-add"
#: Under the rrsync root. ``EvaluationDatasets`` exists on the archive; the rest is created
#: by staging the full path locally and syncing into that existing parent (rsync only makes
#: the last path component itself, and the add key cannot run mkdir).
NREC_PARENT = "EvaluationDatasets"
NREC_PREFIX = f"{NREC_PARENT}/UiBIde/RepoBulk"


def _matches(rel: str) -> bool:
    for pat in BULK_PATTERNS:
        # fnmatch has no '**'; treat it as 'anything, any depth' by matching the pattern with
        # '**/' removed against the path and against every suffix of it.
        head, _, tail = pat.partition("**/")
        if not tail:
            if fnmatch.fnmatch(rel, pat):
                return True
            continue
        if rel.startswith(head) and fnmatch.fnmatch(os.path.basename(rel), tail.split("/")[-1]):
            rest = rel[len(head):]
            parts = rest.split("/")
            tail_parts = tail.split("/")
            if len(parts) >= len(tail_parts) and all(fnmatch.fnmatch(p, t) for p, t in zip(parts[-len(tail_parts):], tail_parts)):
                return True
    return False


def bulk_on_disk() -> list[str]:
    roots = sorted({pat.split("/")[0] for pat in BULK_PATTERNS})
    out = []
    for root in roots:
        for p in (REPO_ROOT / root).rglob("*"):
            if p.is_file():
                rel = p.relative_to(REPO_ROOT).as_posix()
                if _matches(rel):
                    out.append(rel)
    return sorted(out)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest() -> dict[str, tuple[int, str]]:
    if not MANIFEST.is_file():
        return {}
    out = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        digest, size, rel = line.split("\t")
        out[rel] = (int(size), digest)
    return out


def write_manifest(files: list[str]) -> None:
    lines = [
        "# Bulk files of this repository: sha256, bytes, repo-relative path. Written by",
        "# bulk_files.py manifest; the bytes live on the NREC archive under",
        f"# {NREC_PREFIX}/objects/<sha256>/<basename>. `bulk_files.py pull` restores them, `verify` checks them.",
    ]
    for rel in files:
        p = REPO_ROOT / rel
        lines.append(f"{sha256(p)}\t{p.stat().st_size}\t{rel}")
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cmd_list(_: argparse.Namespace) -> int:
    files = bulk_on_disk()
    total = sum((REPO_ROOT / f).stat().st_size for f in files)
    for f in files:
        print(f"{(REPO_ROOT / f).stat().st_size:>12}  {f}")
    print(f"{len(files)} bulk files, {total / 1e6:.1f} MB on disk", file=sys.stderr)
    return 0


def cmd_manifest(_: argparse.Namespace) -> int:
    files = bulk_on_disk()
    write_manifest(files)
    print(f"wrote {MANIFEST.relative_to(REPO_ROOT)}: {len(files)} files", file=sys.stderr)
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    manifest = read_manifest()
    if not manifest:
        sys.exit("no manifest")
    prefixes = tuple(args.prefix) if getattr(args, "prefix", None) else None
    bad = missing = ok = 0
    for rel, (size, digest) in sorted(manifest.items()):
        if prefixes and not rel.startswith(prefixes):
            continue
        p = REPO_ROOT / rel
        if not p.is_file():
            missing += 1
            print(f"MISSING  {rel}")
            continue
        if p.stat().st_size != size or sha256(p) != digest:
            bad += 1
            print(f"DIFFERS  {rel}")
            continue
        ok += 1
    extra = [f for f in bulk_on_disk() if f not in manifest and (not prefixes or f.startswith(prefixes))]
    for f in extra:
        print(f"UNLISTED {f}   (on disk, not in the manifest: run `manifest` and commit it)")
    print(f"{ok} ok, {missing} missing, {bad} differ, {len(extra)} unlisted", file=sys.stderr)
    return 0 if not (missing or bad or extra) else 1


def _rsync(args: list[str]) -> int:
    print("+ rsync " + " ".join(args), file=sys.stderr)
    return subprocess.call(["rsync", *args])


def _object_name(digest: str, rel: str) -> str:
    """Where a file's bytes live on the archive: content-addressed, so the add-only key
    (which can never overwrite) is never asked to. Same bytes, same object, a re-push is a
    no-op; a judgment file that grew on resume is a new object, and the manifest of every
    commit still points at the bytes that commit's analyses read."""
    return f"objects/{digest}/{os.path.basename(rel)}"


def cmd_push(args: argparse.Namespace) -> int:
    manifest = read_manifest()
    if not manifest:
        sys.exit("no manifest: run `manifest` first, commit it, then push")
    if cmd_verify(argparse.Namespace(prefix=None)):
        sys.exit("disk does not match the manifest; not pushing")
    stage = REPO_ROOT / ".bulk_stage"
    if stage.exists():
        shutil.rmtree(stage)
    below = Path(NREC_PREFIX).relative_to(NREC_PARENT)
    for rel, (_, digest) in manifest.items():
        dst = stage / below / _object_name(digest, rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():                   # identical bytes under two paths are one object
            os.link(REPO_ROOT / rel, dst)      # hard link: no copy, no extra disk
    try:
        # One connection, one rsync: the archive's sshd penalises connection storms.
        return _rsync(["-a", "--no-links", "--info=stats1", str(stage) + "/", f"{NREC_ADD}:{NREC_PARENT}/"])
    finally:
        shutil.rmtree(stage)


def cmd_pull(args: argparse.Namespace) -> int:
    manifest = read_manifest()
    if not manifest:
        sys.exit("no manifest")
    prefixes = tuple(args.prefix) if args.prefix else None
    wanted = {rel: d for rel, (_, d) in manifest.items() if not prefixes or rel.startswith(prefixes)}
    stage = REPO_ROOT / ".bulk_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    listing = stage / "objects.txt"
    listing.write_text("".join(f"{_object_name(d, rel)}\n" for rel, d in wanted.items()), encoding="utf-8")
    try:
        rc = _rsync(["-a", "--files-from", str(listing), "--info=stats1", f"{NREC_READ}:{NREC_PREFIX}/", str(stage) + "/"])
        if rc:
            return rc
        for rel, d in wanted.items():
            src = stage / _object_name(d, rel)
            dst = REPO_ROOT / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return cmd_verify(argparse.Namespace(prefix=args.prefix))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    sub.add_parser("manifest").set_defaults(fn=cmd_manifest)
    v = sub.add_parser("verify"); v.add_argument("prefix", nargs="*"); v.set_defaults(fn=cmd_verify)
    sub.add_parser("push").set_defaults(fn=cmd_push)
    pl = sub.add_parser("pull"); pl.add_argument("prefix", nargs="*", help="repo-relative path prefixes, e.g. case_documents_summary/baseline"); pl.set_defaults(fn=cmd_pull)
    args = p.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
