"""Materialize the archived evidence in a temporary checkout and verify it."""

from hashlib import file_digest
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile


STUDY = "06_Full_Study_2026-11-17"
HANDOFF = "handoff_2026-10-28"
PROJECT = f"{HANDOFF}/AgentPV_Project_2026-10-28"
ARCHIVED_RUNNER = f"{PROJECT}/scripts/phase2_formal_pilot.py"
EVIDENCE_FILES = {
    "05_Weekly_2026-11-11/v4_prompt_lock.json",
    f"{STUDY}/BUDGET_SHA256.txt",
    f"{STUDY}/full_study_generation_budget.json",
    f"{STUDY}/frozen_fixtures/manifest.json",
    f"{STUDY}/generation_records/cloud/backend_identity.json",
    f"{STUDY}/generation_records/cloud/response_version.json",
    f"{STUDY}/generation_records/local/backend_identity.json",
    f"{PROJECT}/cloud/knowledge_base/documents.json",
    f"{PROJECT}/cloud/knowledge_base/source_metadata.json",
    ARCHIVED_RUNNER,
}
CASE_ID = r"fs-[0-9a-f]{16}"
EVIDENCE_NAME = re.compile(
    rf"{STUDY}/(?:frozen_fixtures/(?:episodes/)?{CASE_ID}\.json|"
    rf"generation_records/(?:cloud|local)/{CASE_ID}__"
    r"(?:two_mechanism_method|unconstrained_generation|no_retrieval_baseline)\.json)"
)
MAX_EVIDENCE_BYTES = 16 * 1024 * 1024


def checked_source(path):
    metadata = path.lstat()
    attributes = getattr(metadata, "st_file_attributes", 0)
    if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"Source path is a reparse point: {path}")
    if not (stat.S_ISREG(metadata.st_mode) or stat.S_ISDIR(metadata.st_mode)):
        raise ValueError(f"Source path is not a regular file or directory: {path}")


def copy_source(root, stage):
    for name in (STUDY, HANDOFF, "verify_release.py"):
        source = root / name
        destination = stage / name
        checked_source(source)
        if source.is_dir():
            for path in source.rglob("*"):
                checked_source(path)
            shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copyfile(source, destination)


def checked_members(archive):
    names = set()
    size = 0
    for entry in archive.infolist():
        name = entry.orig_filename
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if (name != entry.filename or name in names or entry.is_dir()
                or entry.external_attr & 0x10 or mode not in (0, stat.S_IFREG)
                or (name not in EVIDENCE_FILES and EVIDENCE_NAME.fullmatch(name) is None)):
            raise ValueError(f"Unexpected or duplicate archive entry: {name!r}")
        names.add(name)
        size += entry.file_size
        if size > MAX_EVIDENCE_BYTES:
            raise ValueError("Extracted study evidence exceeds the size limit")
        yield entry


def extract_evidence(root, stage):
    evidence_path = root / "study_evidence.zip"
    checksum_path = root / "study_evidence.sha256"
    checksum = checksum_path.read_text(encoding="ascii").split()
    if (not checksum or re.fullmatch(r"[\da-fA-F]{64}", checksum[0]) is None
            or checksum[1:] not in ([], [evidence_path.name], ["*" + evidence_path.name])):
        raise ValueError("Invalid study_evidence.sha256 format")

    with evidence_path.open("rb") as evidence_file:
        if file_digest(evidence_file, "sha256").hexdigest() != checksum[0].lower():
            raise ValueError("study_evidence.zip SHA-256 mismatch")
        evidence_file.seek(0)
        with ZipFile(evidence_file) as archive:
            for entry in checked_members(archive):
                target = stage / entry.filename
                payload = archive.read(entry)
                if target.exists():
                    if target.read_bytes() == payload:
                        continue
                    if entry.filename != ARCHIVED_RUNNER:
                        raise ValueError(f"Evidence conflicts with the source checkout: {entry.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)


def main():
    root = Path(__file__).resolve().parent
    try:
        with TemporaryDirectory(prefix="agentpv-study-") as temporary:
            stage = Path(temporary)
            copy_source(root, stage)
            extract_evidence(root, stage)
            return subprocess.run([sys.executable, "-B", str(stage / "verify_release.py")],
                                  cwd=stage, check=False).returncode
    except (OSError, ValueError, BadZipFile) as error:
        print(f"AgentPV evidence verification failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
