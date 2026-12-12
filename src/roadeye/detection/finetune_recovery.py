"""학습 장비와 데이터 없이 학습 백업을 확인하고 완료 상태를 복구한다."""

import argparse
import hashlib
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from zipfile import ZipFile

from filelock import FileLock

from .checkpoint import verified_checkpoint
from .night_addon import RELEASE as NIGHT_RELEASE
from .night_addon import check_addition

CHECKPOINTS = tuple(Path("train/weights") / name for name in ("best.pt", "last.pt"))
RUN_KEYS = (
    "run_id",
    "release",
    "manifest_sha256",
    "initial_weights_sha256",
    "training",
    "classes",
)


def archive_digest(value: str) -> str:
    if not re.fullmatch("[0-9a-fA-F]{64}", value):
        raise argparse.ArgumentTypeError("expected a trusted 64-digit ZIP SHA-256")
    return value.lower()


def read_record(archive: Path) -> dict:
    with ZipFile(archive) as bundle:
        return json.loads(bundle.read("run.json"))


def check_run(record: dict, expected: dict) -> None:
    check_addition(record)
    check_addition(expected)
    for key in RUN_KEYS:
        if record[key] != expected[key]:
            raise ValueError(f"resume backup differs in {key}")


def existing_result(
    run_root: Path, resume: Path | None, snapshot: Path | None
) -> Path | None:
    """공개된 결과를 검증한 뒤 같은 실행의 완료 상태를 복구한다."""
    finals = list(run_root.glob("*/final.zip"))
    if not finals:
        return None
    if len(finals) != 1:
        raise ValueError(f"multiple final archives for {run_root.name}: {finals}")
    final = finals[0]
    if resume is None:
        raise ValueError(f"run already finished: {final}")
    # latest.zip의 해시로 별도 파일인 final.zip을 신뢰할 수는 없다.
    if resume.name != final.name or resume.parent.resolve() != final.parent.resolve():
        raise ValueError(f"select {final} with its own trusted --resume-sha256")
    with ZipFile(snapshot) as bundle:
        record = json.loads(bundle.read("run.json"))
        check_addition(record)
        if record["run_id"] != run_root.name or record["status"] not in {
            "completed",
            "early_stopped",
        }:
            raise ValueError(f"final archive does not complete this run: {final}")
        for file in CHECKPOINTS:
            if (
                hashlib.sha256(bundle.read(file.as_posix())).hexdigest()
                != record["checkpoint_sha256"][file.name]
            ):
                raise ValueError(f"final checksum mismatch: {file.name}")
        for file in ("train/results.csv", "train/results.png", "train/args.yaml"):
            bundle.getinfo(file)
        corrupt = bundle.testzip()
        if corrupt:
            raise ValueError(f"corrupt final archive member: {corrupt}")
    status = final.with_name("status.json")
    try:
        current = json.loads(status.read_bytes())
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        current = None
    if current != record:
        write_json(status, record)
    return final


def check_latest(run_root: Path, resume: Path | None, snapshot: Path | None) -> None:
    latest = list(run_root.glob("*/latest.zip"))
    if resume is None:
        if latest:
            raise ValueError(f"run already has a backup; use --resume: {latest}")
        return
    if resume.with_name("final.zip").exists():
        raise ValueError(
            "use the original --backup-root to recover the published final archive"
        )
    source = read_record(snapshot)
    check_addition(source)
    if source["run_id"] != run_root.name or source["status"] != "running":
        raise ValueError("expected a running epoch backup for the requested run ID")
    for archive in latest:
        if archive.resolve() == resume.resolve():
            continue
        other = read_record(archive)
        check_run(other, source)
        if (
            other["started_at"] != source["started_at"]
            or other["completed_epochs"] > source["completed_epochs"]
            or (
                other["completed_epochs"] == source["completed_epochs"]
                and other["checkpoint_sha256"] != source["checkpoint_sha256"]
            )
        ):
            raise ValueError(f"stale or conflicting backup; check {archive}")


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@contextmanager
def checked_run(
    run_root: Path,
    resume: Path | None,
    checksum: str | None,
    *,
    require_night: bool = False,
) -> Iterator[tuple[Path | None, Path | None]]:
    """완료 결과와 최신 epoch를 검사하고 작업이 끝날 때까지 실행 잠금을 유지한다."""
    run_root.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(run_root / ".writer.lock", timeout=0),
        verified_checkpoint(resume, checksum) if resume else nullcontext() as snapshot,
    ):
        if snapshot and require_night:
            saved = read_record(snapshot)
            if saved.get("release") != NIGHT_RELEASE:
                raise ValueError("expected the night training release")
            check_addition(saved)
        final = existing_result(run_root, resume, snapshot)
        if final is None:
            check_latest(run_root, resume, snapshot)
        yield snapshot, final


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup-root", type=Path, required=True)
    parser.add_argument("--resume", type=Path, required=True)
    parser.add_argument("--resume-sha256", type=archive_digest, required=True)
    parser.add_argument("--require-night-addon", action="store_true")
    args = parser.parse_args()
    # ZIP을 열기 전에 원래 백업 경로에서 잠금 위치를 찾는다.
    root = args.resume.parent.parent.resolve()
    if root.parent != args.backup_root.resolve():
        parser.error("select an archive under --backup-root/<run-id>/<segment>")
    with checked_run(
        root, args.resume, args.resume_sha256, require_night=args.require_night_addon
    ) as (_, final):
        result = {"run_id": root.name, "archive": None}
        if final:
            result.update(archive=str(final), archive_sha256=args.resume_sha256)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
