"""체크포인트, CSV 출력, 실패 로깅.

출력 규칙 (지시서 §1):
  - 모든 그림에는 대응하는 CSV가 있어야 한다.
  - CSV 첫 줄에 조건(메커니즘, 압력, 당량비, tolerance, Cantera 버전,
    git commit hash)을 주석으로 기록한다.
  - 스윕 20케이스 초과 시 체크포인트 저장 후 재시작 시 이어서 계산.
"""

from __future__ import annotations

import csv
import datetime as _dt
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping

import cantera as ct
import numpy as np

from . import mech as _mech

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
CHECKPOINTS = RESULTS / "checkpoints"
FAILURES_CSV = RESULTS / "failures.csv"

for _d in (TABLES, FIGURES, CHECKPOINTS):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# 재현성 메타데이터
# --------------------------------------------------------------------------
def git_commit() -> str:
    """현재 commit hash. git 저장소가 아니거나 커밋이 없으면 명시적 문자열."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        if out.returncode != 0:
            return "NO-GIT"
        h = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "NO-GIT"


def provenance(**extra: Any) -> dict[str, Any]:
    """모든 CSV 헤더에 들어갈 공통 메타데이터."""
    meta: dict[str, Any] = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "cantera": ct.__version__,
        "numpy": np.__version__,
        "mech": _mech.DEFAULT_MECH,
        "mech_sha256": _mech.mech_sha256()[:16],
        "git": git_commit(),
    }
    meta.update(extra)
    return meta


def _fmt_meta(meta: Mapping[str, Any]) -> str:
    return "# " + "; ".join(f"{k}={v}" for k, v in meta.items())


# --------------------------------------------------------------------------
# CSV 출력
# --------------------------------------------------------------------------
def write_table(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    meta: Mapping[str, Any],
    fieldnames: list[str] | None = None,
) -> Path:
    """첫 줄에 조건 주석을 단 CSV를 쓴다."""
    rows = list(rows)
    if not rows:
        raise ValueError(f"write_table: 빈 결과를 쓰려 한다 ({path})")
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: BOM을 붙여 Excel(한국어 Windows)에서 열 때 한글이 깨지지 않게 한다.
    # 첫 줄은 주석이므로 BOM이 데이터 파싱에 영향을 주지 않는다.
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        f.write(_fmt_meta(meta) + "\n")
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return p


def read_table(path: str | Path):
    """write_table로 쓴 CSV를 pandas로 읽는다 (주석 첫 줄 건너뜀)."""
    import pandas as pd
    return pd.read_csv(path, comment="#", encoding="utf-8-sig")


# --------------------------------------------------------------------------
# 실패 로깅 (지시서 §0-④)
# --------------------------------------------------------------------------
_FAILURE_FIELDS = ["timestamp", "phase", "case", "conditions", "stage",
                   "exception_type", "message"]


def log_failure(phase: str, case: str, conditions: Mapping[str, Any],
                stage: str, exc: BaseException) -> None:
    """실패를 results/failures.csv에 append. 조용히 버리지 않는다."""
    new = not FAILURES_CSV.exists()
    FAILURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with FAILURES_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_FAILURE_FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
            "phase": phase,
            "case": case,
            "conditions": "; ".join(f"{k}={v}" for k, v in conditions.items()),
            "stage": stage,
            "exception_type": type(exc).__name__,
            "message": str(exc).replace("\n", " | ")[:500],
        })


# --------------------------------------------------------------------------
# 체크포인트
# --------------------------------------------------------------------------
def checkpoint_path(name: str) -> Path:
    return CHECKPOINTS / f"{name}.npz"


def save_checkpoint(name: str, done_keys: Iterable[str], **arrays) -> Path:
    p = checkpoint_path(name)
    np.savez(p, done_keys=np.array(list(done_keys), dtype=object), **arrays)
    return p


def load_checkpoint(name: str):
    p = checkpoint_path(name)
    if not p.exists():
        return None
    return np.load(p, allow_pickle=True)
