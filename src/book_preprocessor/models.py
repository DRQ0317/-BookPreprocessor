from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class JobState(str, Enum):
    CREATED = "CREATED"
    PREFLIGHT = "PREFLIGHT"
    READY = "READY"
    OCR_RUNNING = "OCR_RUNNING"
    OCR_PAUSING = "OCR_PAUSING"
    PAUSED = "PAUSED"
    OCR_COMPLETED = "OCR_COMPLETED"
    TEXT_BUILDING = "TEXT_BUILDING"
    METADATA_REVIEW = "METADATA_REVIEW"
    VALIDATING = "VALIDATING"
    EXPORTING = "EXPORTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TRANSITIONS: dict[JobState, set[JobState]] = {
    JobState.CREATED: {JobState.PREFLIGHT},
    JobState.PREFLIGHT: {JobState.READY, JobState.FAILED, JobState.CANCELLED},
    JobState.READY: {JobState.OCR_RUNNING, JobState.CANCELLED},
    JobState.OCR_RUNNING: {
        JobState.OCR_PAUSING,
        JobState.OCR_COMPLETED,
        JobState.FAILED,
        JobState.CANCELLED,
    },
    JobState.OCR_PAUSING: {JobState.PAUSED, JobState.FAILED, JobState.CANCELLED},
    JobState.PAUSED: {JobState.OCR_RUNNING, JobState.CANCELLED},
    JobState.OCR_COMPLETED: {JobState.TEXT_BUILDING, JobState.FAILED},
    JobState.TEXT_BUILDING: {JobState.METADATA_REVIEW, JobState.FAILED},
    JobState.METADATA_REVIEW: {JobState.VALIDATING, JobState.FAILED},
    JobState.VALIDATING: {JobState.EXPORTING, JobState.FAILED},
    JobState.EXPORTING: {JobState.COMPLETED, JobState.FAILED},
    JobState.FAILED: {
        JobState.PREFLIGHT,
        JobState.OCR_RUNNING,
        JobState.TEXT_BUILDING,
        JobState.VALIDATING,
    },
    JobState.CANCELLED: {JobState.PREFLIGHT, JobState.OCR_RUNNING},
    JobState.COMPLETED: set(),
}


def transition(current: JobState, target: JobState) -> JobState:
    if target not in TRANSITIONS[current]:
        raise ValueError(f"invalid state transition: {current.value} -> {target.value}")
    return target


@dataclass(frozen=True)
class ProgressEvent:
    job_id: str
    stage: str
    stage_status: str
    completed_units: int | None
    total_units: int | None
    unit: str | None
    succeeded: int | None = None
    failed: int | None = None
    skipped_or_cached: int | None = None
    elapsed_s: float = 0.0
    rate: float | None = None
    eta_s: float | None = None
    message_code: str = ""
    message_params: dict[str, object] = field(default_factory=dict)
    emitted_at: str = ""

    @property
    def percent(self) -> float | None:
        if self.completed_units is None or not self.total_units:
            return None
        return max(0.0, min(100.0, self.completed_units / self.total_units * 100))


@dataclass
class PageResult:
    page_no: int
    ok: bool
    source_kind: str
    text: str
    lines: list[dict[str, Any]]
    line_count: int
    char_count: int
    ocr_confidence: float | None
    low_conf_lines: int
    page_width: int
    page_height: int
    elapsed_s: float
    pdf_sha256: str
    config_hash: str
    error_code: str | None = None
    error_message: str | None = None
    raw_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
