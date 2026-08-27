from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
import unicodedata
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import fitz

from .models import PageResult

ProgressCallback = Callable[[int, int], None]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(
    path: Path, callback: ProgressCallback | None = None, chunk_size: int = 1024 * 1024
) -> str:
    total, done, digest = path.stat().st_size, 0, hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(chunk_size):
            digest.update(block)
            done += len(block)
            if callback:
                callback(done, total)
    return digest.hexdigest()


def config_hash(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def safe_filename(value: str, limit: int = 100) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value).strip(" .")
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if not value:
        value = "未命名书籍"
    if value.upper() in reserved:
        value = "_" + value
    return value[:limit].rstrip(" .") or "未命名书籍"


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, ensure_ascii=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def preflight(pdf: Path) -> dict[str, Any]:
    if not pdf.exists():
        raise FileNotFoundError("PDF_NOT_FOUND")
    if pdf.read_bytes()[:5] != b"%PDF-":
        raise ValueError("NOT_A_PDF")
    try:
        doc = fitz.open(pdf)
    except Exception as exc:
        raise ValueError("PDF_CORRUPT") from exc
    if doc.needs_pass:
        raise ValueError("PDF_ENCRYPTED")
    count = doc.page_count
    samples = sorted({x for x in (0, 1, count // 2, count - 2, count - 1) if 0 <= x < count})
    sample_data = []
    for index in samples:
        page = doc[index]
        text = page.get_text("text")
        sample_data.append(
            {
                "page_no": index + 1,
                "chars": len(text.strip()),
                "images": len(page.get_images()),
                "width": page.rect.width,
                "height": page.rect.height,
                "rotation": page.rotation,
            }
        )
    full_chars = [len(doc[i].get_text("text").strip()) for i in range(count)]
    text_pages = sum(x >= 50 for x in full_chars)
    layer = "none" if text_pages == 0 else ("complete" if text_pages == count else "mixed")
    return {
        "filename": pdf.name,
        "bytes": pdf.stat().st_size,
        "page_count": count,
        "text_layer": layer,
        "text_pages": text_pages,
        "scan_candidate_pages": count - text_pages,
        "samples": sample_data,
    }


class CheckpointDB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS schema_version(version INTEGER NOT NULL);
        INSERT INTO schema_version SELECT 1 WHERE NOT EXISTS(SELECT 1 FROM schema_version);
        CREATE TABLE IF NOT EXISTS jobs(job_id TEXT PRIMARY KEY,pdf_path TEXT NOT NULL,pdf_sha256 TEXT NOT NULL,page_count INTEGER NOT NULL,config_hash TEXT NOT NULL,state TEXT NOT NULL,failed_stage TEXT,created_at TEXT NOT NULL,updated_at TEXT NOT NULL,output_dir TEXT NOT NULL,is_trial INTEGER NOT NULL DEFAULT 0,error_code TEXT,error_message TEXT);
        CREATE TABLE IF NOT EXISTS page_results(job_id TEXT NOT NULL,page_no INTEGER NOT NULL,status TEXT NOT NULL,source_kind TEXT NOT NULL,char_count INTEGER NOT NULL DEFAULT 0,confidence REAL,elapsed_s REAL,attempt_count INTEGER NOT NULL DEFAULT 0,cache_path TEXT,error_code TEXT,error_message TEXT,updated_at TEXT NOT NULL,PRIMARY KEY(job_id,page_no));
        CREATE TABLE IF NOT EXISTS audit_events(id INTEGER PRIMARY KEY AUTOINCREMENT,job_id TEXT NOT NULL,page_no INTEGER,event_type TEXT NOT NULL,old_status TEXT,new_status TEXT,note TEXT,created_at TEXT NOT NULL);
        """)
        self.conn.commit()

    def upsert_job(
        self,
        job_id: str,
        pdf: Path,
        sha: str,
        pages: int,
        cfg: str,
        state: str,
        output: Path,
        trial: bool = False,
    ) -> None:
        now = now_iso()
        self.conn.execute(
            "INSERT INTO jobs VALUES(?,?,?,?,?,?,NULL,?,?,?, ?,NULL,NULL) ON CONFLICT(job_id) DO UPDATE SET state=excluded.state,updated_at=excluded.updated_at",
            (job_id, str(pdf), sha, pages, cfg, state, now, now, str(output), int(trial)),
        )
        self.conn.commit()

    def set_state(self, job_id: str, state: str, error: str | None = None) -> None:
        self.conn.execute(
            "UPDATE jobs SET state=?,updated_at=?,error_code=? WHERE job_id=?",
            (state, now_iso(), error, job_id),
        )
        self.conn.commit()

    def page_done(self, job_id: str, result: PageResult, cache: Path) -> None:
        self.conn.execute(
            "INSERT INTO page_results VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(job_id,page_no) DO UPDATE SET status=excluded.status,source_kind=excluded.source_kind,char_count=excluded.char_count,confidence=excluded.confidence,elapsed_s=excluded.elapsed_s,attempt_count=page_results.attempt_count+1,cache_path=excluded.cache_path,error_code=excluded.error_code,error_message=excluded.error_message,updated_at=excluded.updated_at",
            (
                job_id,
                result.page_no,
                "SUCCESS" if result.ok else "FAILED",
                result.source_kind,
                result.char_count,
                result.ocr_confidence,
                result.elapsed_s,
                1,
                str(cache),
                result.error_code,
                result.error_message,
                now_iso(),
            ),
        )
        self.conn.commit()


def load_cached(path: Path, page_no: int, sha: str, cfg: str) -> PageResult | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data["page_no"] != page_no
            or data["pdf_sha256"] != sha
            or data["config_hash"] != cfg
            or not data["ok"]
        ):
            return None
        return PageResult(**data)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def merge_jsonl(
    results: Iterable[PageResult], path: Path, page_count: int, sha: str, cfg: str
) -> None:
    ordered = sorted(results, key=lambda x: x.page_no)
    nums = [x.page_no for x in ordered]
    if nums != list(range(1, page_count + 1)):
        raise ValueError("JSONL_PAGE_COVERAGE_INVALID")
    if any(not x.ok or x.pdf_sha256 != sha or x.config_hash != cfg for x in ordered):
        raise ValueError("JSONL_RESULT_INVALID")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for result in ordered:
            f.write(json.dumps(result.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in text if c.isalnum() or "\u4e00" <= c <= "\u9fff")


def consistency(txt: str, ocr: str, samples: int = 12, width: int = 60) -> dict[str, Any]:
    a, b = normalize_text(txt), normalize_text(ocr)
    if not a or not b:
        return {
            "passed": False,
            "score": 0.0,
            "sampled": 0,
            "matched": 0,
            "threshold": 0.60,
            "probes": [],
        }
    n = min(samples, max(1, len(a) // width))
    starts = [round(i * max(0, len(a) - width) / max(1, n - 1)) for i in range(n)]
    probes = [a[s : s + width] for s in starts]
    matched = sum(p in b for p in probes)
    hashes = [hashlib.sha256(p.encode()).hexdigest()[:12] for p in probes]
    score = matched / len(probes)
    return {
        "passed": score >= 0.60,
        "score": score,
        "sampled": len(probes),
        "matched": matched,
        "threshold": 0.60,
        "probes": hashes,
    }
