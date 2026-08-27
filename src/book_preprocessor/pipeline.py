from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol

import fitz
import numpy as np

from .chunk_alignment import validate_chunk_page_alignment
from .core import (
    CheckpointDB,
    atomic_json,
    config_hash,
    consistency,
    load_cached,
    merge_jsonl,
    now_iso,
    preflight,
    safe_filename,
    sha256_file,
)
from .models import PageResult, ProgressEvent


class OCREngine(Protocol):
    name: str
    version: str
    model: str
    model_version: str

    def recognize(self, image: np.ndarray) -> tuple[list[dict[str, Any]], float | None]: ...


class RapidOCREngine:
    name = "rapidocr-onnxruntime"
    model = "rapidocr-default-zh"
    model_version = "bundled"

    def __init__(self) -> None:
        import rapidocr_onnxruntime
        from rapidocr_onnxruntime import RapidOCR

        self.version = getattr(rapidocr_onnxruntime, "__version__", "unknown")
        self._engine = RapidOCR()

    def recognize(self, image: np.ndarray) -> tuple[list[dict[str, Any]], float | None]:
        raw, _ = self._engine(image)
        lines: list[dict[str, Any]] = []
        for item in raw or []:
            box, text, score = item
            ys = [float(p[1]) for p in box]
            lines.append(
                {"text": str(text), "score": round(float(score), 4), "y0": min(ys), "y1": max(ys)}
            )
        confidence = sum(float(x["score"]) for x in lines) / len(lines) if lines else None
        return lines, confidence


class FakeOCREngine:
    name = "fake"
    version = "1"
    model = "fixture"
    model_version = "1"

    def recognize(self, image: np.ndarray) -> tuple[list[dict[str, Any]], float]:
        return [{"text": "第一章 测试正文", "score": 0.99, "y0": 10.0, "y1": 30.0}], 0.99


@dataclass
class RunOptions:
    title: str
    output_dir: Path
    work_dir: Path
    dpi: int = 200
    language: str = "zh-CN"
    orientation: bool = True
    deskew: bool = True
    grayscale: bool = False
    document_type: str = "BOOK"
    authority_level: str = "L3"
    security_level: str = "INTERNAL"
    author: str | None = None
    publisher: str | None = None
    publication_year: int | None = None
    edition: str | None = None
    isbn: str | None = None
    confirmed: bool = False
    trial_pages: int | None = None
    min_chars: int = 100


class Pipeline:
    def __init__(self, engine: OCREngine, callback: Callable[[ProgressEvent], None] | None = None):
        self.engine = engine
        self.callback = callback or (lambda _: None)
        self.started = time.monotonic()

    def emit(
        self, job: str, stage: str, done: int | None, total: int | None, **counts: Any
    ) -> None:
        elapsed = time.monotonic() - self.started
        rate = done / elapsed if done and elapsed else None
        eta = (
            (total - done) / rate
            if rate and total is not None and done is not None and done >= 3
            else None
        )
        self.callback(
            ProgressEvent(
                job,
                stage,
                "RUNNING",
                done,
                total,
                counts.pop("unit", None),
                elapsed_s=elapsed,
                rate=rate,
                eta_s=eta,
                emitted_at=now_iso(),
                message_code=stage,
                **counts,
            )
        )

    def run(self, pdf: Path, options: RunOptions) -> Path:
        if options.document_type not in {
            "BOOK",
            "TEXTBOOK",
            "LEGAL_INTERPRETATION",
            "LAW",
            "REGULATION",
            "REPORT",
            "ARTICLE",
        }:
            raise ValueError("INVALID_DOCUMENT_TYPE")
        if options.authority_level not in {f"L{i}" for i in range(6)}:
            raise ValueError("INVALID_AUTHORITY_LEVEL")
        if options.security_level not in {"PUBLIC", "INTERNAL", "RESTRICTED"}:
            raise ValueError("INVALID_SECURITY_LEVEL")
        if not options.confirmed:
            raise ValueError("METADATA_NOT_CONFIRMED")
        probe = preflight(pdf)
        sha = sha256_file(pdf)
        config = {
            "deskew": options.deskew,
            "dpi": options.dpi,
            "engine": self.engine.name,
            "engine_version": self.engine.version,
            "grayscale": options.grayscale,
            "language": options.language,
            "model": self.engine.model,
            "model_version": self.engine.model_version,
            "orientation": options.orientation,
        }
        cfg = config_hash(config)
        job = hashlib.sha256(f"{sha}:{cfg}".encode()).hexdigest()[:24]
        work = options.work_dir / job
        pages_dir = work / "page-results"
        db = CheckpointDB(options.work_dir / "state.db")
        total = probe["page_count"]
        limit = min(total, options.trial_pages) if options.trial_pages else total
        db.upsert_job(
            job, pdf, sha, total, cfg, "OCR_RUNNING", options.output_dir, bool(options.trial_pages)
        )
        doc = fitz.open(pdf)
        results = []
        cached = 0
        successful = 0
        for page_no in range(1, limit + 1):
            cache = pages_dir / f"{page_no:06d}.json"
            result = load_cached(cache, page_no, sha, cfg)
            if result:
                cached += 1
            else:
                begin = time.monotonic()
                page = doc[page_no - 1]
                text = page.get_text("text").strip()
                if len(text) >= 50:
                    lines = [
                        {"text": x, "score": 1.0, "y0": None, "y1": None}
                        for x in text.splitlines()
                        if x.strip()
                    ]
                    confidence: float | None = 1.0
                    source = "text_layer"
                    width = int(page.rect.width)
                    height = int(page.rect.height)
                else:
                    pix = page.get_pixmap(
                        matrix=fitz.Matrix(options.dpi / 72, options.dpi / 72), alpha=False
                    )
                    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                        pix.height, pix.width, pix.n
                    )
                    lines, confidence = self.engine.recognize(image)
                    text = "\n".join(x["text"] for x in lines)
                    source = "ocr"
                    width = pix.width
                    height = pix.height
                result = PageResult(
                    page_no,
                    True,
                    source,
                    text,
                    lines,
                    len(lines),
                    len(text),
                    confidence,
                    sum(x.get("score", 1) < 0.6 for x in lines),
                    width,
                    height,
                    time.monotonic() - begin,
                    sha,
                    cfg,
                )
                atomic_json(cache, result.to_dict())
                db.page_done(job, result, cache)
            results.append(result)
            successful += 1
            self.emit(
                job,
                "OCR",
                len(results),
                limit,
                unit="pages",
                succeeded=successful,
                failed=0,
                skipped_or_cached=cached,
            )
        if options.trial_pages:
            db.set_state(job, "PAUSED")
            return work
        db.set_state(job, "OCR_COMPLETED")
        safe = safe_filename(options.title)
        building = options.output_dir / f".building-{job}"
        final = options.output_dir / f"{safe}__{sha[:12]}"
        if final.exists():
            existing_manifest = final / "报告" / "bundle.manifest.json"
            if (
                existing_manifest.exists()
                and json.loads(existing_manifest.read_text("utf-8")).get("job_id") == job
            ):
                return final
            raise FileExistsError("EXPORT_CONFLICT")
        if building.exists():
            shutil.rmtree(building)
        for sub in ("正文", "原件", "OCR", "元数据", "报告"):
            (building / sub).mkdir(parents=True)
        jsonl = building / "OCR" / f"{safe}__{sha[:12]}__{cfg}.jsonl"
        text, stats, aligned_pages = build_text_with_page_alignment(results)
        aligned_results = [
            replace(
                result,
                raw_text=result.raw_text if result.raw_text is not None else result.text,
                text=aligned_pages.get(result.page_no, ""),
                char_count=len(aligned_pages.get(result.page_no, "")),
            )
            for result in results
        ]
        merge_jsonl(aligned_results, jsonl, total, sha, cfg)
        txt = building / "正文" / f"{safe}.txt"
        txt.write_text(text, encoding="utf-8", newline="\n")
        original = building / "原件" / f"{safe}.pdf"
        shutil.copyfile(pdf, original)
        if sha256_file(original) != sha:
            raise ValueError("COPIED_PDF_HASH_MISMATCH")
        check = consistency(text, "\n".join(x.text for x in results))
        chunk_alignment = validate_chunk_page_alignment(text, aligned_results)
        failures = []
        if len(text) < options.min_chars:
            failures.append("TXT_TOO_SHORT")
        if not check["passed"]:
            failures.append("CONSISTENCY_FAILED")
        if not stats["structure_passed"]:
            failures.append("STRUCTURE_VALIDATION_FAILED")
        if not chunk_alignment["passed"]:
            failures.append("CHILD_PAGE_ALIGNMENT_FAILED")
        meta: dict[str, Any] = {
            "schema_version": "1.0",
            "title": options.title,
            "subtitle": None,
            "author": options.author,
            "publisher": options.publisher,
            "publication_year": options.publication_year,
            "edition": options.edition,
            "isbn": options.isbn,
            "source_pdf": f"{safe}.pdf",
            "original_source_name": pdf.name,
            "source_pdf_sha256": sha,
            "document_type": options.document_type,
            "authority_level": options.authority_level,
            "security_level": options.security_level,
            "source_kind": "scanned_pdf_ocr" if probe["text_layer"] == "none" else "mixed_pdf",
            "language": options.language,
            "ocr": {
                "engine": self.engine.name,
                "model": self.engine.model,
                "dpi": options.dpi,
                "config_hash": cfg,
                "total_pages": total,
                "successful_pages": len(results),
                "failed_pages": [],
                "mean_confidence": round(
                    sum(x.ocr_confidence or 0 for x in results) / len(results), 4
                ),
            },
            "content": stats,
            "chunker": "book",
            "created_at": now_iso(),
        }
        atomic_json(building / "元数据" / f"{safe}.meta.json", meta)
        validation = {
            "passed": not failures,
            "failures": failures,
            "pdf_sha256": sha,
            "config_hash": cfg,
            "page_coverage": True,
            "consistency": check,
            "chunk_page_alignment": chunk_alignment,
            "printed_page_numbers": {
                "status": "UNRESOLVED",
                "use_physical_pdf_pages_only": True,
            },
            "metadata_confirmed": True,
            "trial": False,
        }
        atomic_json(building / "报告" / f"{safe}.validation-report.json", validation)
        atomic_json(
            building / "报告" / f"{safe}.ocr-report.json",
            {
                "pages": total,
                "successful": len(results),
                "failed": 0,
                "cached": cached,
                "mean_confidence": meta["ocr"]["mean_confidence"],
            },
        )
        if failures:
            db.set_state(job, "FAILED", "VALIDATION_FAILED")
            raise ValueError("VALIDATION_FAILED: " + ",".join(failures))
        files = []
        for f in sorted(x for x in building.rglob("*") if x.is_file()):
            files.append(
                {
                    "path": f.relative_to(building).as_posix(),
                    "bytes": f.stat().st_size,
                    "sha256": sha256_file(f),
                }
            )
        manifest = {
            "schema_version": "1.0",
            "job_id": job,
            "pdf_sha256": sha,
            "config_hash": cfg,
            "created_at": now_iso(),
            "quality_gate": validation,
            "files": files,
        }
        atomic_json(building / "报告" / "bundle.manifest.json", manifest)
        options.output_dir.mkdir(parents=True, exist_ok=True)
        os.replace(building, final)
        db.set_state(job, "COMPLETED")
        self.emit(job, "EXPORTING", len(files) + 1, len(files) + 1, unit="files")
        return final


def build_text(results: list[PageResult]) -> tuple[str, dict[str, Any]]:
    text, stats, _ = build_text_with_page_alignment(results)
    return text, stats


def build_text_with_page_alignment(
    results: list[PageResult],
) -> tuple[str, dict[str, Any], dict[int, str]]:
    chapter_token = re.compile(r"^第[一二三四五六七八九十百0-9]+章$")
    chapter_full = re.compile(r"^第[一二三四五六七八九十百0-9]+章.{2,}$")
    section_token = re.compile(r"^第[一二三四五六七八九十百0-9]+节[·._口国]?$")
    section_full = re.compile(r"^第[一二三四五六七八九十百0-9]+节[ ·]?[^·._口\s].{1,}$")

    # A short line recurring at the very top is a running head even when it occurs
    # in only one chapter (so a whole-book 25% threshold is unsafe).
    top_counts: dict[str, int] = {}
    for result in results:
        for item in result.lines:
            text = str(item.get("text", "")).strip()
            y0 = item.get("y0")
            if text and len(text) <= 50 and y0 is not None and float(y0) < 200:
                top_counts[text] = top_counts.get(text, 0) + 1
    running_heads = {text for text, count in top_counts.items() if count >= 3}

    # TOC begins on an explicit 目录 page and ends immediately before the first
    # body chapter opener (a standalone 第X章 followed by its title).
    toc_pages: set[int] = set()
    in_toc = False
    for result in results:
        page_texts = [str(x.get("text", "")).strip() for x in result.lines]
        if any(text == "目录" for text in page_texts):
            in_toc = True
        opener = any(chapter_token.fullmatch(text) for text in page_texts)
        if in_toc and opener:
            in_toc = False
        if in_toc:
            toc_pages.add(result.page_no)

    out: list[str] = []
    page_alignment_text: dict[int, str] = {}
    chapter_titles: list[str] = []
    section_titles: list[str] = []
    chapter_candidates = 0
    body_pages = 0
    for result in results:
        if result.page_no in toc_pages:
            page_alignment_text[result.page_no] = ""
            continue
        source = sorted(
            result.lines, key=lambda x: (float(x.get("y0") or 0), float(x.get("y1") or 0))
        )
        headings: list[str] = []
        body_fragments: list[str] = []
        alignment_fragments: list[str] = []
        index = 0
        while index < len(source):
            item = source[index]
            line = str(item.get("text", "")).strip()
            y0 = item.get("y0")
            if (
                not line
                or line in running_heads
                or re.fullmatch(r"[-—· ]*[（(]?\d+[）)]?[-—· ]*", line)
            ):
                index += 1
                continue
            # Merge chapter/section labels split by OCR into a neighboring line.
            token_kind = chapter_token.fullmatch(line) or section_token.fullmatch(line)
            if token_kind and index + 1 < len(source):
                next_item = source[index + 1]
                next_text = str(next_item.get("text", "")).strip(" ·._口")
                next_y0 = next_item.get("y0")
                near = y0 is None or next_y0 is None or abs(float(next_y0) - float(y0)) <= 350
                if near and len(next_text) >= 2 and not re.match(r"^第.+[章节]", next_text):
                    line = re.sub(r"[·._口国]+$", "", line) + next_text
                    index += 1
            if chapter_full.fullmatch(line):
                chapter_candidates += 1
                if line not in chapter_titles:
                    chapter_titles.append(line)
                    headings.append("# " + line)
            elif section_full.fullmatch(line):
                clean = re.sub(r"^(第.+?节)[ ·]", r"\1", line)
                section_titles.append(clean)
                headings.append("## " + clean)
            elif not chapter_token.fullmatch(line) and not section_token.fullmatch(line):
                body_fragments.append(line)
                alignment_fragments.append(line)
            index += 1
        lines = headings + (["".join(body_fragments)] if body_fragments else [])
        page_alignment_text[result.page_no] = "".join(alignment_fragments)
        if lines:
            body_pages += 1
            out.append("\n".join(lines))
    body = "\n\n".join(out).strip() + "\n"
    headings = [x for x in body.splitlines() if x.startswith("#")]
    incomplete = [x for x in headings if re.fullmatch(r"#+ 第.+[章节][·._口国]?", x)]
    duplicate_chapters = len(chapter_titles) != len(set(chapter_titles))
    return (
        body,
        {
            "chars": len(body),
            "body_pages": body_pages,
            "chapter_markers": len(chapter_titles),
            "section_markers": len(section_titles),
            "toc_pages_excluded": sorted(toc_pages),
            "running_heads_removed": sorted(running_heads),
            "incomplete_headings": incomplete,
            "duplicate_chapter_headings": duplicate_chapters,
            "structure_passed": (chapter_candidates == 0 or bool(chapter_titles))
            and not incomplete
            and not duplicate_chapters,
        },
        page_alignment_text,
    )
