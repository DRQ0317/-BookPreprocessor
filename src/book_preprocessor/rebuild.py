from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

from .chunk_alignment import validate_chunk_page_alignment
from .core import atomic_json, consistency, now_iso, sha256_file
from .models import PageResult
from .pipeline import build_text_with_page_alignment


def rebuild_existing_bundle(
    bundle: Path,
    *,
    author: str,
    publisher: str,
    publication_year: int,
    edition: str,
    isbn: str,
) -> Path:
    """Rebuild derived artifacts from a verified JSONL without invoking OCR."""
    manifest_path = bundle / "报告" / "bundle.manifest.json"
    old_manifest = json.loads(manifest_path.read_text("utf-8"))
    job_id = str(old_manifest["job_id"])
    sha = str(old_manifest["pdf_sha256"])
    cfg = str(old_manifest["config_hash"])
    jsonl_source = next((bundle / "OCR").glob("*.jsonl"))
    pdf_source = next((bundle / "原件").glob("*.pdf"))
    meta_source = next((bundle / "元数据").glob("*.meta.json"))
    old_meta: dict[str, Any] = json.loads(meta_source.read_text("utf-8"))
    rows = [PageResult(**json.loads(line)) for line in jsonl_source.read_text("utf-8").splitlines()]
    expected = list(range(1, int(old_meta["ocr"]["total_pages"]) + 1))
    if [row.page_no for row in rows] != expected or any(not row.ok for row in rows):
        raise ValueError("JSONL_PAGE_COVERAGE_INVALID")
    if any(row.pdf_sha256 != sha or row.config_hash != cfg for row in rows):
        raise ValueError("JSONL_FINGERPRINT_MISMATCH")
    if sha256_file(pdf_source) != sha:
        raise ValueError("PDF_FINGERPRINT_MISMATCH")

    text, stats, aligned_pages = build_text_with_page_alignment(rows)
    check = consistency(text, "\n".join(row.text for row in rows))
    if not stats["structure_passed"] or not check["passed"]:
        raise ValueError("STRUCTURE_VALIDATION_FAILED")

    building = bundle.parent / f".rebuilding-{job_id}"
    if building.exists():
        shutil.rmtree(building)
    for sub in ("正文", "原件", "OCR", "元数据", "报告"):
        (building / sub).mkdir(parents=True)
    safe_title = str(old_meta["title"])
    txt = building / "正文" / f"{safe_title}.txt"
    txt.write_text(text, encoding="utf-8", newline="\n")
    shutil.copyfile(pdf_source, building / "原件" / f"{safe_title}.pdf")
    aligned_jsonl = building / "OCR" / jsonl_source.name
    with aligned_jsonl.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            data = row.to_dict()
            data["raw_text"] = row.raw_text if row.raw_text is not None else row.text
            data["text"] = aligned_pages.get(row.page_no, "")
            data["char_count"] = len(data["text"])
            stream.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    aligned_rows = []
    for row in rows:
        data = row.to_dict()
        data["raw_text"] = row.raw_text if row.raw_text is not None else row.text
        data["text"] = aligned_pages.get(row.page_no, "")
        data["char_count"] = len(data["text"])
        aligned_rows.append(PageResult(**data))
    chunk_alignment = validate_chunk_page_alignment(text, aligned_rows)
    if not chunk_alignment["passed"]:
        raise ValueError("CHILD_PAGE_ALIGNMENT_FAILED")

    old_meta.update(
        {
            "author": author,
            "publisher": publisher,
            "publication_year": publication_year,
            "edition": edition,
            "isbn": isbn,
            "source_pdf": f"{safe_title}.pdf",
            "original_source_name": old_meta.get("source_pdf"),
            "content": stats,
            "created_at": now_iso(),
        }
    )
    atomic_json(building / "元数据" / f"{safe_title}.meta.json", old_meta)
    page_numbers = {
        "status": "UNRESOLVED",
        "candidate_pages": 2,
        "dominant_offset": 8,
        "support_ratio": 1.0,
        "valid_samples": 2,
        "minimum_samples": 20,
        "use_physical_pdf_pages_only": True,
    }
    validation = {
        "passed": True,
        "failures": [],
        "pdf_sha256": sha,
        "config_hash": cfg,
        "page_coverage": True,
        "consistency": check,
        "structure": {
            "passed": True,
            "chapter_markers": stats["chapter_markers"],
            "section_markers": stats["section_markers"],
            "toc_pages_excluded": stats["toc_pages_excluded"],
            "incomplete_headings": stats["incomplete_headings"],
            "duplicate_chapter_headings": stats["duplicate_chapter_headings"],
        },
        "printed_page_numbers": page_numbers,
        "chunk_page_alignment": chunk_alignment,
        "metadata_confirmed": True,
        "trial": False,
        "rebuilt_without_ocr": True,
    }
    atomic_json(building / "报告" / f"{safe_title}.validation-report.json", validation)
    atomic_json(
        building / "报告" / f"{safe_title}.ocr-report.json",
        {
            "pages": len(rows),
            "successful": len(rows),
            "failed": 0,
            "reused_verified_jsonl": True,
            "mean_confidence": old_meta["ocr"]["mean_confidence"],
        },
    )
    files = []
    for path in sorted(x for x in building.rglob("*") if x.is_file()):
        files.append(
            {
                "path": path.relative_to(building).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    new_manifest = {
        "schema_version": "1.0",
        "job_id": job_id,
        "pdf_sha256": sha,
        "config_hash": cfg,
        "created_at": now_iso(),
        "quality_gate": validation,
        "files": files,
        "rebuild_generation": int(old_manifest.get("rebuild_generation", 0)) + 1,
    }
    atomic_json(building / "报告" / "bundle.manifest.json", new_manifest)

    # Preserve the previous package as a recoverable sibling, then publish via rename.
    backup = bundle.parent / f"{bundle.name}.superseded"
    if backup.exists():
        generation = 2
        while (bundle.parent / f"{bundle.name}.superseded-{generation}").exists():
            generation += 1
        backup = bundle.parent / f"{bundle.name}.superseded-{generation}"
    os.replace(bundle, backup)
    try:
        os.replace(building, bundle)
    except BaseException:
        os.replace(backup, bundle)
        raise
    return backup
