import hashlib
from itertools import pairwise

import pytest

from book_preprocessor.core import (
    atomic_json,
    config_hash,
    consistency,
    load_cached,
    safe_filename,
    sha256_file,
)
from book_preprocessor.models import JobState, PageResult, ProgressEvent, transition


def result(page=1):
    return PageResult(
        page, True, "ocr", "测试正文", [], 0, 4, 0.9, 0, 100, 100, 0.1, "a" * 64, "cfg"
    )


def test_sha_progress(tmp_path):
    p = tmp_path / "x"
    p.write_bytes(b"abc" * 1000)
    seen = []
    assert (
        sha256_file(p, lambda d, t: seen.append((d, t)), 17)
        == hashlib.sha256(p.read_bytes()).hexdigest()
    )
    assert seen[-1] == (3000, 3000) and all(a[0] <= b[0] for a, b in pairwise(seen))


def test_config_hash_stable_and_sensitive():
    assert config_hash({"b": 2, "a": 1}) == config_hash({"a": 1, "b": 2})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


@pytest.mark.parametrize("raw,expected", [("CON", "_CON"), ("a:b?", "a_b_"), ("...", "未命名书籍")])
def test_safe_filename(raw, expected):
    assert safe_filename(raw) == expected


def test_state_machine():
    assert transition(JobState.CREATED, JobState.PREFLIGHT) == JobState.PREFLIGHT
    with pytest.raises(ValueError):
        transition(JobState.CREATED, JobState.COMPLETED)


def test_progress_zero_and_clamp():
    assert ProgressEvent("j", "x", "x", 0, 0, "p").percent is None
    assert ProgressEvent("j", "x", "x", 2, 1, "p").percent == 100


def test_cache_corruption(tmp_path):
    p = tmp_path / "p.json"
    atomic_json(p, result().to_dict())
    assert load_cached(p, 1, "a" * 64, "cfg")
    p.write_text("bad", encoding="utf8")
    assert load_cached(p, 1, "a" * 64, "cfg") is None


def test_consistency_gate():
    text = "国家安全战略是总体国家安全观的重要内容" * 20
    assert consistency(text, text)["passed"]
    assert not consistency(text, "完全无关内容")["passed"]


def test_security_enum_rejects_confidential(tmp_path):
    from book_preprocessor.pipeline import FakeOCREngine, Pipeline, RunOptions

    with pytest.raises(ValueError, match="INVALID_SECURITY_LEVEL"):
        Pipeline(FakeOCREngine()).run(
            tmp_path / "missing.pdf",
            RunOptions("x", tmp_path, tmp_path, security_level="CONFIDENTIAL", confirmed=True),
        )


def test_text_builder_excludes_toc_running_heads_and_incomplete_titles():
    from book_preprocessor.pipeline import build_text

    def page(no, pairs):
        lines = [{"text": text, "score": 0.99, "y0": y, "y1": y + 30} for text, y in pairs]
        text = "\n".join(x[0] for x in pairs)
        return PageResult(
            no,
            True,
            "ocr",
            text,
            lines,
            len(lines),
            len(text),
            0.99,
            0,
            1000,
            2000,
            0.1,
            "a" * 64,
            "cfg",
        )

    rows = [
        page(1, [("目录", 300), ("第一章绪论", 500), ("第一节", 600)]),
        page(2, [("第二章方法", 100), ("第二节_", 500)]),
        page(3, [("第一章", 300), ("绪论", 550), ("第一节", 800), ("基本概念", 805)]),
        page(4, [("第一章绪论", 100), ("正文甲", 300)]),
        page(5, [("第一章绪论", 100), ("正文乙", 300)]),
        page(6, [("第一章绪论", 100), ("正文丙", 300)]),
    ]
    text, stats = build_text(rows)
    assert stats["toc_pages_excluded"] == [1, 2]
    assert text.count("# 第一章绪论") == 1
    assert "## 第一节基本概念" in text
    assert "第二节_" not in text
    assert stats["structure_passed"]


def test_chunk_alignment_gate_passes_matching_pages_and_rejects_mismatch():
    from book_preprocessor.chunk_alignment import validate_chunk_page_alignment

    body = "国家安全战略是维护国家利益的重要手段。" * 100
    row = PageResult(
        1, True, "ocr", body, [], 0, len(body), 0.99, 0, 100, 100, 0.1, "a" * 64, "cfg"
    )
    passed = validate_chunk_page_alignment("# 第一章测试\n" + body, [row])
    assert passed["child_coverage"] == 1.0 and passed["passed"]
    row.text = "完全不相关的页面内容"
    failed = validate_chunk_page_alignment("# 第一章测试\n" + body, [row])
    assert failed["child_coverage"] == 0.0 and not failed["passed"]


def test_packaged_entry_uses_absolute_package_import():
    import ast
    from pathlib import Path

    source = Path("src/book_preprocessor/app.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    relative = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level]
    assert not relative
