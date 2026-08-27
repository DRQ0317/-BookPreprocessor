from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .models import PageResult

_CJK = re.compile(r"[一-鿿㐀-䶿]")
_SENTENCE_END = re.compile(r"(?<=[。！？；!?;])\s*|(?<=\.)\s+(?=[A-Z])")


def normalize_rag_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t　]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip().lower()


def estimate_tokens(text: str) -> int:
    cjk = len(_CJK.findall(text))
    return int(cjk / 1.5 + max(len(text) - cjk, 0) / 4.0) + 1 if text else 0


def split_sentences(text: str) -> list[str]:
    parts: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if line:
            parts.extend(x.strip() for x in _SENTENCE_END.split(line) if x.strip())
    return parts


def tail_by_tokens(text: str, tokens: int) -> str:
    tail: list[str] = []
    total = 0
    for sentence in reversed(split_sentences(text)):
        total += estimate_tokens(sentence)
        tail.insert(0, sentence)
        if total >= tokens:
            break
    return "".join(tail)


def split_oversized(text: str, maximum: int) -> list[str]:
    sentences = split_sentences(text)
    out: list[str] = []
    buffer: list[str] = []
    tokens = 0
    for sentence in sentences:
        size = estimate_tokens(sentence)
        if size > maximum:
            if buffer:
                out.append("".join(buffer))
                buffer, tokens = [], 0
            chars = max(int(maximum * 1.5), 50)
            out.extend(sentence[i : i + chars] for i in range(0, len(sentence), chars))
        elif tokens + size > maximum and buffer:
            out.append("".join(buffer))
            buffer, tokens = [sentence], size
        else:
            buffer.append(sentence)
            tokens += size
    if buffer:
        out.append("".join(buffer))
    return out


def pack_units(
    units: list[str], target: int, maximum: int, minimum: int = 0, overlap: int = 0
) -> list[str]:
    packed: list[str] = []
    buffer: list[str] = []
    tokens = 0

    def flush() -> None:
        nonlocal buffer, tokens
        if not buffer:
            return
        text = "\n".join(buffer).strip()
        if text:
            packed.append(text)
        tail = tail_by_tokens(text, overlap) if overlap and text else ""
        buffer = [tail] if tail else []
        tokens = estimate_tokens(tail) if tail else 0

    for unit in units:
        unit = unit.strip()
        size = estimate_tokens(unit)
        if size > maximum:
            flush()
            packed.extend(split_oversized(unit, maximum))
            continue
        if tokens + size > target and tokens >= minimum:
            flush()
        buffer.append(unit)
        tokens += size
        if tokens >= maximum:
            flush()
    flush()
    return [x for x in packed if x.strip()]


@dataclass
class _Node:
    level: int
    blocks: list[str] = field(default_factory=list)


def rag_chunk_texts(txt: str) -> tuple[list[str], list[str], int]:
    roots: list[_Node] = []
    stack: list[_Node] = []
    nodes: list[_Node] = []
    for raw in txt.split("\n"):
        line = re.sub(r"[ \t　]+", " ", raw).strip()
        if not line:
            continue
        if line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 4)
            while stack and stack[-1].level >= level:
                stack.pop()
            node = _Node(level)
            if not stack:
                roots.append(node)
            stack.append(node)
            nodes.append(node)
        else:
            if not stack:
                node = _Node(1)
                roots.append(node)
                stack.append(node)
                nodes.append(node)
            stack[-1].blocks.append(line)
    parents: list[str] = []
    children: list[str] = []
    for node in nodes:
        if not node.blocks:
            continue
        for parent in pack_units(node.blocks, 1600, 2500):
            parents.append(parent)
            children.extend(pack_units(parent.split("\n"), 400, 650, 200, 80))
    return parents, children, len(nodes)


class PageAligner:
    def __init__(self, rows: list[PageResult]):
        self.bounds: list[tuple[int, int, int]] = []
        parts: list[str] = []
        offset = 0
        for row in sorted(rows, key=lambda x: x.page_no):
            text = normalize_rag_text(row.text)
            parts.append(text)
            self.bounds.append((offset, offset + len(text), row.page_no))
            offset += len(text)
        self.text = "".join(parts)
        self.cursor = 0

    def locate(self, text: str) -> tuple[int | None, int | None]:
        probe = normalize_rag_text(text)[:24]
        if len(probe) < 6:
            return None, None
        index = self.text.find(probe, self.cursor)
        if index < 0:
            index = self.text.find(probe)
        if index < 0:
            return None, None
        self.cursor = index
        end = min(index + len(normalize_rag_text(text)), len(self.text) - 1)
        return self._page(index), self._page(end) or self._page(index)

    def _page(self, offset: int) -> int | None:
        for start, end, page in self.bounds:
            if start <= offset < end:
                return page
        return self.bounds[-1][2] if self.bounds else None


def validate_chunk_page_alignment(
    txt: str, rows: list[PageResult], threshold: float = 1.0
) -> dict[str, Any]:
    parents, children, chapters = rag_chunk_texts(txt)
    aligner = PageAligner(rows)
    parent_located = sum(aligner.locate(text)[0] is not None for text in parents)
    child_located = sum(aligner.locate(text)[0] is not None for text in children)
    parent_coverage = parent_located / len(parents) if parents else 0.0
    child_coverage = child_located / len(children) if children else 0.0
    return {
        "contract": "hcm-rag-bookchunker-pagealigner-v1",
        "chapter_nodes": chapters,
        "total_chunks": len(parents) + len(children),
        "parent_chunks": len(parents),
        "parent_located": parent_located,
        "parent_missing": len(parents) - parent_located,
        "parent_coverage": parent_coverage,
        "child_chunks": len(children),
        "child_located": child_located,
        "child_missing": len(children) - child_located,
        "child_coverage": child_coverage,
        "threshold": threshold,
        "passed": child_coverage >= threshold,
    }
