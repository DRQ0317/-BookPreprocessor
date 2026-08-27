from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import preflight, sha256_file
from .pipeline import Pipeline, RapidOCREngine, RunOptions


def main() -> None:
    parser = argparse.ArgumentParser(description="扫描书籍预处理器（本地离线）")
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("preflight")
    probe.add_argument("pdf", type=Path)
    run = sub.add_parser("run")
    run.add_argument("pdf", type=Path)
    run.add_argument("--title", required=True)
    run.add_argument("--output", type=Path, default=Path("output"))
    run.add_argument("--work", type=Path, default=Path("work"))
    run.add_argument("--dpi", type=int, default=200)
    run.add_argument(
        "--security-level", choices=["PUBLIC", "INTERNAL", "RESTRICTED"], default="INTERNAL"
    )
    run.add_argument("--confirm-metadata", action="store_true")
    run.add_argument("--trial-pages", type=int)
    rebuild = sub.add_parser("rebuild", help="从已验证 OCR JSONL 重建派生产物，不运行 OCR")
    rebuild.add_argument("bundle", type=Path)
    rebuild.add_argument("--author", required=True)
    rebuild.add_argument("--publisher", required=True)
    rebuild.add_argument("--publication-year", required=True, type=int)
    rebuild.add_argument("--edition", required=True)
    rebuild.add_argument("--isbn", required=True)
    args = parser.parse_args()
    if args.command == "preflight":
        data = preflight(args.pdf)
        data["sha256"] = sha256_file(args.pdf)
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    if args.command == "rebuild":
        from .rebuild import rebuild_existing_bundle

        backup = rebuild_existing_bundle(
            args.bundle,
            author=args.author,
            publisher=args.publisher,
            publication_year=args.publication_year,
            edition=args.edition,
            isbn=args.isbn,
        )
        print(f"重建完成；旧包保留于: {backup}")
        return

    def progress(e):
        pct = "估算中" if e.percent is None else f"{e.percent:.1f}%"
        print(
            f"\r{e.stage}: {e.completed_units}/{e.total_units} ({pct}) 缓存:{e.skipped_or_cached or 0} ETA:{e.eta_s if e.eta_s is not None else '估算中'}",
            end="",
            flush=True,
        )

    target = Pipeline(RapidOCREngine(), progress).run(
        args.pdf,
        RunOptions(
            title=args.title,
            output_dir=args.output,
            work_dir=args.work,
            dpi=args.dpi,
            security_level=args.security_level,
            confirmed=args.confirm_metadata,
            trial_pages=args.trial_pages,
        ),
    )
    print(f"\n完成: {target}")


if __name__ == "__main__":
    main()
