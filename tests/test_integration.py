import fitz

from book_preprocessor.pipeline import FakeOCREngine, Pipeline, RunOptions


def test_end_to_end_text_pdf(tmp_path):
    pdf = tmp_path / "book.pdf"
    doc = fitz.open()
    for i in range(3):
        page = doc.new_page()
        page.insert_text(
            (72, 72), f"Chapter {i} " + ("body content for integration validation " * 10)
        )
    doc.save(pdf)
    out = Pipeline(FakeOCREngine()).run(
        pdf,
        RunOptions("Test Book", tmp_path / "out", tmp_path / "work", confirmed=True, min_chars=10),
    )
    assert (out / "正文" / "Test Book.txt").exists()
    assert len(list((out / "OCR").glob("*.jsonl"))) == 1
    assert (out / "报告" / "bundle.manifest.json").exists()
