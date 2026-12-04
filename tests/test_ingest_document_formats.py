from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest

from ingest_documents import IngestError, prepare_source, scan_sources, source_identifier


def _prepared(root):
    inventory = scan_sources(root)
    assert inventory.complete
    result = {}
    for source in inventory.sources:
        source_id = source_identifier(inventory.root_key, source.relative_path)
        result[source.relative_path] = prepare_source(source, source_id)
    return result


def _write_pdf(path, *, protected=False):
    writer = PdfWriter()
    for text in (b"First synthetic page", b"Second synthetic page"):
        page = writer.add_blank_page(300, 200)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 10 100 Td (" + text + b") Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
    if protected:
        writer.encrypt("fixture-password")
    writer.write(path)


def test_text_pdf_pages_and_docx_body_provenance(tmp_path):
    _write_pdf(tmp_path / "pages.pdf")
    document = Document()
    document.add_heading("Synthetic heading", level=1)
    document.add_paragraph("Synthetic paragraph")
    document.add_table(rows=1, cols=1).cell(0, 0).text = "Synthetic cell"
    document.save(tmp_path / "body.docx")

    records = _prepared(tmp_path)
    pages = records["pages.pdf"]
    assert [row.metadata["elrag_locator"] for row in pages] == ["page:1", "page:2"]
    assert [row.text.strip() for row in pages] == ["First synthetic page", "Second synthetic page"]
    body = records["body.docx"]
    assert [row.metadata["elrag_locator"] for row in body] == ["block:1", "block:2", "block:3"]
    assert [row.text.strip() for row in body] == ["Synthetic heading", "Synthetic paragraph", "Synthetic cell"]


def test_protected_pdf_cannot_produce_replacement_chunks(tmp_path):
    _write_pdf(tmp_path / "protected.pdf", protected=True)
    inventory = scan_sources(tmp_path)
    source, = inventory.sources
    assert source.raw_sha256
    with pytest.raises(IngestError):
        prepare_source(source, source_identifier(inventory.root_key, source.relative_path))


def test_html_section_locators_and_script_exclusion(tmp_path):
    (tmp_path / "source.html").write_text(
        "<html><body><h1>First heading</h1><p>First body</p>"
        "<h2>Second heading</h2><p>Second body</p><script>not visible</script></body></html>",
        encoding="utf-8",
    )
    chunks = _prepared(tmp_path)["source.html"]
    by_section = {chunk.metadata["elrag_locator"]: chunk.text for chunk in chunks}
    assert "First body" in by_section["section:1"]
    assert "Second body" in by_section["section:2"]
    assert all("not visible" not in chunk.text for chunk in chunks)
