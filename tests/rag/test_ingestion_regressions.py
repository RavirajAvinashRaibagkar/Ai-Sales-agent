import pytest

from app.rag.ingestion.loader import DocumentLoader


def test_directory_loads_nested_case_insensitive_extensions(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "guide.TXT").write_text("Sales guide", encoding="utf-8")
    (tmp_path / "notes.MD").write_text("Notes", encoding="utf-8")
    assert {doc.title for doc in DocumentLoader.load_directory(tmp_path)} == {"Guide", "Notes"}


def test_directory_without_supported_files_fails(tmp_path):
    with pytest.raises(ValueError, match="No supported documents"):
        DocumentLoader.load_directory(tmp_path)


