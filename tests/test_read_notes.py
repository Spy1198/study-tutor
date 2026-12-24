import read_notes
from read_notes import (clean_text, find_repeated_lines, load_notes, page_status,
                        report_table, split_into_chunks)

GOOD = "The cell membrane controls what can enter and leave the cell."


def test_page_status():
    assert page_status(GOOD) == "ok"
    assert page_status("") == "no text"
    assert page_status("Figure 3") == "no text"
    # The same sentence with every letter moved forward by three.
    assert page_status("WKH FHOO PHPEUDQH FRQWUROV ZKDW FDQ HQWHU DQG OHDYH WKH FHOO") == "garbled"


def test_clean_text_removes_footer_page_number_and_bullets():
    assert clean_text("• Ohm's   law\n12\nMy Course", {"My Course"}) == "Ohm's law"


def test_clean_text_keeps_numbers_inside_a_line():
    assert clean_text("0 1 1\nV = 5") == "0 1 1 V = 5"


def test_find_repeated_lines():
    pages = ["Footer\nalpha", "Footer\nbeta", "Footer\ngamma", "delta"]
    assert find_repeated_lines(pages) == {"Footer"}


def test_split_into_chunks_overlaps_and_loses_nothing():
    words = [str(n) for n in range(10)]
    assert split_into_chunks(" ".join(words), size=6, overlap=2) == ["0 1 2 3 4 5", "4 5 6 7 8 9"]
    assert split_into_chunks("one two", size=6, overlap=2) == ["one two"]
    assert split_into_chunks("") == []


def test_load_notes_keeps_file_and_page(tmp_path, monkeypatch):
    (tmp_path / "bio.pdf").write_bytes(b"")
    monkeypatch.setattr(read_notes, "read_pages", lambda path: ["", GOOD])
    chunks, report = load_notes(tmp_path)
    assert chunks == [{"file": "bio.pdf", "page": 2, "text": GOOD}]
    assert report == [{"file": "bio.pdf", "pages": 2, "no text": [1], "garbled": []}]
    assert "| bio.pdf | 2 | 1 | 0 | 1 |" in report_table(report)
