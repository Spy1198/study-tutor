"""Part 1: read the PDFs, clean the text and split it into chunks.

Run `uv run read_notes.py` to see how many pages of each PDF can be read.
"""

import re
from collections import Counter
from pathlib import Path

import pypdfium2

NOTES_DIR = Path("notes")
CHUNK_WORDS = 150    # the embedding model only reads about 180 words at once
OVERLAP_WORDS = 30   # repeated between chunks, so a sentence is not lost at a cut
MIN_WORDS = 5        # a page with fewer real words than this is mostly a picture
MIN_VOWEL_SHARE = 0.75


def read_pages(pdf_path):
    """Return the raw text of every page, in order."""
    # pypdfium2 is the PDF reader from Chrome. I tried pypdf first, but it lost
    # the spaces between words in some of the slides.
    return [page.get_textpage().get_text_range() for page in pypdfium2.PdfDocument(pdf_path)]


def page_status(text):
    """Say whether a page is "ok", "no text" (a picture) or "garbled".

    Some PDFs have a broken font: the page looks fine on screen, but the text
    inside is scrambled ("WKH" instead of "the"). Nearly every English word has
    a vowel and scrambled words often do not, so we count words with vowels.
    """
    words = re.findall(r"[A-Za-z]{3,}", text)
    if len(words) < MIN_WORDS:
        return "no text"
    with_vowel = [word for word in words if re.search(r"[aeiouy]", word.lower())]
    if len(with_vowel) / len(words) < MIN_VOWEL_SHARE:
        return "garbled"
    return "ok"


def find_repeated_lines(pages):
    """Find headers and footers: lines that are on more than half of the pages."""
    counts = Counter()
    for text in pages:
        # A set, so that a line counts once per page.
        counts.update({line.strip() for line in text.splitlines() if line.strip()})
    return {line for line, count in counts.items() if count > 2 and count > len(pages) / 2}


def clean_text(text, repeated_lines=()):
    """Remove headers, page numbers, bullet symbols and extra spaces."""
    kept = []
    for line in text.splitlines():
        line = line.strip()
        if line in repeated_lines or re.fullmatch(r"\d{1,3}", line):
            continue
        kept.append(line)
    text = " ".join(kept)
    text = text.replace("\ufffe", "-")  # pypdfium2 marks a hyphen at a line end this way
    text = re.sub(r"[\ue000-\uf8ff●▪■❑➢•\x00-\x1f]", " ", text)  # bullets, control codes
    return re.sub(r"\s+", " ", text).strip()


def split_into_chunks(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Cut text into pieces of `size` words. Each piece repeats the last `overlap`."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return chunks


def load_notes(notes_dir=NOTES_DIR):
    """Read every PDF in a folder. Return (chunks, report).

    A chunk is {"file", "page", "text"}. A chunk never crosses a page, so the
    page number we cite is always exact.
    The report has one row per file, with the page numbers we could not read.
    """
    chunks, report = [], []
    for pdf_path in sorted(Path(notes_dir).glob("*.pdf")):
        pages = read_pages(pdf_path)
        repeated_lines = find_repeated_lines(pages)
        row = {"file": pdf_path.name, "pages": len(pages), "no text": [], "garbled": []}
        for number, raw_text in enumerate(pages, start=1):
            text = clean_text(raw_text, repeated_lines)
            status = page_status(text)
            if status != "ok":
                row[status].append(number)
                continue
            for piece in split_into_chunks(text):
                chunks.append({"file": pdf_path.name, "page": number, "text": piece})
        report.append(row)
    return chunks, report


def report_table(report):
    """Turn the report into a Markdown table."""
    lines = ["| File | Pages | No text | Garbled text | Readable |",
             "|---|---|---|---|---|"]
    totals = [0, 0, 0]
    for row in report:
        numbers = [row["pages"], len(row["no text"]), len(row["garbled"])]
        totals = [total + number for total, number in zip(totals, numbers)]
        lines.append(table_line(row["file"], numbers))
    lines.append(table_line("**Total**", totals))
    return "\n".join(lines)


def table_line(name, numbers):
    pages, no_text, garbled = numbers
    return f"| {name} | {pages} | {no_text} | {garbled} | {pages - no_text - garbled} |"


if __name__ == "__main__":
    all_chunks, full_report = load_notes()
    print(report_table(full_report))
    print(f"\n{len(all_chunks)} chunks")
