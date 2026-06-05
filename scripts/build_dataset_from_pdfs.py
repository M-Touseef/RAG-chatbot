"""Build a source-grounded badminton JSONL dataset from local BWF PDFs.

The generated records keep the app's existing `instruction` / `response`
fields, while adding source metadata that the chatbot can display.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "raw_document"
DEFAULT_OUTPUT = ROOT / "badminton_dataset.jsonl"
DEFAULT_CHUNKS = ROOT / "source_chunks.jsonl"
DEFAULT_REPORT = ROOT / "dataset_report.md"


@dataclass
class PdfMeta:
    source_file: str
    source_title: str
    source_section: str
    effective_date: str
    version: str
    category: str
    page_count: int


def clean_text(text: str) -> str:
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return text.strip()


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "badminton"


def display_title(text: str) -> str:
    title = text.title() if text.isupper() else text
    return (
        title.replace("Bwf", "BWF")
        .replace("Of", "of")
        .replace("And", "and")
        .replace("The", "the")
    )


def extract_meta(pdf_path: Path, first_page_text: str, page_count: int) -> PdfMeta:
    text = clean_text(first_page_text)
    section_match = re.search(r"BWF Statutes,\s*Section\s*([^:]+):", text, re.I)
    source_section = section_match.group(1).strip() if section_match else ""

    in_force_match = re.search(
        r"In Force:\s*([0-9]{1,2}/[0-9]{1,2}/[0-9]{4})\.?\s+Version\s+([0-9A-Za-z. ()]+)",
        first_page_text,
        re.I,
    )
    effective_date = clean_text(in_force_match.group(1)) if in_force_match else ""
    version = clean_text(in_force_match.group(2)).rstrip(".") if in_force_match else ""

    title = ""
    lines = [clean_text(line) for line in first_page_text.splitlines() if clean_text(line)]
    for index, line in enumerate(lines):
        if "BWF Statutes" in line:
            title_parts = []
            for candidate in lines[index + 1 :]:
                if candidate.lower().startswith("in force"):
                    break
                title_parts.append(candidate)
            title = clean_text(" ".join(title_parts))
            break
    if not title:
        title = pdf_path.stem

    return PdfMeta(
        source_file=pdf_path.name,
        source_title=display_title(title),
        source_section=source_section,
        effective_date=effective_date,
        version=version,
        category=slugify(title),
        page_count=page_count,
    )


def is_noise_line(line: str) -> bool:
    if not line:
        return True
    if re.fullmatch(r"Page \d+ of \d+", line, re.I):
        return True
    if re.fullmatch(r"\.{5,}.*", line):
        return True
    if re.search(r"\.{6,}\s*\d+$", line):
        return True
    if line.startswith("BWF Statutes, Section") and "Page" in line:
        return True
    return False


def page_lines(page) -> list[str]:
    text = page.extract_text() or ""
    lines = []
    for raw_line in text.splitlines():
        line = clean_text(raw_line)
        if not is_noise_line(line):
            lines.append(line)
    return lines


CLAUSE_RE = re.compile(r"^((?:\d+\.)+\d+\.?|\d+\.)(?:\s+)(.+)$")
PART_RE = re.compile(r"^(PART\s+\d+\.|APPENDIX\s+\d+\.?)\s+(.+)$", re.I)


def clause_depth(clause: str) -> int:
    return clause.strip(".").count(".") + 1


def clause_top(clause: str) -> int:
    return int(clause.split(".", 1)[0])


def is_probable_clause(clause: str, last_top_clause: int) -> bool:
    # PDF line wrapping can place cross-references such as "7.5.1" at the
    # beginning of a continuation line. Real clauses should not jump ahead
    # several top-level sections from the current reading position.
    top = clause_top(clause)
    return top <= last_top_clause + 1


def add_chunk(chunks: list[dict], current: dict | None) -> None:
    if not current:
        return
    text = clean_text(" ".join(current.pop("_parts")))
    if len(text.split()) < 4:
        return
    current["text"] = text
    chunks.append(current)


def extract_chunks(pdf_path: Path) -> tuple[PdfMeta, list[dict]]:
    reader = PdfReader(str(pdf_path))
    first_text = reader.pages[0].extract_text() or ""
    meta = extract_meta(pdf_path, first_text, len(reader.pages))

    chunks: list[dict] = []
    current: dict | None = None
    current_heading = ""
    current_part = ""
    last_top_clause = 0

    for page_index, page in enumerate(reader.pages, start=1):
        for line in page_lines(page):
            part_match = PART_RE.match(line)
            if part_match:
                current_part = clean_text(line)
                continue

            clause_match = CLAUSE_RE.match(line)
            if clause_match:
                clause = clause_match.group(1).rstrip(".")
                body = clause_match.group(2)
                if not is_probable_clause(clause, last_top_clause):
                    if current:
                        current["_parts"].append(line)
                        current["page_end"] = page_index
                    continue

                add_chunk(chunks, current)
                last_top_clause = max(last_top_clause, clause_top(clause))
                if clause_depth(clause) == 1:
                    current_heading = body

                current = {
                    "source_file": meta.source_file,
                    "source_title": meta.source_title,
                    "source_section": meta.source_section,
                    "source_clause": clause,
                    "source_heading": current_heading,
                    "source_part": current_part,
                    "effective_date": meta.effective_date,
                    "version": meta.version,
                    "category": meta.category,
                    "page_start": page_index,
                    "page_end": page_index,
                    "_parts": [body],
                }
                continue

            if current:
                current["_parts"].append(line)
                current["page_end"] = page_index

    add_chunk(chunks, current)
    return meta, chunks


def make_question(chunk: dict) -> str:
    title = chunk["source_title"]
    clause = chunk["source_clause"]
    heading = chunk.get("source_heading")

    if "Laws Of Badminton" in title or "Law" in title:
        if heading:
            return f"What does badminton Law {clause} say about {heading.lower()}?"
        return f"What does badminton Law {clause} state?"

    if "World Ranking" in title:
        if heading:
            return f"What does World Ranking System clause {clause} say about {heading.lower()}?"
        return f"What does World Ranking System clause {clause} state?"

    if "Judicial" in title:
        if heading:
            return f"What does Judicial Procedures clause {clause} say about {heading.lower()}?"
        return f"What does Judicial Procedures clause {clause} state?"

    return f"What does {title} clause {clause} state?"


def make_answer(chunk: dict) -> str:
    text = chunk["text"]
    if text[:1].islower():
        text = text[:1].upper() + text[1:]
    if text.endswith("; and"):
        text = text[:-5]
    if text.endswith(";"):
        text = text[:-1]
    if text[-1:] not in ".?!:":
        text += "."
    return text


def chunk_to_record(chunk: dict) -> dict:
    record_id = slugify(
        f"{chunk['source_section']}-{chunk['source_clause']}-{chunk['source_title']}"
    )
    return {
        "id": record_id,
        "instruction": make_question(chunk),
        "response": make_answer(chunk),
        "category": chunk["category"],
        "source_title": chunk["source_title"],
        "source_section": chunk["source_section"],
        "source_clause": chunk["source_clause"],
        "source_heading": chunk.get("source_heading", ""),
        "source_part": chunk.get("source_part", ""),
        "source_file": chunk["source_file"],
        "page_start": chunk["page_start"],
        "page_end": chunk["page_end"],
        "effective_date": chunk["effective_date"],
        "version": chunk["version"],
        "verified": True,
    }


def is_useful_record(record: dict) -> bool:
    response = record["response"].strip()
    if response.endswith(":"):
        return False
    if response.endswith(":."):
        return False
    return True


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_report(path: Path, metas: list[PdfMeta], records: list[dict]) -> None:
    by_source: dict[str, int] = {}
    for record in records:
        by_source[record["source_file"]] = by_source.get(record["source_file"], 0) + 1

    lines = [
        "# Dataset Build Report",
        "",
        f"Generated records: {len(records)}",
        "",
        "## Sources",
    ]
    for meta in metas:
        lines.extend(
            [
                f"- {meta.source_file}",
                f"  - title: {meta.source_title}",
                f"  - section: {meta.source_section}",
                f"  - version: {meta.version}",
                f"  - effective date: {meta.effective_date}",
                f"  - pages: {meta.page_count}",
                f"  - records: {by_source.get(meta.source_file, 0)}",
            ]
        )

    lines.extend(
        [
            "",
            "## Notes",
            "- Records are generated from numbered clauses in the PDFs.",
            "- Answers are source-grounded extracts, not invented summaries.",
            "- Tables and diagrams may still need manual review where PDF text extraction is lossy.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_dataset(raw_dir: Path) -> tuple[list[PdfMeta], list[dict], list[dict]]:
    metas: list[PdfMeta] = []
    chunks: list[dict] = []
    for pdf_path in sorted(raw_dir.glob("*.pdf")):
        meta, pdf_chunks = extract_chunks(pdf_path)
        metas.append(meta)
        chunks.extend(pdf_chunks)

    records = [record for chunk in chunks if is_useful_record(record := chunk_to_record(chunk))]
    seen: set[str] = set()
    unique_records: list[dict] = []
    for record in records:
        key = record["instruction"].casefold()
        if key in seen:
            continue
        seen.add(key)
        unique_records.append(record)
    return metas, chunks, unique_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chunks-output", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    metas, chunks, records = build_dataset(args.raw_dir)
    if not records:
        raise SystemExit("No dataset records were generated from the PDFs.")

    write_jsonl(args.output, records)
    write_jsonl(args.chunks_output, chunks)
    write_report(args.report, metas, records)

    print(f"Generated {len(records)} records from {len(metas)} PDF files.")
    print(f"Dataset: {args.output}")
    print(f"Chunks: {args.chunks_output}")
    print(f"Report: {args.report}")


if __name__ == "__main__":
    main()
