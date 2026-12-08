"""Validate corpus and question CSVs before building any retrieval index."""

import csv
import hashlib
import io


CHUNK_FIELDS = ("chunk_id", "text", "document", "page")
QUESTION_FIELDS = (
    "question_id", "question", "question_type", "document", "page", "correct_chunk_id",
)
QUESTION_TYPES = ("direct", "paraphrased")


def read_csv(path, fields, content):
    """Return required fields and the SHA-256 of the same bytes we parsed."""
    try:
        stream = io.StringIO(content.decode("utf-8-sig"), newline="")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} must be a UTF-8 CSV.") from error

    reader = csv.DictReader(stream, strict=True)
    rows = []
    try:
        headers = reader.fieldnames or []
        missing_fields = sorted(set(fields) - set(headers))
        if missing_fields:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing_fields)}.")
        if len(headers) != len(set(headers)):
            raise ValueError(f"{path} has duplicate column names.")
        if any(not name.strip() for name in headers):
            raise ValueError(f"{path} needs nonempty column names.")

        for row in reader:
            location = f"{path}:{reader.line_num}"
            if None in row:
                raise ValueError(f"{location} has more values than columns.")
            missing = [field for field, value in row.items() if value is None]
            if missing:
                raise ValueError(f"{location} is missing cells for: {', '.join(missing)}.")
            for field in fields:
                if not row[field] or not row[field].strip():
                    raise ValueError(f"{location} needs a nonempty {field}.")
            rows.append((location, {field: row[field] for field in fields}))
    except csv.Error as error:
        raise ValueError(f"{path}:{reader.line_num} has invalid CSV: {error}.") from error

    if not rows:
        raise ValueError(f"{path} must contain at least one data row.")
    return rows, hashlib.sha256(content).hexdigest()


def positive_page(value, location):
    try:
        page = int(value)
    except ValueError:
        raise ValueError(f"{location} needs a positive integer page.") from None
    if page < 1:
        raise ValueError(f"{location} needs a positive integer page.")
    return page


def load_chunks(path, content):
    rows, digest = read_csv(path, CHUNK_FIELDS, content)
    chunks = {}
    for location, row in rows:
        chunk_id = row["chunk_id"]
        if chunk_id in chunks:
            raise ValueError(f"{location} repeats chunk_id {chunk_id!r}.")
        row["page"] = positive_page(row["page"], location)
        chunks[chunk_id] = row
    return chunks, digest


def load_questions(path, chunks):
    rows, digest = read_csv(path, QUESTION_FIELDS, path.read_bytes())
    questions = []
    seen_ids = set()
    for location, row in rows:
        question_id = row["question_id"]
        if question_id in seen_ids:
            raise ValueError(f"{location} repeats question_id {question_id!r}.")
        seen_ids.add(question_id)

        if row["question_type"] not in QUESTION_TYPES:
            raise ValueError(f"{location} needs question_type 'direct' or 'paraphrased'.")
        row["page"] = positive_page(row["page"], location)
        gold_id = row["correct_chunk_id"]
        if gold_id not in chunks:
            raise ValueError(f"{location} references unknown correct_chunk_id {gold_id!r}.")
        gold = chunks[gold_id]
        if row["document"] != gold["document"] or row["page"] != gold["page"]:
            raise ValueError(f"{location} document and page must match gold chunk {gold_id!r}.")
        questions.append(row)
    return questions, digest
