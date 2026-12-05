"""Deterministic, offline data handling for retrieval evaluation.

This module deliberately contains no retrieval implementation.  It normalizes
the two supported input formats and provides the small, side-effect-free
ranking scorer shared by the command-line runner and tests.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import ir_measures


class EvaluationError(ValueError):
    """A static, safe validation error for an evaluation input."""


@dataclass(frozen=True, slots=True)
class Document:
    id: str
    source: str
    path: str
    text: str


@dataclass(frozen=True, slots=True)
class Query:
    id: str
    text: str
    group: str
    grades: Mapping[str, int]
    rationale: str
    required: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Dataset:
    documents: tuple[Document, ...]
    queries: tuple[Query, ...]
    input_format: str
    corpus_sha256: str = ""
    queries_sha256: str = ""
    qrels_sha256: str = ""


def _duplicate_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvaluationError("duplicate JSON key")
        result[key] = value
    return result


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_duplicate_object)
    except EvaluationError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise EvaluationError("invalid JSON input") from exc


def _iter_jsonl(path: Path):
    try:
        handle = path.open("r", encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise EvaluationError("invalid BEIR input") from exc
    with handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                item = json.loads(line, object_pairs_hook=_duplicate_object)
            except EvaluationError:
                raise
            except json.JSONDecodeError as exc:
                raise EvaluationError("invalid BEIR input") from exc
            if not isinstance(item, dict):
                raise EvaluationError("invalid BEIR record")
            yield item


def _string(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError("missing required field")
    if "\0" in value:
        raise EvaluationError("invalid text field")
    try:
        value.encode("utf-8")
    except UnicodeError as exc:
        raise EvaluationError("invalid text field") from exc
    return value


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _freeze_grades(value: Any, valid_ids: set[str], *, max_grade: int | None) -> Mapping[str, int]:
    if not isinstance(value, dict):
        raise EvaluationError("invalid grades")
    grades: dict[str, int] = {}
    for document_id, grade in value.items():
        if not isinstance(document_id, str) or document_id not in valid_ids:
            raise EvaluationError("dangling document reference")
        if isinstance(grade, bool) or not isinstance(grade, int) or grade < 0 or (max_grade is not None and grade > max_grade):
            raise EvaluationError("invalid grades")
        grades[document_id] = grade
    return MappingProxyType(dict(sorted(grades.items())))


def _required(value: Any, grades: Mapping[str, int]) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise EvaluationError("invalid required documents")
    if len(value) != len(set(value)):
        raise EvaluationError("invalid required documents")
    result: list[str] = []
    for document_id in value:
        if grades.get(document_id, 0) <= 0:
            raise EvaluationError("invalid required documents")
        result.append(document_id)
    return tuple(result)


def _bundle(path: Path) -> Dataset:
    payload = _load_json(path)
    if not isinstance(payload, dict) or type(payload.get("version")) is not int or payload["version"] != 1:
        raise EvaluationError("invalid dataset bundle")
    documents_value = payload.get("documents")
    queries_value = payload.get("queries")
    if not isinstance(documents_value, list) or not documents_value or not isinstance(queries_value, list) or not queries_value:
        raise EvaluationError("missing required field")
    documents: list[Document] = []
    document_ids: set[str] = set()
    for item in documents_value:
        if not isinstance(item, dict):
            raise EvaluationError("invalid document")
        document = Document(*(_string(item.get(name)) for name in ("id", "source", "path", "text")))
        if document.id in document_ids:
            raise EvaluationError("duplicate document identifier")
        document_ids.add(document.id)
        documents.append(document)
    queries: list[Query] = []
    query_ids: set[str] = set()
    for item in queries_value:
        if not isinstance(item, dict):
            raise EvaluationError("invalid query")
        query_id = _string(item.get("id"))
        if query_id in query_ids:
            raise EvaluationError("duplicate query identifier")
        query_ids.add(query_id)
        grades = _freeze_grades(item.get("grades"), document_ids, max_grade=2)
        group = _string(item.get("group"))
        if (group.casefold() == "answerless") != (not any(grade > 0 for grade in grades.values())):
            raise EvaluationError("invalid group relevance")
        queries.append(Query(
            query_id, _string(item.get("text")), group, grades,
            _string(item.get("rationale")), _required(item.get("required"), grades),
        ))
    documents.sort(key=lambda document: document.id)
    queries.sort(key=lambda query: query.id)
    corpus = [{"id": doc.id, "source": doc.source, "path": doc.path, "text": doc.text} for doc in documents]
    qrels = [{"id": query.id, "grades": dict(query.grades), "required": list(query.required)} for query in queries]
    query_data = [{"id": query.id, "text": query.text, "group": query.group, "rationale": query.rationale} for query in queries]
    return Dataset(tuple(documents), tuple(queries), "bundle", _canonical_hash(corpus), _canonical_hash(query_data), _canonical_hash(qrels))


def _chunk_beir(title: str, text: str, splitter: Any) -> list[str]:
    content = (title + "\n\n" + text).strip()
    _string(content)
    try:
        chunks = [chunk for chunk in splitter.chunks(content) if chunk.strip()]
    except ValueError as exc:
        raise EvaluationError("invalid BEIR corpus") from exc
    if not chunks:
        raise EvaluationError("BEIR source has no indexable chunks")
    return chunks


def _beir(directory: Path, query_limit: int | None) -> Dataset:
    if query_limit is not None and (isinstance(query_limit, bool) or not isinstance(query_limit, int) or query_limit <= 0):
        raise EvaluationError("invalid query limit")
    try:
        from semantic_text_splitter import TextSplitter
        splitter = TextSplitter(800, overlap=100, trim=False)
    except ImportError as exc:
        raise EvaluationError("text splitter unavailable") from exc
    source_ids: set[str] = set()
    documents: list[Document] = []
    for record in _iter_jsonl(directory / "corpus.jsonl"):
        source_id = _string(record.get("_id"))
        if source_id in source_ids:
            raise EvaluationError("duplicate document identifier")
        source_ids.add(source_id)
        title = record.get("title", "")
        text = record.get("text", "")
        if not isinstance(title, str) or not isinstance(text, str):
            raise EvaluationError("invalid BEIR corpus")
        chunks = _chunk_beir(title, text, splitter)
        for ordinal, chunk in enumerate(chunks, start=1):
            chunk_id = hashlib.sha256(f"beir-chunk-v1\0{source_id}\0{ordinal}\0{chunk}".encode("utf-8")).hexdigest()
            documents.append(Document(chunk_id, source_id, source_id, chunk))
    query_texts: dict[str, str] = {}
    for record in _iter_jsonl(directory / "queries.jsonl"):
        query_id = _string(record.get("_id"))
        if query_id in query_texts:
            raise EvaluationError("duplicate query identifier")
        query_texts[query_id] = _string(record.get("text"))
    qrels: dict[str, dict[str, int]] = {}
    qrels_rows: list[dict[str, Any]] = []
    qrel_files = [directory / "qrels" / "test.tsv"]
    if not qrel_files[0].is_file():
        raise EvaluationError("missing BEIR qrels")
    for qrel_file in qrel_files:
        try:
            with qrel_file.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle, delimiter="\t")
                if reader.fieldnames != ["query-id", "corpus-id", "score"]:
                    raise EvaluationError("invalid BEIR qrels")
                for row in reader:
                    query_id = row.get("query-id")
                    source_id = row.get("corpus-id")
                    score = row.get("score")
                    if query_id not in query_texts or source_id not in source_ids:
                        raise EvaluationError("dangling document reference")
                    try:
                        grade = int(score) if score is not None else None
                    except ValueError as exc:
                        raise EvaluationError("invalid grades") from exc
                    if grade is None or grade < 0:
                        raise EvaluationError("invalid grades")
                    query_grades = qrels.setdefault(query_id, {})
                    if source_id in query_grades:
                        raise EvaluationError("duplicate qrels entry")
                    query_grades[source_id] = grade
                    qrels_rows.append({"query-id": query_id, "corpus-id": source_id, "score": grade})
        except EvaluationError:
            raise
        except (OSError, UnicodeError, csv.Error) as exc:
            raise EvaluationError("invalid BEIR qrels") from exc
    selected = [query_id for query_id, grades in qrels.items() if any(grade > 0 for grade in grades.values())]
    if not selected:
        raise EvaluationError("missing positive test qrels")
    selected.sort(key=lambda value: (hashlib.sha256(value.encode("utf-8")).hexdigest(), value))
    if query_limit is not None:
        selected = selected[:query_limit]
    queries = tuple(Query(query_id, query_texts[query_id], "beir", MappingProxyType(dict(sorted(qrels[query_id].items()))), "", ()) for query_id in sorted(selected))
    documents = sorted(documents, key=lambda document: document.id)
    indexed = [{"id": document.id, "source": document.source, "path": document.path, "text": document.text} for document in documents]
    selected_ids = set(selected)
    selected_rows = [row for row in qrels_rows if row["query-id"] in selected_ids]
    profile = {"splitter": "semantic-text-splitter:0.27.0", "capacity": 800, "overlap": 100, "trim": False}
    return Dataset(tuple(documents), queries, "beir", _canonical_hash({"documents": indexed, "profile": profile}), _canonical_hash([{"id": query.id, "text": query.text} for query in queries]), _canonical_hash(sorted(selected_rows, key=lambda row: (row["query-id"], row["corpus-id"]))))


def load_dataset(path: str | Path, *, input_format: str = "bundle", query_limit: int | None = None) -> Dataset:
    """Load one validated bundle or BEIR dataset without exposing input text in errors."""
    location = Path(path)
    if input_format == "bundle":
        if query_limit is not None:
            raise EvaluationError("query limit is only available for BEIR")
        return _bundle(location)
    if input_format == "beir":
        return _beir(location, query_limit)
    raise EvaluationError("invalid input format")


def describe(dataset: Dataset) -> dict[str, Any]:
    """Return stable, non-content metadata for a validated dataset."""
    input_sha256 = _canonical_hash({"format": dataset.input_format, "corpus": dataset.corpus_sha256, "queries": dataset.queries_sha256, "qrels": dataset.qrels_sha256})
    return {
        "input_format": dataset.input_format,
        "documents": len(dataset.documents),
        "queries": len(dataset.queries),
        "corpus_sha256": dataset.corpus_sha256,
        "queries_sha256": dataset.queries_sha256,
        "qrels_sha256": dataset.qrels_sha256,
        "input_sha256": input_sha256,
    }


def score_ranking(grades: Mapping[str, int], ranking: Sequence[str], *, cutoff: int = 10) -> dict[str, float | None]:
    """Score ordered source identifiers using linear-gain ``ir_measures`` metrics."""
    if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff <= 0:
        raise EvaluationError("invalid cutoff")
    normalized: dict[str, int] = {}
    for source_id, grade in grades.items():
        if not isinstance(source_id, str) or isinstance(grade, bool) or not isinstance(grade, int) or grade < 0:
            raise EvaluationError("invalid grades")
        normalized[source_id] = grade
    ranked = list(ranking[:cutoff])
    if any(not isinstance(source_id, str) for source_id in ranked):
        raise EvaluationError("invalid ranking")
    judged = sum(source_id in normalized for source_id in ranked) / len(ranked) if ranked else 0.0
    if not any(grade > 0 for grade in normalized.values()):
        return {"ndcg": None, "rr": None, "precision": None, "recall": None, "judged": float(judged)}
    query_id = "evaluation"
    qrels = [ir_measures.Qrel(query_id, f"__evaluation_real_{hashlib.sha256(source_id.encode('utf-8')).hexdigest()}", grade) for source_id, grade in normalized.items()]
    run: list[ir_measures.ScoredDoc] = []
    seen: set[str] = set()
    for rank, source_id in enumerate(ranked, start=1):
        run_id = f"__evaluation_real_{hashlib.sha256(source_id.encode('utf-8')).hexdigest()}"
        if source_id in seen:
            run_id = f"__evaluation_repeat_{rank}_{hashlib.sha256(source_id.encode('utf-8')).hexdigest()}"
            if source_id in normalized:
                qrels.append(ir_measures.Qrel(query_id, run_id, 0))
        seen.add(source_id)
        run.append(ir_measures.ScoredDoc(query_id, run_id, -float(rank)))
    measures = [ir_measures.nDCG @ cutoff, ir_measures.RR @ cutoff, ir_measures.P @ cutoff, ir_measures.R @ cutoff]
    values = ir_measures.calc_aggregate(measures, qrels, run)
    return {
        "ndcg": float(values[measures[0]]),
        "rr": float(values[measures[1]]),
        "precision": float(values[measures[2]]),
        "recall": float(values[measures[3]]),
        "judged": float(judged),
    }
