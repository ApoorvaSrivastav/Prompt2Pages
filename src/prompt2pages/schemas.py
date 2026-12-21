"""Serializable records for source documents, chunks, and future detections.

The module keeps provenance explicit: document records describe source data,
chunk records point back to exact document text spans, and detection records
reserve a run-specific shape for later model outputs.
"""

# Postponed evaluation supports forward references and modern type annotations.
from __future__ import annotations

# Dataclass helpers define compact immutable records and convert them to mappings.
from dataclasses import asdict, dataclass, field
# hashlib computes deterministic SHA-256 identifiers and content fingerprints.
import hashlib
# json creates a stable ID payload and stores arbitrary metadata safely.
import json
# Any covers external dataset values; Mapping accepts dict-like source rows.
from typing import Any, Mapping


def stable_document_id(source: str, dataset_config: str, source_document_id: Any, text: str) -> str:
    """Build a repeatable ID from dataset identity and source ID or text hash."""
    # Prefer the dataset's ID; use the content hash when that ID is absent.
    identity = ("source-id", str(source_document_id)) if source_document_id not in (None, "") else ("text", hashlib.sha256(text.encode("utf-8")).hexdigest())
    # Include dataset and configuration so IDs from different inputs stay distinct.
    payload = json.dumps([source, dataset_config, identity], ensure_ascii=False, separators=(",", ":"))
    # Hash the canonical payload to produce a fixed-length internal identifier.
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def stable_chunk_id(document_id: str, chunking_run_id: str, chunk_index: int) -> str:
    """Return a deterministic chunk identity scoped to its producing run."""
    payload = json.dumps([document_id, chunking_run_id, chunk_index], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Freeze documents after construction so accidental pipeline mutation is avoided.
@dataclass(frozen=True)
class DocumentRecord:
    # Internal deterministic key used to join all downstream artifacts.
    document_id: str
    # Original dataset-provided identifier, when the source has one.
    source_document_id: str | None
    # Unmodified document text from the source record.
    text: str
    # SHA-256 fingerprint of the exact UTF-8 encoded source text.
    text_hash: str
    # Dataset/repository identity, such as Hugging Face's dataset name.
    source: str
    # Source page URL, if provided by the dataset.
    url: str | None = None
    # Source crawl or dump label, if available.
    dump: str | None = None
    # Source timestamp or date string, if available.
    date: str | None = None
    # Original storage path, if available.
    file_path: str | None = None
    # Dataset's predicted language label, if present.
    language: str | None = None
    # Confidence score associated with the source language label.
    language_score: float | None = None
    # Token count supplied by the source dataset (not the chunk tokenizer).
    source_token_count: int | None = None
    # Dataset configuration/subset used to obtain the source row.
    dataset_config: str | None = None
    # Immutable upstream dataset revision, when specified.
    dataset_revision: str | None = None
    # Identifier for the ingestion execution that created this record.
    ingestion_run_id: str | None = None
    # JSON-serializable source fields not mapped to named attributes.
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_fineweb(cls, record: Mapping[str, Any], *, source: str, dataset_config: str, dataset_revision: str | None = None, ingestion_run_id: str | None = None) -> "DocumentRecord":
        """Map a FineWeb-like row without discarding fields unknown to this schema."""
        # Read the source text while tolerating missing or non-string values.
        text = record.get("text")
        # Canonical text is always a string, with missing values represented as empty.
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        # Preserve the source ID separately for traceability and stable ID creation.
        source_id = record.get("id")
        # These source columns have dedicated canonical fields rather than metadata.
        known = {"id", "text", "url", "dump", "date", "file_path", "language", "language_score", "token_count"}
        # Populate canonical attributes while leaving absent optional values as None.
        return cls(
            # Derive the same internal ID whenever the same source identity is processed.
            document_id=stable_document_id(source, dataset_config, source_id, text),
            # Convert non-string source identifiers to strings for consistent storage.
            source_document_id=None if source_id is None else str(source_id), text=text,
            # Hash source text independently so content changes can be detected.
            text_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(), source=source,
            # Copy the known FineWeb metadata without renaming its meaning.
            url=record.get("url"), dump=record.get("dump"), date=record.get("date"), file_path=record.get("file_path"),
            # Keep the dataset's language annotation and token count as source provenance.
            language=record.get("language"), language_score=record.get("language_score"), source_token_count=record.get("token_count"),
            # Attach the dataset selection and execution details for reproducibility.
            dataset_config=dataset_config, dataset_revision=dataset_revision, ingestion_run_id=ingestion_run_id,
            # Retain extra source columns so schema evolution does not lose information.
            metadata={k: v for k, v in record.items() if k not in known},
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a storage-ready mapping, encoding metadata as Parquet-safe JSON."""
        # Convert the dataclass and nested values to a normal dictionary.
        result = asdict(self)
        # JSON text preserves arbitrary source-only fields and is Parquet-safe
        # even when the current sample has no unknown fields (empty structs).
        result["metadata"] = json.dumps(self.metadata, ensure_ascii=False, default=str, sort_keys=True)
        # Return a fresh mapping rather than exposing internal record state.
        return result


# Freeze chunks because their text span and lineage must remain consistent.
@dataclass(frozen=True)
class ChunkRecord:
    # Deterministic identifier for this document-span and chunking setup.
    chunk_id: str
    # Foreign key to the source DocumentRecord.
    document_id: str
    # Zero-based position that preserves the source document's chunk order.
    chunk_index: int
    # Exact source-text substring represented by this chunk.
    text: str
    # Number of tokens measured with tokenizer_name, not FineWeb's source count.
    token_count: int
    # Tokenizer identifier used when boundaries and token count were computed.
    tokenizer_name: str
    # Immutable tokenizer repository revision used for this chunk.
    tokenizer_revision: str | None
    # Whether tokenizer-added special tokens were included in chunk boundaries.
    add_special_tokens: bool
    # Inclusive start character offset in the original document.
    start_offset: int
    # Exclusive end character offset in the original document.
    end_offset: int
    # Original ingestion execution that persisted the parent document.
    ingestion_run_id: str
    # Identifier of the execution that produced this chunk.
    chunking_run_id: str
    # Serialized chunk parameters used to create this chunk.
    chunking_config_reference: str

    def to_dict(self) -> dict[str, Any]:
        """Convert the immutable chunk record into a storage-ready mapping."""
        # asdict also ensures all dataclass fields are included consistently.
        return asdict(self)


# Freeze detection outputs so one experiment's results remain immutable records.
@dataclass(frozen=True)
class DetectionRecord:
    # Parent document key; always present for document- and chunk-level outputs.
    document_id: str
    # Parent chunk key for chunk detections, or None for document-level detections.
    chunk_id: str | None
    # Name of the processing stage that emitted this result.
    detection_stage: str
    # Model or detector identifier used for the result.
    model_name: str
    # Model revision or commit, when the model source exposes one.
    model_revision: str | None
    # Unique experiment execution key prevents runs from overwriting one another.
    experiment_run_id: str
    # Pointer or serialized form of the settings used during execution.
    configuration_reference: str
    # Original unmodified detector output for later review and reprocessing.
    raw_model_output: Any
    # Optional standardized scalar score derived from the raw output.
    normalised_score: float | None = None
    # Additional timing, hardware, or execution details for auditability.
    execution_metadata: dict[str, Any] = field(default_factory=dict)

