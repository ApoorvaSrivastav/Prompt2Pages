import pandas as pd

from prompt2pages.data.seed_duplicate_classification import (
    classify_candidates,
    normalize_whitespace,
)


def test_normalized_text_and_relationship_classification():
    chunks = pd.DataFrame([
        {"chunk_id": "a0", "document_id": "doc-a", "source": "GitHub", "chunk_index": 0, "start_offset": 0, "end_offset": 10, "chunk_text": "same text"},
        {"chunk_id": "a1", "document_id": "doc-a", "source": "GitHub", "chunk_index": 1, "start_offset": 5, "end_offset": 15, "chunk_text": "same  text"},
        {"chunk_id": "b0", "document_id": "doc-b", "source": "arXiv", "chunk_index": 0, "start_offset": 0, "end_offset": 9, "chunk_text": "same text"},
    ])
    candidates = pd.DataFrame([
        {"chunk_id_left": "a0", "chunk_id_right": "a1", "similarity": 0.996},
        {"chunk_id_left": "a0", "chunk_id_right": "b0", "similarity": 0.951},
    ])
    result = classify_candidates(candidates, chunks)
    same = result[result["document_relation"] != "cross_document"].iloc[0]
    cross = result[result["document_relation"] == "cross_document"].iloc[0]
    assert normalize_whitespace("same  text\n") == "same text"
    assert same["threshold_band"] == ">=0.995"
    assert bool(same["is_neighbouring_chunk_position"])
    assert bool(same["offsets_overlap"])
    assert bool(same["whitespace_normalized_exact_text"])
    assert cross["manual_inspection_recommended"]
    assert cross["document_relation"] == "cross_document"


def test_raw_and_normalized_duplicate_pairs():
    chunks = pd.DataFrame([
        {"chunk_id": "a", "document_id": "d", "source": "x", "chunk_index": 0, "start_offset": 0, "end_offset": 4, "chunk_text": "same"},
        {"chunk_id": "b", "document_id": "d", "source": "x", "chunk_index": 1, "start_offset": 4, "end_offset": 8, "chunk_text": "same"},
        {"chunk_id": "c", "document_id": "d", "source": "x", "chunk_index": 2, "start_offset": 8, "end_offset": 12, "chunk_text": "same  "},
    ])
    candidates = pd.DataFrame([
        {"chunk_id_left": "a", "chunk_id_right": "b", "similarity": 0.95},
        {"chunk_id_left": "a", "chunk_id_right": "c", "similarity": 0.95},
    ])
    result = classify_candidates(candidates, chunks)
    assert result["raw_exact_text"].tolist() == [True, False]
    assert result["whitespace_normalized_exact_text"].tolist() == [True, True]
