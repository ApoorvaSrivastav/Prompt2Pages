"""Deterministic sampling and reproducibility helpers."""
import hashlib
import random
from typing import Any


def fineweb_document_partition(
    document_id: str,
    *,
    namespace: str,
    seed_threshold_numerator: int,
    seed_threshold_denominator: int,
) -> str:
    """Assign a canonical document ID to the frozen seed/evaluation split.

    This is independent of text, stream position, batching, and process state.
    Split settings are required keyword arguments so callers must use the
    recorded protocol configuration rather than hidden defaults.
    """
    if not isinstance(document_id, str):
        raise TypeError("document_id must be a string")
    if len(document_id) != 64 or any(char not in "0123456789abcdef" for char in document_id):
        raise ValueError("document_id must be a canonical lowercase 64-character SHA-256 hex string")
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("namespace must be a non-empty string")
    if (not isinstance(seed_threshold_numerator, int)
            or isinstance(seed_threshold_numerator, bool)
            or not isinstance(seed_threshold_denominator, int)
            or isinstance(seed_threshold_denominator, bool)
            or seed_threshold_denominator <= 0
            or not 0 <= seed_threshold_numerator <= seed_threshold_denominator):
        raise ValueError("seed threshold must be a valid integer fraction in [0, 1]")

    hash_input = namespace.encode("utf-8") + b"\0" + document_id.encode("utf-8")
    digest = hashlib.sha256(hash_input).digest()
    hash_value = int.from_bytes(digest, byteorder="big", signed=False)
    threshold = ((1 << 256) * seed_threshold_numerator) // seed_threshold_denominator
    return "seed" if hash_value < threshold else "evaluation"


def partition_provenance(dataset: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    """Build the manifest-ready dataset, stream, and frozen split description."""
    required_dataset = (
        "repository", "configuration", "revision", "streaming", "random_seed",
        "shuffle_buffer_size", "batch_size",
    )
    missing = [key for key in required_dataset if key not in dataset or dataset[key] in (None, "")]
    revision = dataset.get("revision")
    if missing:
        raise ValueError(f"dataset configuration is missing required values: {', '.join(missing)}")
    if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("dataset revision must be a full lowercase 40-character commit SHA")
    if not isinstance(dataset["streaming"], bool):
        raise TypeError("dataset streaming must be a boolean")
    if (not isinstance(dataset["random_seed"], int) or isinstance(dataset["random_seed"], bool)):
        raise TypeError("dataset random_seed must be an integer")
    for key in ("shuffle_buffer_size", "batch_size"):
        if not isinstance(dataset[key], int) or isinstance(dataset[key], bool) or dataset[key] <= 0:
            raise ValueError(f"dataset {key} must be a positive integer")
    required_split = (
        "protocol_version", "hash_algorithm", "namespace", "assignment_key",
        "seed_threshold_numerator", "seed_threshold_denominator",
        "seed_target_documents", "evaluation_target_documents", "selection_policy",
    )
    missing = [key for key in required_split if key not in split]
    if missing:
        raise ValueError(f"split configuration is missing required values: {', '.join(missing)}")
    if split["protocol_version"] != "v1":
        raise ValueError("unsupported partition protocol version")
    frozen_v1 = {
        "hash_algorithm": "sha256",
        "assignment_key": "document_id",
        "namespace": "prompt2pages:fineweb:split:v1",
        "seed_threshold_numerator": 1,
        "seed_threshold_denominator": 5,
        "selection_policy": "first_unique_documents_in_pinned_stream",
    }
    incompatible = [key for key, expected in frozen_v1.items() if split[key] != expected]
    if incompatible:
        details = ", ".join(f"{key} must be {frozen_v1[key]!r}" for key in incompatible)
        raise ValueError(f"incompatible settings for partition protocol v1: {details}")
    return {
        "dataset_repository": dataset["repository"],
        "dataset_configuration": dataset["configuration"],
        "dataset_revision": revision,
        "stream_config": {
            "streaming": dataset["streaming"],
            "random_seed": dataset["random_seed"],
            "shuffle_buffer_size": dataset["shuffle_buffer_size"],
            "batch_size": dataset["batch_size"],
        },
        "split": {key: split[key] for key in required_split},
        "threshold_semantics": "seed if unsigned_big_endian_sha256 < floor(2**256 * numerator / denominator); otherwise evaluation",
    }


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)


def inclusion_probability(population_size: int, proposed_sample_size: int) -> float:
    """Return the proposed within-stratum inclusion probability.

    This helper only validates design arithmetic.  It never draws or selects
    records.  A proposed census is represented by ``pi = 1.0``.
    """
    if (not isinstance(population_size, int) or isinstance(population_size, bool)
            or population_size <= 0):
        raise ValueError("population_size must be a positive integer")
    if (not isinstance(proposed_sample_size, int) or isinstance(proposed_sample_size, bool)
            or proposed_sample_size < 0 or proposed_sample_size > population_size):
        raise ValueError("proposed_sample_size must be an integer in [0, population_size]")
    return proposed_sample_size / population_size


def validate_stratified_allocation(
    strata: list[tuple[str, int, int]],
) -> dict[str, Any]:
    """Validate proposed stratum sizes and return design-only allocation totals.

    ``strata`` contains ``(stratum_id, population_size, proposed_sample_size)``.
    The function validates inclusion probabilities but deliberately does not
    generate IDs, select rows, or create a sample manifest.
    """
    seen: set[str] = set()
    total_population = 0
    total_proposed = 0
    probabilities: dict[str, float] = {}
    for stratum_id, population_size, proposed_sample_size in strata:
        if not isinstance(stratum_id, str) or not stratum_id:
            raise ValueError("stratum_id must be a non-empty string")
        if stratum_id in seen:
            raise ValueError(f"duplicate stratum_id: {stratum_id}")
        seen.add(stratum_id)
        probabilities[stratum_id] = inclusion_probability(population_size, proposed_sample_size)
        total_population += population_size
        total_proposed += proposed_sample_size
    return {
        "strata_count": len(strata),
        "total_stratum_population": total_population,
        "total_proposed_sample_size": total_proposed,
        "inclusion_probabilities": probabilities,
        "valid": True,
    }
