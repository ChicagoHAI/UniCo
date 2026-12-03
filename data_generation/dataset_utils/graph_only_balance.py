"""Helpers for balancing graph-only query answer labels."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional


BINARY_LABELS = ["Yes", "No"]
MULTI_CHOICE_LABELS = ["A", "B", "C", "D"]
# multi_answer is balanced on the number of correct options among its four options.
MULTI_ANSWER_LABELS = ["0", "1", "2"]


def answer_balance_label(query_format: str, correct_options: str) -> str:
    """Return the label a result is balanced on: its correct options, or for multi_answer how many are correct."""
    if query_format == "multi_answer":
        return str(len([label for label in correct_options.split(",") if label]))
    return correct_options


def compute_target_answer_counts(labels: List[str], num_examples: int) -> Dict[str, int]:
    base = num_examples // len(labels)
    remainder = num_examples % len(labels)
    return {
        label: base + (1 if idx < remainder else 0)
        for idx, label in enumerate(labels)
    }


def select_most_underfilled_label(
    target_counts: Dict[str, int],
    current_counts: Dict[str, int],
) -> Optional[str]:
    remaining = [
        label for label, target in target_counts.items()
        if current_counts.get(label, 0) < target
    ]
    if not remaining:
        return None
    return max(
        remaining,
        key=lambda label: (target_counts[label] - current_counts.get(label, 0), -list(target_counts).index(label)),
    )


def select_least_filled_label(labels: List[str], current_counts: Dict[str, int], excluded: Iterable[str]) -> str:
    """Return the label with the fewest records among labels not excluded, ties broken by label order."""
    excluded = set(excluded)
    candidates = [label for label in labels if label not in excluded]
    if not candidates:
        raise ValueError(f"No selectable label: all of {labels} are excluded")
    return min(candidates, key=lambda label: (current_counts[label], labels.index(label)))


def count_answer_labels(records: List[Dict], result_key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for record in records:
        label = answer_balance_label(record["query_format"], record[result_key]["correct_options"])
        counts[label] = counts.get(label, 0) + 1
    return counts
