"""A helper for tests that apply change lists: apply requires a summary for every session."""

from collections.abc import Iterable, Sequence
from typing import Any

from memjoin.core.batch import Batch


def with_summaries(
    session_ids: Iterable[int], items: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """`items`, plus a default summary for every session that has none of its own."""
    given = {item.get("session") for item in items if item.get("op") == "summary"}
    extra = [
        {"op": "summary", "session": f"s{sid}", "text": "the session"}
        for sid in session_ids
        if f"s{sid}" not in given
    ]
    return [*items, *extra]


def summarised(batch: Batch, items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return with_summaries((part.session.id for part in batch.parts), items)
