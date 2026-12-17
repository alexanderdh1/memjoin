"""What follows a hook that ended or lost a session: its task times are closed and its
transcript is copied. On this machine a detached job does it (`hook._job`); for another PC's
hook it is part of the item (`applying`). One set of rules for both (plan 0015, slice 3).

Stdlib and `memjoin.core` only.
"""

from collections.abc import Callable
from datetime import datetime

from memjoin.core.sessions import Session, Sessions
from memjoin.core.tasks import Tasks

Failed = Callable[[str, BaseException], None]  # (step, error): that step failed, the rest goes on
Copy = Callable[[str], None]


def end_session(
    ext_id: str, sessions: Sessions, tasks: Tasks, *, copy: Copy, failed: Failed
) -> None:
    """SessionEnd: the spans, then the copy, each failure apart (wave 2, A2.5)."""
    try:
        tasks.close_spans(sessions.get(ext_id).id)
    except Exception as exc:
        failed("tasks", exc)
    copy(ext_id)


def sweep(
    ext_id: str,
    sessions: Sessions,
    tasks: Tasks,
    *,
    last_write: Callable[[str], datetime | None],
    copy: Copy,
    swept: Callable[[Session], None],
    failed: Failed,
) -> None:
    """Close the sessions that were left open, all but `ext_id`, and drop the idle tasks."""
    for session in sessions.sweep_orphans(except_ext_id=ext_id, last_write=last_write):
        swept(session)
        try:  # spans first: the database alone, so a failing copy can't skip it
            tasks.close_spans(session.id)
        except Exception as exc:
            failed("tasks", exc)
        try:  # one bad transcript must not cost the others their copy
            copy(session.ext_id)
        except Exception as exc:
            failed("job", exc)
    try:  # spans a session's end left open (it never got that far, or failed): idempotent
        left_open = tasks.ended_with_open_spans()
    except Exception as exc:
        left_open = []
        failed("tasks", exc)
    for session_id in left_open:
        try:  # one session's failure doesn't hold back the others
            tasks.close_spans(session_id)
        except Exception as exc:
            failed("tasks", exc)
    try:
        tasks.drop_idle()
    except Exception as exc:
        failed("tasks", exc)
