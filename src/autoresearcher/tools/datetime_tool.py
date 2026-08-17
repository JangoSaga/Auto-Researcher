"""Current-datetime tool.

Small but important: the model's training is frozen in the past, so it has no
idea what "today" is. Any question involving 'now', 'current', or a relative
date ("how old is X as of today") needs this ground-truth anchor.
"""

from __future__ import annotations

from datetime import UTC, datetime

from autoresearcher.tools.base import Tool


def current_datetime() -> str:
    now = datetime.now(UTC)
    return now.strftime("%Y-%m-%d %H:%M:%S UTC, %A")


datetime_tool = Tool(
    name="get_current_datetime",
    description=(
        "Return the current UTC date and time. Call this whenever the question "
        "involves 'today', 'now', 'current', 'this year', or any relative date."
    ),
    parameters={"type": "object", "properties": {}, "required": []},
    func=current_datetime,
)
