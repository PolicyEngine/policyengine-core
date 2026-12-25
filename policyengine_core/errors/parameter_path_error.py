"""Failures when resolving dotted parameter paths."""


class ParameterPathError(ValueError):
    """A failed path segment, with an optional nearby child name."""

    def __init__(
        self,
        path: str,
        segment: str,
        *,
        suggestion: str | None = None,
        detail: str = "",
    ) -> None:
        """Record the requested path and the part that failed."""
        self.path = path
        self.segment = segment
        self.suggestion = suggestion
        name = segment.split("[", 1)[0] if segment.count("[") == 1 else segment
        summary = f"Could not find the parameter {path} (failed at {name})."
        if "[" in segment and not segment.endswith("]"):
            summary = f"Missing closing bracket in parameter path '{path}'."
        if suggestion:
            summary += f" Did you mean '{suggestion}'?"
        super().__init__(summary)
        # Preserve the summary consumed by existing callers. Python displays
        # the specific bracket diagnostic just below it in tracebacks.
        self.message = summary
        if detail:
            self.message += " " + detail
            self.add_note(detail)
