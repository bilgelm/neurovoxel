"""Validation helpers for model formulas."""

# pyright: reportMissingTypeStubs=false

from formulaic.errors import FormulaParsingError
from formulaic.parser import DefaultFormulaParser
from formulaic.parser.types import Token
from formulaic.utils.code import (
    sanitize_variable_names,  # pyright: ignore[reportUnknownVariableType]
)


class SubjectTermError(ValueError):
    """Raised when a query uses the reserved subject identifier."""

    def __init__(self) -> None:
        """Provide a message the app can display next to the query."""
        super().__init__(
            "'subject' is not allowed as a query term. "
            "Please fix the query to proceed."
        )


def validate_query_subject(query: str) -> None:
    """Reject explicit subject references before evaluating a formula."""
    lhs, _, rhs = query.partition("~")
    if lhs.strip() == "subject":
        raise SubjectTermError

    try:
        tokens = DefaultFormulaParser().get_tokens(rhs)
        for token in tokens:
            normalized_token = token
            if token.kind is Token.Kind.PYTHON:
                # Normalize backtick-quoted names within Python transforms.
                normalized_token = token.copy_with_attrs(
                    token=sanitize_variable_names(token.token, {}, {})
                )
            if "subject" in normalized_token.required_variables:
                raise SubjectTermError
    except (FormulaParsingError, SyntaxError):
        # Leave syntax errors to the regular formula parser.
        return
