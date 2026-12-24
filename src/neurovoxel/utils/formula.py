"""Formulaic model-matrix helpers."""

from __future__ import annotations

from typing import Any, cast


def columns_using_variable(matrix: object, variable: str) -> set[str]:
    """Return encoded columns for formula terms using a source variable."""
    # Formulaic does not provide type stubs, so keep its dynamic API at this
    # boundary and expose only the well-typed column-name result.
    model_matrix = cast("Any", matrix)
    model_spec: Any = model_matrix.model_spec
    if model_spec is None:
        msg = "Formulaic model matrix is missing its model specification."
        raise ValueError(msg)

    term_slices: dict[Any, slice] = model_spec.term_slices
    term_variables: dict[Any, set[str]] = model_spec.term_variables
    matrix_columns: Any = model_matrix.columns
    return {
        str(column)
        for term, term_slice in term_slices.items()
        if variable in term_variables[term]
        for column in matrix_columns[term_slice]
    }
