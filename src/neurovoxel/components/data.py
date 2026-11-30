"""Display data table."""

import streamlit as st
from pandas import DataFrame


def render_entity_table(entity_df: DataFrame) -> DataFrame:
    """Editable table: only 'name' is editable; validates uniqueness."""
    st.write("Types of images in dataset:")

    # Make only the 'name' column editable
    disabled_cols = [c for c in entity_df.columns if c != "name"]
    cols = list(entity_df.columns)
    # move the 'name' column to the beginning
    if "name" in cols:
        cols.remove("name")
        cols = ["name", *cols]

    edited_df = st.data_editor(
        entity_df,
        disabled=disabled_cols,
        key="entity_table_editor",
        width="content",
        column_order=cols,
        hide_index=True,
    )

    if "name" in edited_df and edited_df["name"].duplicated().any():
        st.error(
            "Entries in the 'name' column must be unique. "
            "Please fix duplicates by editing the names in the names column."
        )

    if "name" in edited_df and (
        edited_df["name"]
        .astype("string")
        .str.contains("_", regex=False, na=False)
        .any()
    ):
        invalid_names = edited_df.loc[
            edited_df["name"]
            .astype("string")
            .str.contains(
                "_",
                regex=False,
                na=False,
            ),
            "name",
        ].tolist()
        st.error(
            "Names cannot contain underscores. Please rename: "
            + ", ".join(str(name) for name in invalid_names)
        )

    return edited_df
