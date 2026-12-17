"""Visualization feature for the NeuroVoxel app.

This module provides the UI components for visualizing results using Streamlit.
"""

from html import escape

import streamlit as st
from pandas import Index

from neurovoxel.utils.viz import (
    basic_interactive_viz,  # pyright: ignore[reportUnknownVariableType]
    nanslice_overlay,
)


def render_visualization(inference_terms: Index) -> None:
    """Render the visualization UI for NeuroVoxel app."""
    for variable in inference_terms:  # pyright: ignore[reportUnknownVariableType, reportPossiblyUnboundVariable, reportUnknownMemberType, reportUnknownArgumentType]
        left, right = st.columns(2)

        with left:
            html_view = basic_interactive_viz(
                st.session_state.result,
                st.session_state.masker,
                term=variable,
                stat="t",
                bg_img=st.session_state.get("paths", {}).get("template"),  # pyright: ignore[reportArgumentType]
                opacity=0.5,  # pyright: ignore[reportArgumentType]
                title=escape(f"t-stat for {variable}"),  # pyright: ignore[reportArgumentType]
            )
            st.iframe(
                html_view.get_standalone(),  # pyright: ignore[reportUnknownMemberType]
                width=650,
                height=250,
                alt=f"Interactive t-statistic map for {variable}",
            )

        with right:
            p_thresh = 0.01
            fig = nanslice_overlay(
                st.session_state.result,
                st.session_state.masker,
                bg_img=st.session_state.get("paths", {}).get("template"),  # pyright: ignore[reportArgumentType]
                term=variable,
                p_var="logp_max_t",
                p_thresh=p_thresh,
                title=(
                    "Regression coefficient overlay with "
                    f"corrected p < {p_thresh} contours for {variable}"
                ),
            )
            st.pyplot(fig, width=1300)
