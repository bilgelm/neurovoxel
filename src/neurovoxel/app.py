"""NeuroVoxel user application."""

# pyright: reportMissingTypeStubs=false

import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict
from zipfile import ZipFile

import numpy as np
import streamlit as st
from atlasreader import (
    create_output,  # pyright: ignore[reportUnknownVariableType]
)

from neurovoxel.components.data import render_entity_table
from neurovoxel.components.footer import render_footer
from neurovoxel.components.header import render_header
from neurovoxel.components.model_runner import render_model_runner
from neurovoxel.components.user_input import (
    render_analysis_param_input,
    render_bids_input,
    render_inference_choices,
    render_outputdir_input,
    render_table_input,
    render_template_input,
)
from neurovoxel.components.visualization import render_visualization
from neurovoxel.utils.load_parse import (
    load_bids,
    load_config,
    parse_layout,
    parse_query,
)
from neurovoxel.utils.model_diagnostics import (
    generate_ols_results_pdf,
)
from neurovoxel.utils.output import (
    parameter_output,
    save_parameters,
)
from neurovoxel.utils.viz import save_all_maps


def _load_dataset() -> None:
    """Load the configured BIDS dataset into session state."""
    info_loading_bids_box = st.empty()
    info_loading_bids_box.info("Loading BIDS dataset...")
    st.session_state.layout = load_bids(
        bids_root=Path(st.session_state.get("paths", {}).get("bids_root")),
        cache_path=Path(st.session_state.get("paths", {}).get("bids_cache"))
        if st.session_state.get("paths", {}).get("bids_cache")
        else None,
    )
    info_loading_bids_box.empty()
    st.toast("BIDS dataset loaded successfully!")
    st.session_state.entity_df = parse_layout(st.session_state.layout)


def _handle_query() -> tuple[str | None, object | None]:
    query = st.text_input(
        "Enter query",
        value=st.session_state.get("analysis", {}).get("query"),
        key="query_input",
    )
    lhs = rhs = None
    if query:
        st.session_state.analysis["query"] = query
        if "entity_df" in st.session_state:
            lhs, rhs = parse_query(
                st.session_state.analysis["query"],
                st.session_state.entity_df["name"].tolist(),
                st.session_state.source_tbl,
            )
            render_inference_choices(rhs)
    return lhs, rhs


def _save_analysis_results(
    lhs: str,
    valid_outputdir: bool,
    no_download_button: bool = False,
) -> None:
    """Run the analysis and optionally save or package its outputs."""
    render_model_runner(lhs)

    if no_download_button and not valid_outputdir:
        return

    with TemporaryDirectory() as temporary_directory:
        outpath = (
            Path(st.session_state.get("paths", {}).get("outputdir"))
            if no_download_button
            else Path(temporary_directory)
        )
        analysis = st.session_state.analysis.copy()
        analysis.pop("inference_terms", None)
        statistical_maps = save_all_maps(
            outpath,
            st.session_state.result,
            st.session_state.masker,
            lhs,
        )

        atlasreader_output_path: Path | None = None
        if st.session_state.space_verification_input:
            atlasreader_output_path = outpath / "atlasreader_output"
            atlasreader_output_path.mkdir(exist_ok=True)
            create_output(
                outpath / statistical_maps[1],
                cluster_extent=st.session_state.analysis.get("cluster_size"),
                outdir=atlasreader_output_path,
            )
            atlasreader_output = [
                file_path.name
                for file_path in atlasreader_output_path.glob("*")
            ]
        else:
            atlasreader_output = None

        paths = st.session_state.paths.copy()
        if not no_download_button:
            paths.pop("outputdir", None)
        output_parameters = parameter_output(
            paths,
            analysis,
            statistical_maps,
            "tbl.csv",
            atlasreader_output,
        )

        save_parameters(outpath / "parameters.json", output_parameters)
        st.session_state.results_tbl.to_csv(outpath / "tbl.csv", index=False)

        buffer = BytesIO()
        if not no_download_button:
            with ZipFile(buffer, mode="w") as archive:
                for file_path in outpath.rglob("*"):
                    if file_path.is_file():
                        archive.write(
                            file_path, arcname=file_path.relative_to(outpath)
                        )

    if not no_download_button:
        st.session_state.download_data = buffer.getvalue()


def _render_analysis_results(no_download_button: bool = False) -> None:
    """Render completed results from session state on every app rerun."""
    st.subheader("Results")
    summary_stats = st.session_state.results_tbl.describe()
    st.dataframe(summary_stats, width="content")  # pyright: ignore[reportUnknownMemberType]
    render_visualization(st.session_state.analysis["inference_terms"])

    download_data = st.session_state.get("download_data")
    if not no_download_button and download_data is not None:
        st.download_button(
            label="Download results",
            data=download_data,
            file_name="neurovoxel_results.zip",
            mime="application/zip",
            on_click="ignore",
        )


def main(  # noqa: C901
    config_file: Path | None = None,
    autoload: bool = False,
    debug: bool = False,
    no_download_button: bool = False,
) -> None:
    """Main entry point for the NeuroVoxel Streamlit app.

    This function is callable directly. When run as a script,
    the argparse-based CLI in the ``__main__`` block parses
    command-line flags and calls this function.
    """
    st.set_page_config(page_title="NeuroVoxel", layout="wide")
    render_header()
    st.session_state.setdefault("paths", {})
    st.session_state.setdefault("analysis", {})

    if config_file:
        st.info(f"Using NeuroVoxel configuration file: {config_file}")
        config = load_config(Path(config_file))
        st.toast(
            "Configuration file loaded and validated! "
            "Inputs will be pre-filled."
        )
        st.session_state.paths.update(config.get("paths", {}))
        st.session_state.analysis.update(config.get("analysis", {}))

    with st.container():
        # left/right UI setup
        col1, col2 = st.columns(2)
        with col1:
            valid_bids = render_bids_input(autoload)

            # Button to load dataset, enabled only if
            # BIDS root directory is valid
            load_btn = (
                True
                if autoload and valid_bids
                else st.button("Load BIDS dataset", disabled=not valid_bids)
            )

            if load_btn:
                _load_dataset()

            render_table_input(autoload)
            valid_outputdir = (
                render_outputdir_input(
                    autoload,
                    no_download_button=no_download_button,
                )
                if no_download_button
                else False
            )
        with col2:
            render_template_input("Brain template image", "template", autoload)
            valid_mask = render_template_input(
                "Binary brain mask specifying voxels to analyze",
                "mask",
                autoload,
            )
            with st.expander("Advanced"):
                render_analysis_param_input()

    if "entity_df" in st.session_state:
        # Render editable table; save any user edits to session state
        st.session_state.entity_df = render_entity_table(
            st.session_state.entity_df
        )

    lhs, rhs = _handle_query()

    run_btn = st.button(
        "Run analysis",
        disabled=not (
            lhs and valid_mask and (not no_download_button or valid_outputdir)
        ),
    )
    if run_btn and lhs and rhs is not None:
        _save_analysis_results(
            lhs,
            valid_outputdir=valid_outputdir,
            no_download_button=no_download_button,
        )
        st.session_state.analysis_complete = True

        if valid_outputdir:

            class StatValues(TypedDict):
                array: np.typing.NDArray[np.float64]
                vmax: float

            stat_values: dict[str, StatValues] = {}

            for key in ("r_square", "f_stat", "f_pvalues"):
                values = np.asarray(
                    st.session_state.result[key],
                    dtype=np.float64,
                )
                finite_values = values[np.isfinite(values)]

                # Skip unavailable diagnostics, such as the overall
                # F-test for an intercept-only model.
                if finite_values.size == 0:
                    continue

                stat_values[key] = {
                    "array": values,
                    "vmax": (
                        max(float(finite_values.max()), 1.0)
                        if key == "f_stat"
                        else 1.0
                    ),
                }

            if stat_values:
                generate_ols_results_pdf(
                    stat_values=stat_values,
                    masker=st.session_state.masker,
                    bg_img=st.session_state.get("paths", {}).get("template"),
                    output_path=(
                        Path(st.session_state.paths["outputdir"])
                        / "ols_results.pdf"
                    ),
                )

    if st.session_state.get("analysis_complete") is True:
        _render_analysis_results(no_download_button=no_download_button)

    render_footer()
    if debug:
        with st.expander("Session State"):
            st.write(st.session_state)


def _parse_args() -> argparse.Namespace:
    """Parse command line arguments using argparse.

    Mirrors the previous click options:
      --config-file <path>
      --autoload (flag)
      --debug (flag)
    """
    parser = argparse.ArgumentParser(prog="neurovoxel")
    parser.add_argument(
        "--config-file",
        type=Path,
        help="NeuroVoxel configuration file.",
    )
    parser.add_argument(
        "--autoload",
        action="store_true",
        help="Autoload paths",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode",
    )
    parser.add_argument(
        "--no-download-button",
        action="store_true",
        help="Disable download button and automatically save to user-specified output directory",  # noqa: E501
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        config_file=args.config_file,
        autoload=args.autoload,
        debug=args.debug,
        no_download_button=args.no_download_button,
    )
