"""Parse and validate user text inputs."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import streamlit as st

from neurovoxel.utils import (
    MULTI_SES_OPTS,
    STANDARDIZATION_OPTS,
    ZERO_VOXEL_OPTS,
)

if TYPE_CHECKING:
    from pandas import Index


def render_bids_input(autoload: bool = False) -> bool:
    """Get BIDS directory path and config file (optional)."""
    configured_root = st.session_state.paths.get("bids_root")
    if autoload and configured_root and Path(configured_root).is_dir():
        return True

    # Use a text input for the BIDS root directory path
    bids_root_box = st.empty()
    bids_root = bids_root_box.text_input(
        "BIDS derivatives directory",
        value=configured_root,
        key="bids_root_input",
    )

    # Update session state if the input changes
    if bids_root:
        st.session_state.paths["bids_root"] = bids_root
    else:
        st.session_state.paths.pop("bids_root", None)

    valid_bids = False
    if st.session_state.get("paths", {}).get("bids_root"):
        bids_root_path = Path(
            st.session_state.get("paths", {}).get("bids_root")
        )
        if bids_root_path.is_dir():
            valid_bids = True
        else:
            st.error(f"Directory does not exist: {bids_root_path}")
    else:
        st.write("❗️ No BIDS root directory selected.")

    if autoload and valid_bids:
        bids_root_box.empty()

    return valid_bids


def render_template_input(
    label: str,
    var_name: Literal["template", "mask"],
    autoload: bool = False,
) -> bool:
    """Get template or mask path."""
    input_box = st.empty()
    inpt = input_box.text_input(
        label,
        value=st.session_state.paths.get(var_name, ""),
        key=f"{var_name}_input",
    )

    if inpt:
        st.session_state.paths[var_name] = inpt

    valid_input = False
    if st.session_state.get("paths", {}).get(var_name):
        input_path = Path(st.session_state.get("paths", {}).get(var_name))
        if input_path.is_file():
            valid_input = True
        else:
            st.error(f"File does not exist: {input_path}")
    else:
        st.write(f"❗️ No brain {var_name} image selected.")

    if autoload and valid_input:
        input_box.empty()

    return valid_input


def render_table_input(autoload: bool = False) -> bool:
    """Tabular data file."""
    # Use a text input for tabular data file
    tabular_box = st.empty()
    tabular = tabular_box.text_input(
        "Enter tabular data path",
        value=st.session_state.get("paths", {}).get("tabular"),
        key="tabular_input",
    )

    # Update session state if the input changes
    if tabular:
        st.session_state.paths["tabular"] = tabular

    valid_tabular = False
    if st.session_state.get("paths", {}).get("tabular"):
        tabular_path = Path(st.session_state.get("paths", {}).get("tabular"))
        if tabular_path.is_file():
            if tabular_path.suffix in [".csv", ".tsv"]:
                import pandas as pd  # noqa: PLC0415

                sep = "\t" if tabular_path.suffix == ".tsv" else ","
                # Read only the header first to check columns
                header_df = pd.read_csv(tabular_path, sep=sep, nrows=0)  # pyright: ignore[reportUnknownMemberType]
                required_cols = {"subject", "session"}
                if not required_cols.issubset(header_df.columns):
                    st.error(
                        "Tabular data file must contain "
                        "'subject' and 'session' columns."
                    )
                else:
                    dtype_dict = dict.fromkeys(required_cols, str)
                    st.session_state.source_tbl = pd.read_csv(  # pyright: ignore[reportUnknownMemberType]
                        tabular_path,
                        sep=sep,
                        dtype=dtype_dict,  # pyright: ignore[reportArgumentType]
                    )
                    valid_tabular = True
        else:
            st.error(f"File does not exist: {tabular_path}")
    else:
        st.write("❗️ No tabular file selected.")

    if autoload and valid_tabular:
        tabular_box.empty()

    return valid_tabular


def _render_bids_cache_input() -> None:
    """Render and validate the optional cache path in manual mode."""
    st.session_state.setdefault(
        "bids_cache_input", st.session_state.paths.get("bids_cache") or ""
    )
    bids_cache = st.text_input(
        "Optional: BIDS parquet cache file",
        key="bids_cache_input",
    ).strip()

    if bids_cache and Path(bids_cache).is_file():
        st.session_state.paths["bids_cache"] = bids_cache
    else:
        st.session_state.paths.pop("bids_cache", None)
        if bids_cache:
            st.warning(
                f"Parquet cache file not found, it will not be used: "
                f"{bids_cache}"
            )


def render_analysis_param_input(autoload: bool = False) -> None:
    """Input for analysis parameters."""
    if not autoload:
        _render_bids_cache_input()

    st.session_state.analysis["smoothing_fwhm"] = st.number_input(
        "Smoothing FWHM (mm) for isotropic Gaussian",
        min_value=0.0,
        max_value=15.0,
        value=st.session_state.get("analysis", {}).get("smoothing_fwhm", 5.0),
        step=0.5,
        key="smoothing_fwhm_input",
    )

    st.session_state.analysis["voxel_size"] = st.number_input(
        "Voxel size of statistical analysis space (mm, isotropic)",
        min_value=1.0,
        max_value=10.0,
        value=st.session_state.get("analysis", {}).get("voxel_size", 4.0),
        step=0.5,
        key="voxel_size_input",
    )

    st.session_state.analysis["n_perm"] = st.number_input(
        "Number of permutations",
        min_value=0,
        max_value=100000,
        value=st.session_state.get("analysis", {}).get("n_perm", 10000),
        step=1,
        key="n_perm_input",
    )

    st.session_state.analysis["tfce"] = st.checkbox(
        "Run TFCE",
        value=st.session_state.get("analysis", {}).get("tfce", False),
        key="tfce_input",
    )

    st.session_state.analysis["handle_zero_voxels"] = st.selectbox(
        "How should zero-valued voxels be handled?",
        ZERO_VOXEL_OPTS,
        index=ZERO_VOXEL_OPTS.index(
            st.session_state.get("analysis", {}).get(
                "handle_zero_voxels", ZERO_VOXEL_OPTS[0]
            )
        ),
        key="handle_zero_voxels_input",
    )

    st.session_state.analysis["handle_multiple_sessions"] = st.selectbox(
        "For subjects with multiple sessions, "
        "which session(s) should be included in the analysis?",
        MULTI_SES_OPTS,
        index=MULTI_SES_OPTS.index(
            st.session_state.get("analysis", {}).get(
                "handle_multiple_sessions", MULTI_SES_OPTS[0]
            )
        ),
        key="handle_multiple_sessions_input",
    )
    # Warn if user selects "all" about violation of independence of observations
    if st.session_state.analysis.get("handle_multiple_sessions") == "all":
        st.warning(
            "Selecting 'all' sessions may violate the independence of "
            "observations assumption for linear regression. "
            "Consider using one session per subject."
        )

    st.session_state.analysis["voxelwise_standardization"] = st.selectbox(
        "Voxelwise standardization",
        STANDARDIZATION_OPTS,
        index=STANDARDIZATION_OPTS.index(
            st.session_state.get("analysis", {}).get(
                "voxelwise_standardization", STANDARDIZATION_OPTS[0]
            )
        ),
        key="voxelwise_standardization_input",
    )
    run_atlasreader = st.checkbox(
        "Run AtlasReader? (Images must be in MNI152 space.)",
        value=st.session_state.analysis.get("atlasreader", False),
        key="atlasreader_input",
    )
    st.session_state.analysis["atlasreader"] = run_atlasreader

    if run_atlasreader:
        st.markdown("Minimum cluster extent for AtlasReader reporting")

        voxel_volume = st.session_state.analysis["voxel_size"] ** 3
        st.session_state.setdefault(
            "cluster_extent_voxels",
            st.session_state.analysis.get("cluster_extent", 0),
        )
        st.session_state.setdefault(
            "cluster_extent_mm3",
            float(st.session_state["cluster_extent_voxels"] * voxel_volume),
        )

        def voxels_to_mm3() -> None:
            voxel_volume = st.session_state.analysis["voxel_size"] ** 3
            st.session_state["cluster_extent_mm3"] = float(
                st.session_state["cluster_extent_voxels"] * voxel_volume
            )

        def mm3_to_voxels() -> None:
            voxel_volume = st.session_state.analysis["voxel_size"] ** 3
            st.session_state["cluster_extent_voxels"] = ceil(
                st.session_state["cluster_extent_mm3"] / voxel_volume
            )

        subcol1, subcol2 = st.columns(2)

        with subcol1:
            st.session_state.analysis["cluster_extent"] = st.number_input(
                "Voxels",
                min_value=0,
                step=1,
                key="cluster_extent_voxels",
                on_change=voxels_to_mm3,
            )

        with subcol2:
            st.number_input(
                "mm³",
                min_value=0.0,
                step=1.0,
                key="cluster_extent_mm3",
                on_change=mm3_to_voxels,
            )


def render_outputdir_input(
    autoload: bool = False,
    no_download_button: bool = False,
) -> bool:
    """Get and validate output directory when direct saving is enabled."""
    outputdir_box = st.empty()
    outputdir = outputdir_box.text_input(
        "Output directory",
        value=st.session_state.paths.get("outputdir"),
        key="outputdir_input",
    )

    # Update session state if the input changes
    if outputdir:
        st.session_state.paths["outputdir"] = outputdir
    else:
        st.session_state.paths.pop("outputdir", None)

    valid_outputdir = False
    if st.session_state.get("paths", {}).get("outputdir"):
        outputdir_path = Path(
            st.session_state.get("paths", {}).get("outputdir")
        )
        if outputdir_path.exists():
            if is_directory_empty(outputdir_path):
                valid_outputdir = True
            else:
                st.error("Please specify an empty directory for output.")
        else:
            try:
                outputdir_path.mkdir(parents=True, exist_ok=False)
                valid_outputdir = True
            except OSError as e:
                st.error(f"Could not create output directory: {e}")
    elif no_download_button:
        st.write("❗️ No output directory selected.")

    if autoload and valid_outputdir:
        outputdir_box.empty()

    return valid_outputdir


def is_directory_empty(directory_path: Path) -> bool:
    """Check if a directory is empty."""
    if not directory_path.is_dir():
        # Handle cases where the path is not a directory or doesn't exist
        msg = f"Path '{directory_path}' is not a directory or does not exist."
        raise ValueError(msg)

    return not any(directory_path.iterdir())


def render_inference_choices(rhs: Index) -> None:
    """Checkboxes based on user query for selecting variables to test."""
    st.text("Select model terms for which to perform inference:")
    inference_terms: set[str] = set()
    num_var_cols = 4
    var_cols = st.columns(num_var_cols)
    for i, indep_var in enumerate(rhs):
        with var_cols[i % num_var_cols]:
            cbox = st.checkbox(
                indep_var,
                value=indep_var != "Intercept",
                key=f"{indep_var}_viz_yes_no",
            )
            if cbox:
                inference_terms.add(indep_var)
    st.session_state.analysis["inference_terms"] = inference_terms
