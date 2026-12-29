"""Test streamlit app."""

import json
import sys
from io import BytesIO
from pathlib import Path
from subprocess import run
from textwrap import dedent
from unittest.mock import MagicMock, Mock, call, sentinel
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import neurovoxel.app as mod
from neurovoxel.utils.load_parse import load_config

APP_SCRIPT = Path(mod.__file__).resolve()


def test_app_runs() -> None:
    """Render the initial form in a fresh process."""
    run(  # noqa: S603
        [
            sys.executable,
            "-c",
            dedent("""\
                import sys

                from streamlit.testing.v1 import AppTest

                sys.argv[:] = sys.argv[1:]
                app = AppTest.from_file(sys.argv[0]).run(timeout=30)
                assert not app.exception, list(app.exception)
                assert app.text_input(key="bids_cache_input")
                """),
            str(APP_SCRIPT),
        ],
        check=True,
        timeout=60,
    )


def test_app_blocks_subject_query_until_corrected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Require a corrected query before analysis can start."""
    monkeypatch.setattr(sys, "argv", [str(APP_SCRIPT)])
    mask = tmp_path / "mask.nii.gz"
    mask.touch()
    table = tmp_path / "table.csv"
    table.write_text(
        "subject,session,age\n01,1,20\n02,1,30\n", encoding="utf-8"
    )

    app = AppTest.from_file(APP_SCRIPT, default_timeout=30)
    app.session_state["paths"] = {"mask": str(mask), "tabular": str(table)}
    app.session_state["entity_df"] = pd.DataFrame({"name": ["image"]})
    app.run()

    invalid_query = "image ~ age + C(subject):age"
    app.text_input(key="query_input").set_value(invalid_query).run()

    assert not app.exception
    assert app.text_input(key="query_input").value == invalid_query
    assert [error.value for error in app.error] == [
        "'subject' is not allowed as a query term. "
        "Please fix the query to proceed."
    ]
    assert next(
        b for b in app.button if b.label == "Run analysis"
    ).proto.disabled
    assert "age_viz_yes_no" not in {checkbox.key for checkbox in app.checkbox}

    app.text_input(key="query_input").set_value("image ~ age").run()

    assert not app.exception
    assert not app.error
    assert not next(
        b for b in app.button if b.label == "Run analysis"
    ).proto.disabled
    assert app.checkbox(key="age_viz_yes_no").value is True


def test_app_parses_streamlit_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Honor application flags even when a Streamlit script context exists."""
    config_file = tmp_path / "config.json"
    initial_extent = 12
    updated_extent = 15
    voxel_size = 2.0
    voxel_volume = voxel_size**3
    config_file.write_text(
        json.dumps(
            {
                "analysis": {
                    "query": "image ~ age",
                    "atlasreader": True,
                    "cluster_extent": initial_extent,
                    "voxel_size": voxel_size,
                }
            }
        ),
        encoding="utf-8",
    )
    mocked_load_config = Mock(wraps=load_config)
    mocked_bids_input = Mock(return_value=False)
    monkeypatch.setattr(
        "neurovoxel.utils.load_parse.load_config", mocked_load_config
    )
    monkeypatch.setattr(
        "neurovoxel.components.user_input.render_bids_input", mocked_bids_input
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(APP_SCRIPT),
            "--config-file",
            str(config_file),
            "--autoload",
            "--debug",
        ],
    )

    app = AppTest.from_file(APP_SCRIPT).run(timeout=30)

    assert not app.exception
    mocked_load_config.assert_called_once_with(config_file)
    mocked_bids_input.assert_called_once_with(True)  # noqa: FBT003
    assert "Session State" in [expander.label for expander in app.expander]
    assert "bids_cache_input" not in {widget.key for widget in app.text_input}
    assert [toast.value for toast in app.toast] == [
        "Configuration file loaded and validated! Inputs will be pre-filled."
    ]
    query_input = app.text_input(key="query_input")
    assert query_input.value == "image ~ age"
    assert app.checkbox(key="atlasreader_input").value is True
    assert app.number_input(key="cluster_extent_voxels").value == initial_extent
    assert app.number_input(key="cluster_extent_mm3").value == (
        initial_extent * voxel_volume
    )

    app.number_input(key="cluster_extent_voxels").set_value(
        updated_extent
    ).run()

    assert not app.exception
    assert app.number_input(key="cluster_extent_mm3").value == (
        updated_extent * voxel_volume
    )

    app.text_input(key="query_input").set_value("image ~ group").run()

    assert not app.exception
    assert not app.toast
    mocked_load_config.assert_called_once_with(config_file)
    assert app.session_state["analysis"]["query"] == "image ~ group"
    assert app.session_state["analysis"]["cluster_extent"] == updated_extent
    assert app.checkbox(key="atlasreader_input").value is True

    app.checkbox(key="atlasreader_input").uncheck().run()

    assert not app.exception
    assert app.session_state["analysis"]["atlasreader"] is False
    mocked_load_config.assert_called_once_with(config_file)


def test_app_does_not_autoload_the_same_dataset_on_widget_reruns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reuse the loaded BIDS dataset until the selected source changes."""
    mocked_load_bids = Mock(return_value=sentinel.layout)
    monkeypatch.setattr(
        "neurovoxel.utils.load_parse.load_bids", mocked_load_bids
    )
    monkeypatch.setattr(
        "neurovoxel.utils.load_parse.parse_layout",
        Mock(return_value=sentinel.entity_df),
    )
    monkeypatch.setattr(
        "neurovoxel.components.data.render_entity_table",
        Mock(return_value=sentinel.entity_df),
    )
    monkeypatch.setattr(sys, "argv", [str(APP_SCRIPT), "--autoload"])

    app = AppTest.from_file(APP_SCRIPT, default_timeout=30)
    cache_path = tmp_path / "cache.parquet"
    cache_path.touch()
    app.session_state["paths"] = {
        "bids_root": str(tmp_path),
        "bids_cache": str(cache_path),
    }
    app.run()

    assert not app.exception
    assert "bids_cache_input" not in {widget.key for widget in app.text_input}
    assert [toast.value for toast in app.toast] == [
        "BIDS dataset loaded successfully!"
    ]

    app.checkbox(key="atlasreader_input").check().run()

    assert not app.exception
    assert not app.toast
    mocked_load_bids.assert_called_once_with(
        bids_root=tmp_path, cache_path=cache_path
    )

    new_root = tmp_path / "new_dataset"
    new_root.mkdir()
    app.session_state["paths"]["bids_root"] = str(new_root)
    app.run()

    assert not app.exception
    assert [toast.value for toast in app.toast] == [
        "BIDS dataset loaded successfully!"
    ]
    assert mocked_load_bids.call_args_list == [
        call(bids_root=tmp_path, cache_path=cache_path),
        call(bids_root=new_root, cache_path=cache_path),
    ]


# Test for _load_dataset function


@pytest.mark.parametrize("use_cache", [True, False])
def test_load_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, use_cache: bool
) -> None:
    """Test the _load_dataset function."""
    bids_root: Path = tmp_path / "dataset"
    bids_cache = tmp_path / "cache" if use_cache else None

    mocked_st = MagicMock()
    mocked_st.session_state.get.return_value = {
        "bids_root": str(bids_root),
        "bids_cache": str(bids_cache) if bids_cache else None,
    }

    mocked_load_bids = Mock(return_value=sentinel.layout)
    mocked_parse_layout = Mock(return_value=sentinel.entity_df)

    # Patch the names where _load_dataset looks them up.
    monkeypatch.setattr(mod, "st", mocked_st)
    monkeypatch.setattr(mod, "load_bids", mocked_load_bids)
    monkeypatch.setattr(mod, "parse_layout", mocked_parse_layout)

    mod._load_dataset()  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001

    mocked_load_bids.assert_called_once_with(
        bids_root=Path(bids_root),
        cache_path=bids_cache,
    )
    assert mocked_st.session_state.layout is sentinel.layout

    mocked_parse_layout.assert_called_once_with(sentinel.layout)
    assert mocked_st.session_state.entity_df is sentinel.entity_df

    mocked_st.empty.assert_called_once_with()
    loading_box = mocked_st.empty.return_value
    loading_box.info.assert_called_once_with("Loading BIDS dataset...")
    loading_box.empty.assert_called_once_with()

    mocked_st.toast.assert_called_once_with("BIDS dataset loaded successfully!")


# Test for _handle_query function


@pytest.mark.parametrize(
    ("query", "has_entity_df"),
    [
        (None, False),
        ("", False),
        ("new query", False),
        ("new query", True),
    ],
)
def test_handle_query(
    monkeypatch: pytest.MonkeyPatch,
    query: str | None,
    has_entity_df: bool,
) -> None:
    """Verify query storage, parsing, rendering, and returned results.

    Empty input preserves the previous query. Nonempty input updates it,
    but parsing and rendering occur only when an entity dataframe exists.
    """
    mocked_st: MagicMock = MagicMock()
    mocked_st.text_input.return_value = query

    state: MagicMock = mocked_st.session_state
    state.analysis = {"query": "previous query"}
    state.get.return_value = state.analysis
    state.__contains__.return_value = has_entity_df
    state.entity_df["name"].tolist.return_value = ["subject", "session"]
    state.source_tbl = sentinel.source_table

    mocked_parse_query: Mock = Mock(
        return_value=("subject", sentinel.rhs),
    )
    mocked_render: Mock = Mock()

    monkeypatch.setattr(mod, "st", mocked_st)
    monkeypatch.setattr(mod, "parse_query", mocked_parse_query)
    monkeypatch.setattr(mod, "render_inference_choices", mocked_render)

    result: tuple[str | None, object | None] = mod._handle_query()  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001

    mocked_st.text_input.assert_called_once_with(
        "Enter query",
        value="previous query",
        key="query_input",
    )
    assert state.analysis["query"] == (query if query else "previous query")

    if query and has_entity_df:
        mocked_parse_query.assert_called_once_with(
            query,
            ["subject", "session"],
            sentinel.source_table,
        )
        mocked_render.assert_called_once_with(sentinel.rhs)
        assert result == ("subject", sentinel.rhs)
    else:
        mocked_parse_query.assert_not_called()
        mocked_render.assert_not_called()
        assert result == (None, None)


# Test for _save_analysis_results function


@pytest.mark.parametrize("has_diagnostics", [False, True])
@pytest.mark.parametrize("federated_analysis", [False, True])
@pytest.mark.parametrize(
    ("valid_outputdir", "run_atlasreader", "no_download_button"),
    [
        (False, False, False),
        (False, True, False),
        (True, False, True),
        (True, True, True),
    ],
)
def test_save_analysis_results(  # noqa: C901, PLR0913, PLR0915
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    valid_outputdir: bool,
    run_atlasreader: bool,
    no_download_button: bool,
    has_diagnostics: bool,
    federated_analysis: bool,
) -> None:
    """Verify ZIP download by default and direct saving in output mode.

    Output mode saves files to the selected directory without a download.
    Default mode packages all generated files for download.
    Saving must preserve inference terms in the original session state.
    """
    lhs: str = "subject"
    contrasts = ["terma/subject_contrast-terma", "termb/subject_contrast-termb"]
    t_maps = [f"{contrast}_stat-t_map.nii.gz" for contrast in contrasts]
    statistical_maps = {
        term: [f"{contrast}_stat-beta_map.nii.gz", t_map]
        for term, contrast, t_map in zip(
            ("terma", "termb"), contrasts, t_maps, strict=True
        )
    }
    paths: dict[str, str] = {"outputdir": str(tmp_path)}
    analysis: dict[str, object] = {
        "query": "test query",
        "inference_terms": ["term_a", "term_b"],
        "cluster_extent": 10,
        "atlasreader": run_atlasreader,
    }

    mocked_st: MagicMock = MagicMock()
    state: MagicMock = mocked_st.session_state
    state.paths = paths
    state.get.return_value = paths
    state.analysis = analysis.copy()
    state.result = {
        "r_square": np.array([0.25, 0.75] if has_diagnostics else [np.nan]),
        "f_stat": np.array([np.nan]),
        "f_pvalues": np.array([np.nan]),
    }
    state.masker = sentinel.masker
    state.results_tbl = MagicMock()
    state.results_tbl.describe.return_value = sentinel.summary_stats
    state.results_tbl.to_csv.return_value = "column\nvalue\n"
    mocked_runner: Mock = Mock()
    mocked_visualization: Mock = Mock()

    def save_maps(
        outputdir: Path,
        result: object,  # noqa: ARG001
        masker: object,  # noqa: ARG001
        imgvar: str,  # noqa: ARG001
    ) -> dict[str, list[str]]:
        """Create mock map files in whichever output directory is used."""
        for filenames in statistical_maps.values():
            for filename in filenames:
                path = outputdir / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("map data", encoding="utf-8")
        return statistical_maps

    mocked_save_maps: Mock = Mock(side_effect=save_maps)
    mocked_parameter_output: Mock = Mock(
        return_value={"test": "value"},
    )

    def save_parameters(filename: Path, data: object) -> None:  # noqa: ARG001
        filename.write_text("parameters", encoding="utf-8")

    mocked_save_parameters: Mock = Mock(side_effect=save_parameters)

    def save_csv(filename: Path, *, index: bool) -> str:  # noqa: ARG001
        filename.write_text("column\nvalue\n", encoding="utf-8")
        return "column\nvalue\n"

    state.results_tbl.to_csv.side_effect = save_csv

    def create_atlas_output(
        statistical_map: Path,
        *,
        cluster_extent: int,  # noqa: ARG001
        outdir: Path,
    ) -> None:
        """Simulate atlas generation by writing an output file."""
        assert statistical_map.is_file()
        (outdir / "clusters.csv").write_text(
            statistical_map.name,
            encoding="utf-8",
        )

    mocked_create_output: Mock = Mock(side_effect=create_atlas_output)
    pdf_data = b"%PDF-1.4\n"

    def save_diagnostics(*, output_path: Path, **_kwargs: object) -> None:
        output_path.write_bytes(pdf_data)

    mocked_diagnostics = Mock(side_effect=save_diagnostics)
    mocked_diagnostic_maps: Mock = Mock()

    monkeypatch.setattr(mod, "st", mocked_st)
    monkeypatch.setattr(
        "neurovoxel.components.model_runner.render_model_runner", mocked_runner
    )
    monkeypatch.setattr(
        "neurovoxel.components.visualization.render_visualization",
        mocked_visualization,
    )
    monkeypatch.setattr(mod, "save_all_maps", mocked_save_maps)
    monkeypatch.setattr("atlasreader.create_output", mocked_create_output)
    monkeypatch.setattr(mod, "parameter_output", mocked_parameter_output)
    monkeypatch.setattr(mod, "save_parameters", mocked_save_parameters)
    monkeypatch.setattr(mod, "generate_ols_results_pdf", mocked_diagnostics)
    monkeypatch.setattr(mod, "save_ols_diagnostic_maps", mocked_diagnostic_maps)

    mod._save_analysis_results(  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001
        lhs,
        valid_outputdir,
        no_download_button,
        federated_analysis,
    )

    mocked_runner.assert_called_once_with(lhs)
    mocked_st.subheader.assert_not_called()
    mocked_st.dataframe.assert_not_called()
    mocked_visualization.assert_not_called()
    state.results_tbl.describe.assert_not_called()

    # Removing inference terms from the saved copy must not alter state.
    assert state.analysis == analysis

    mocked_save_maps.assert_called_once()
    nifti_output_path: Path = mocked_save_maps.call_args.args[0]
    assert nifti_output_path.name == "Main_OLS_Results"
    output_path = nifti_output_path.parent
    if valid_outputdir:
        assert output_path == tmp_path
    else:
        assert output_path != tmp_path
    mocked_save_maps.assert_called_once_with(
        nifti_output_path, state.result, sentinel.masker, lhs
    )
    if not federated_analysis:
        state.results_tbl.to_csv.assert_called_once_with(
            output_path / "tbl.csv",
            index=False,
        )
    else:
        state.results_tbl.to_csv.assert_not_called()

    expected_atlas_output: list[str] | None = None
    expected_reports: dict[str, bytes] = {}
    atlas_output_path = output_path / "atlasreader_output"

    if run_atlasreader:
        assert mocked_create_output.call_args_list == [
            call(
                nifti_output_path / map_name,
                cluster_extent=10,
                outdir=atlas_output_path / contrast,
            )
            for contrast, map_name in zip(contrasts, t_maps, strict=True)
        ]
        expected_atlas_output = [
            f"{contrast}/clusters.csv" for contrast in contrasts
        ]
        expected_reports = {
            f"atlasreader_output/{filename}": Path(map_name).name.encode()
            for filename, map_name in zip(
                expected_atlas_output, t_maps, strict=True
            )
        }
    else:
        mocked_create_output.assert_not_called()
        assert not atlas_output_path.exists()

    expected_paths = paths.copy()
    if not no_download_button:
        expected_paths.pop("outputdir")
    mocked_parameter_output.assert_called_once_with(
        expected_paths,
        {
            "query": "test query",
            "cluster_extent": 10,
            "atlasreader": run_atlasreader,
        },
        statistical_maps,
        "tbl.csv",
        expected_atlas_output,
        federated_analysis=federated_analysis,
    )
    mocked_save_parameters.assert_called_once_with(
        output_path / "parameters.json",
        {"test": "value"},
    )

    report_name = "Model Diagnostics/model_diagnostic_summary.pdf"
    assert mocked_diagnostics.call_count == int(has_diagnostics)
    assert mocked_diagnostic_maps.call_count == int(has_diagnostics)
    if has_diagnostics:
        assert mocked_diagnostics.call_args.kwargs["output_path"] == (
            output_path / report_name
        )
        assert mocked_diagnostic_maps.call_args.kwargs["output_dir"] == (
            output_path / "Model Diagnostics"
        )

    if no_download_button:
        mocked_st.download_button.assert_not_called()
        assert (tmp_path / "tbl.csv").exists() is not federated_analysis
        assert (tmp_path / report_name).exists() == has_diagnostics
        assert {
            file_path.relative_to(tmp_path).as_posix(): file_path.read_bytes()
            for file_path in atlas_output_path.rglob("clusters.csv")
        } == expected_reports
    else:
        with ZipFile(BytesIO(state.download_data)) as archive:
            archive_names = archive.namelist()
            assert "parameters.json" in archive_names
            assert ("tbl.csv" in archive_names) is not federated_analysis
            assert {
                f"Main_OLS_Results/{filename}"
                for filenames in statistical_maps.values()
                for filename in filenames
            }.issubset(archive_names)
            assert (report_name in archive_names) == has_diagnostics
            if has_diagnostics:
                assert archive.read(report_name) == pdf_data
            assert {
                name: archive.read(name)
                for name in archive_names
                if name.startswith("atlasreader_output/")
            } == expected_reports


def test_render_analysis_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """Render persisted result views and provide the cached ZIP download."""
    mocked_st: MagicMock = MagicMock()
    mocked_st.session_state.analysis = {"inference_terms": ["term_a"]}
    mocked_st.session_state.get.return_value = b"cached zip"
    mocked_st.session_state.results_tbl.describe.return_value = (
        sentinel.summary_stats
    )
    mocked_visualization: Mock = Mock()

    monkeypatch.setattr(mod, "st", mocked_st)
    monkeypatch.setattr(
        "neurovoxel.components.visualization.render_visualization",
        mocked_visualization,
    )

    mod._render_analysis_results()  # pyright: ignore[reportPrivateUsage]  # noqa: SLF001

    mocked_st.subheader.assert_called_once_with("Results")
    mocked_st.session_state.results_tbl.describe.assert_called_once_with()
    mocked_st.dataframe.assert_called_once_with(
        sentinel.summary_stats,
        width="content",
    )
    mocked_visualization.assert_called_once_with(["term_a"])
    mocked_st.download_button.assert_called_once_with(
        label="Download results",
        data=b"cached zip",
        file_name="neurovoxel_results.zip",
        mime="application/zip",
        on_click="ignore",
    )


# Test for main function


@pytest.fixture
def app_mocks(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[MagicMock, dict[str, Mock]]:
    """Replace Streamlit and app helpers with isolated test doubles."""
    mocked_st: MagicMock = MagicMock()
    mocked_st.columns.return_value = (MagicMock(), MagicMock())

    state: MagicMock = mocked_st.session_state
    state.paths = {}
    state.analysis = {}
    state.entity_df = sentinel.entity_df
    state.__contains__.return_value = True

    def get_state_value(
        key: str,
        default: object | None = None,
    ) -> object | None:
        """Emulate dictionary-style lookup on mocked session state."""
        if key == "paths":
            return state.paths
        if key == "analysis":
            return state.analysis
        if key == "analysis_complete":
            return getattr(state, "analysis_complete", default)
        return default

    state.get.side_effect = get_state_value

    def click_enabled_button(
        label: str,  # noqa: ARG001
        *,
        disabled: bool = False,
    ) -> bool:
        """Simulate clicking each enabled button."""
        return not disabled

    mocked_st.button.side_effect = click_enabled_button

    helper_names: tuple[str, ...] = (
        "render_header",
        "load_config",
        "render_bids_input",
        "_load_dataset",
        "render_table_input",
        "render_outputdir_input",
        "render_template_input",
        "render_analysis_param_input",
        "render_entity_table",
        "_handle_query",
        "_save_analysis_results",
        "_render_analysis_results",
        "render_footer",
    )
    helpers: dict[str, Mock] = {name: Mock() for name in helper_names}

    helpers["render_bids_input"].return_value = True
    helpers["render_outputdir_input"].return_value = True
    helpers["render_template_input"].return_value = True
    helpers["render_entity_table"].return_value = sentinel.edited_df
    helpers["_handle_query"].return_value = ("subject", sentinel.rhs)

    monkeypatch.setattr(mod, "st", mocked_st)
    for name, mocked_helper in helpers.items():
        monkeypatch.setattr(mod, name, mocked_helper)

    return mocked_st, helpers


@pytest.mark.parametrize("autoload", [False, True])
@pytest.mark.parametrize("use_config", [False, True])
@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("no_download_button", [False, True])
@pytest.mark.parametrize("federated_analysis", [False, True])
def test_main_success(  # noqa: PLR0913
    app_mocks: tuple[MagicMock, dict[str, Mock]],
    tmp_path: Path,
    autoload: bool,
    use_config: bool,
    debug: bool,
    no_download_button: bool,
    federated_analysis: bool,
) -> None:
    """Verify configuration, UI rendering, loading,.

    analysis, and debug output.
    """
    mocked_st, helpers = app_mocks
    config_file: Path | None = tmp_path / "config.json" if use_config else None
    config: dict[str, dict[str, str]] = {
        "paths": {
            "bids_root": str(tmp_path / "dataset"),
            "outputdir": str(tmp_path),
        },
        "analysis": {"query": "configured query"},
    }
    helpers["load_config"].return_value = config

    mocked_st.session_state.paths.update(config["paths"])

    mod.main(
        config_file=config_file,
        autoload=autoload,
        debug=debug,
        no_download_button=no_download_button,
        federated_analysis=federated_analysis,
    )

    mocked_st.set_page_config.assert_called_once_with(
        page_title="NeuroVoxel",
        layout="wide",
    )
    helpers["render_header"].assert_called_once_with()
    mocked_st.session_state.setdefault.assert_has_calls(
        [call("paths", {}), call("analysis", {})]
    )

    if use_config:
        helpers["load_config"].assert_called_once_with(config_file)
        assert mocked_st.session_state.paths == config["paths"]
        assert mocked_st.session_state.analysis == config["analysis"]
    else:
        helpers["load_config"].assert_not_called()

    helpers["render_bids_input"].assert_called_once_with(autoload)
    helpers["_load_dataset"].assert_called_once_with()
    helpers["render_table_input"].assert_called_once_with(autoload)
    if no_download_button:
        helpers["render_outputdir_input"].assert_called_once_with(
            autoload,
            no_download_button=True,
        )
    else:
        helpers["render_outputdir_input"].assert_not_called()
    helpers["render_template_input"].assert_has_calls(
        [
            call("Brain template image", "template", autoload),
            call(
                "Binary brain mask specifying voxels to analyze",
                "mask",
                autoload,
            ),
        ]
    )
    helpers["render_analysis_param_input"].assert_called_once_with(autoload)

    helpers["render_entity_table"].assert_called_once_with(sentinel.entity_df)
    assert mocked_st.session_state.entity_df is sentinel.edited_df

    helpers["_handle_query"].assert_called_once_with()

    helpers["_save_analysis_results"].assert_called_once_with(
        "subject",
        valid_outputdir=no_download_button,
        no_download_button=no_download_button,
        federated_analysis=federated_analysis,
    )
    helpers["_render_analysis_results"].assert_called_once_with(
        no_download_button=no_download_button,
    )
    helpers["render_footer"].assert_called_once_with()


@pytest.mark.parametrize(
    ("lhs", "rhs", "valid_mask"),
    [
        (None, None, True),
        ("subject", None, True),
        ("subject", sentinel.rhs, False),
    ],
)
def test_main_skips_analysis(
    app_mocks: tuple[MagicMock, dict[str, Mock]],
    lhs: str | None,
    rhs: object | None,
    valid_mask: bool,
) -> None:
    """Skip loading invalid BIDS input.

    and analysis with missing prerequisites.
    """
    mocked_st, helpers = app_mocks
    mocked_st.session_state.__contains__.return_value = False

    helpers["render_bids_input"].return_value = False
    helpers["render_template_input"].return_value = valid_mask
    helpers["_handle_query"].return_value = (lhs, rhs)

    mod.main()

    mocked_st.button.assert_any_call(
        "Load BIDS dataset",
        disabled=True,
    )
    mocked_st.button.assert_any_call(
        "Run analysis",
        disabled=not (lhs and valid_mask),
    )
    helpers["_load_dataset"].assert_not_called()
    helpers["render_entity_table"].assert_not_called()
    helpers["_save_analysis_results"].assert_not_called()
    helpers["render_footer"].assert_called_once_with()
