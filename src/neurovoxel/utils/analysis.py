"""Conduct statistical analysis."""

# pyright: reportMissingTypeStubs=false

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

import numpy as np
import pandas as pd
from bids.layout.models import BIDSImageFile
from formulaic import (
    Formula,
    model_matrix,  # pyright: ignore[reportUnknownVariableType]
)
from joblib import (
    Parallel,
    delayed,  # pyright: ignore[reportUnknownVariableType]
    effective_n_jobs,  # pyright: ignore[reportUnknownVariableType]
)
from nibabel.nifti1 import Nifti1Image
from nilearn.glm import OLSModel
from nilearn.image import (
    crop_img,  # pyright: ignore[reportUnknownVariableType]
    load_img,  # pyright: ignore[reportUnknownVariableType]
    resample_img,  # pyright: ignore[reportUnknownVariableType]
)
from nilearn.maskers import MultiNiftiMasker
from nilearn.mass_univariate import (
    permuted_ols,  # pyright: ignore[reportUnknownVariableType]
)
from scipy.stats import f

from neurovoxel.utils import (
    MULTI_SES_OPTS,
    STANDARDIZATION_OPTS,
    ZERO_VOXEL_OPTS,
)
from neurovoxel.utils.formula import columns_using_variable

MIN_N_OBS = 10  # minimum number of observations required for analysis


class PermutedOLSResult(TypedDict):
    """Permuted OLS result dictionary."""

    tested_var_names: list[str]
    beta: np.typing.NDArray[Any]
    t: np.typing.NDArray[Any]
    logp_max_t: np.typing.NDArray[Any]
    h0_max_t: np.typing.NDArray[Any]
    tfce: NotRequired[np.typing.NDArray[Any]]
    logp_max_tfce: NotRequired[np.typing.NDArray[Any]]
    h0_max_tfce: NotRequired[np.typing.NDArray[Any]]
    size: NotRequired[np.typing.NDArray[Any]]
    logp_max_size: NotRequired[np.typing.NDArray[Any]]
    h0_max_size: NotRequired[np.typing.NDArray[Any]]
    mass: NotRequired[np.typing.NDArray[Any]]
    logp_max_mass: NotRequired[np.typing.NDArray[Any]]
    h0_max_mass: NotRequired[np.typing.NDArray[Any]]
    r_square: np.typing.NDArray[Any]
    f_stat: np.typing.NDArray[Any]
    f_pvalues: np.typing.NDArray[Any]


def get_masker(
    mask: str | Nifti1Image,
    smoothing_fwhm: float,
    vox_size: float,
    n_jobs: int,
) -> MultiNiftiMasker:
    """Get masker."""
    return MultiNiftiMasker(
        mask,
        smoothing_fwhm=smoothing_fwhm,
        standardize=None,  # pyright: ignore[reportArgumentType]
        target_affine=np.eye(3) * vox_size,
        n_jobs=n_jobs,
    )


def _drop_subject_terms(
    design_matrix: pd.DataFrame,
    formula_variables: set[str],
) -> pd.DataFrame:
    """Remove subject-derived columns, including subject interactions."""
    if "subject" not in formula_variables:
        return design_matrix

    subject_columns = columns_using_variable(design_matrix, "subject")
    return design_matrix.drop(columns=list(subject_columns))


def run_query(  # noqa: PLR0913, PLR0915
    query: str,
    root: Path,
    inference_terms: set[str],
    tbl: pd.DataFrame,
    images: list[BIDSImageFile],
    masker: MultiNiftiMasker,
    n_perm: int,
    n_jobs: int,
    random_state: int,
    tfce: bool,
    handle_zero_voxels: str = ZERO_VOXEL_OPTS[0],  # pyright: ignore[reportUnknownParameterType, reportInvalidTypeForm]
    handle_multiple_sessions: str = MULTI_SES_OPTS[0],  # pyright: ignore[reportUnknownParameterType, reportInvalidTypeForm]
    voxelwise_standardization: str = STANDARDIZATION_OPTS[0],  # pyright: ignore[reportUnknownParameterType, reportInvalidTypeForm]
) -> tuple[PermutedOLSResult, pd.DataFrame]:
    """Run permuted OLS given a query, BIDS dataset, and tabular data file."""
    if "~" not in query:
        msg = "Invalid formula syntax"
        raise ValueError(msg)

    formula_variables = cast(
        "set[str]",
        Formula(query).rhs.required_variables,  # pyright: ignore[reportUnknownVariableType, reportAbstractUsage, reportUnknownMemberType, reportAttributeAccessIssue]
    )
    tbl_vars = formula_variables.copy()
    # verify that each inference_term is in tbl_vars

    tbl_vars.update(["subject", "session"])  # pyright: ignore[reportUnknownMemberType]

    lhs, rhs = query.split("~")
    lhs = lhs.strip()
    rhs = rhs.strip()

    image_df = pd.DataFrame()
    for index, image in enumerate(images):
        image_df = pd.concat(
            [
                image_df,
                pd.DataFrame(
                    {
                        "subject": image.get_entities()["sub"],
                        "session": image.get_entities()["ses"],
                        lhs: root / image.path,
                    },
                    index=[index],
                ),
            ]
        )

    tbl = tbl[list(tbl_vars)].merge(  # pyright: ignore[reportUnknownArgumentType]
        image_df, on=["subject", "session"], how="inner"
    )

    tbl = tbl.sort_values(by=["subject", "session"]).reset_index(drop=True)
    # note: the way the data frame is made into a cross-sectional one does not
    # care about missingness in variables on the RHS.
    # a better implementation would be to take missingness into account.
    # to do this, we need a function that can take in RHS and return the
    # names of variables.
    if handle_multiple_sessions in ["first", "last"]:
        # Keep only the first/last row for each subject
        # (e.g., first/last session per subject)
        tbl = tbl.drop_duplicates(
            subset=["subject"],
            keep=handle_multiple_sessions,  # type: ignore[arg-type]
        ).reset_index(drop=True)
    elif handle_multiple_sessions == "random":
        # For each subject, sample a single row at random. Use the provided
        # random_state for reproducibility.
        rng = np.random.default_rng(random_state)
        # Group by subject and pick one index per group
        chosen_idx: np.typing.NDArray[Any] = (
            tbl.groupby("subject", sort=False)[["session"]]  # pyright: ignore[reportUnknownMemberType]
            .apply(lambda g: rng.choice(g.index))
            .to_numpy()
        )
        tbl = tbl.loc[chosen_idx].reset_index(drop=True)
    elif handle_multiple_sessions == "all":
        # Do nothing, keep all visits
        pass
    else:
        msg = (
            f"{handle_multiple_sessions} is not a recognized option for "
            "handling multiple visits per subject"
        )
        raise ValueError(msg)

    # bring subject and session columns to the front
    tbl = tbl[
        ["subject", "session"]
        + [col for col in tbl.columns if col not in ["subject", "session"]]
    ]

    x_mat_mm = cast(
        "pd.DataFrame",
        model_matrix(rhs, tbl, na_action="ignore"),  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    )
    x_mat_mm = _drop_subject_terms(x_mat_mm, formula_variables)
    x_mat = x_mat_mm.to_numpy()  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]

    predictor_names: np.typing.NDArray[Any] = np.asarray(x_mat_mm.columns)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    non_intercept = predictor_names != "Intercept"

    all_zero = np.all(x_mat == 0, axis=0)  # pyright: ignore[reportUnknownArgumentType]
    zero_terms = predictor_names[non_intercept & all_zero].tolist()

    # Cancel analysis if any predictor columns contain only zeros after removing
    # observations with missing predictors
    if zero_terms:
        message = (
            "Analysis stopped: these predictor columns contain only zeros: "
            + ", ".join(zero_terms)
        )
        raise ValueError(message)

    # Build y_mat from the image paths corresponding to the filtered `tbl` so
    # rows of y_mat align with rows of x_mat.
    y_mat = prepare_y_mat(
        tbl[lhs].to_numpy(),  # pyright: ignore[reportUnknownMemberType]
        masker,
        handle_zero_voxels,
        voxelwise_standardization,
    )

    # handle missing independent variables by excluding observations
    # Remove rows from x_mat and y_mat where x_mat contains any missing values
    valid_rows = ~np.isnan(x_mat).any(axis=1)  # pyright: ignore[reportUnknownArgumentType]

    n_valid_rows = valid_rows.sum()
    if n_valid_rows < MIN_N_OBS:
        msg = (
            f"For the specified query {query}, there are only {n_valid_rows} "
            "observations in the dataset without any missingness. "
            "This is not sufficient for statistical analysis."
        )
        raise ValueError(msg)

    x_mat = x_mat[valid_rows, :]  # pyright: ignore[reportUnknownVariableType]
    y_mat = y_mat[valid_rows, :]  # pyright: ignore[reportUnknownVariableType]

    # Cancel analysis if any predictor columns contain only zeros after removing
    # observations with missing predictors
    all_zero = np.all(x_mat == 0, axis=0)  # pyright: ignore[reportUnknownArgumentType]
    zero_terms = predictor_names[non_intercept & all_zero].tolist()

    if zero_terms:
        raise ValueError(
            "Analysis stopped: these predictor columns contain only zeros "
            "after removing observations with missing predictors: "
            + ", ".join(zero_terms)
        )

    # ------------------------------
    # Compute OLS beta coefficients
    # ------------------------------
    ols_model = OLSModel(x_mat)  # pyright: ignore[reportUnknownArgumentType]
    ols_results = ols_model.fit(y_mat)  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
    beta_coef = ols_results.theta  # shape: (n_predictors, n_voxels)

    # MODEL DIAGNOSTICS

    r_square_results = ols_results.r_square  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType] # shape: (n_voxels,)
    non_intercept = np.asarray(x_mat_mm.columns) != "Intercept"  # type: ignore  # noqa: PGH003

    # Unavailable diagnostics default to NaN.
    n_voxels = y_mat.shape[1]
    f_stat = np.full(n_voxels, np.nan, dtype=np.float64)
    f_pvalues = np.full(n_voxels, np.nan, dtype=np.float64)

    if non_intercept.any():
        contrast = np.eye(x_mat.shape[1])[non_intercept]  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
        f_results = ols_results.Fcontrast(contrast)  # pyright: ignore[reportUnknownMemberType]

        f_stat = np.asarray(f_results.F).ravel()
        f_pvalues = f.sf(  # pyright: ignore[reportUnknownMemberType]
            f_stat,
            f_results.df_num,  # pyright: ignore[reportUnknownMemberType]
            f_results.df_den,  # pyright: ignore[reportUnknownMemberType]
        )

    # ------------------------------
    # Run permutation-based inference
    # ------------------------------
    is_inference_term = x_mat_mm.columns.isin(inference_terms)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    permutation_jobs = (
        min(cast("int", effective_n_jobs(n_jobs)), n_perm)
        if n_perm > 0
        else n_jobs
    )

    with warnings.catch_warnings():
        # Nilearn warns even when each job has exactly one permutation.
        warnings.filterwarnings(
            "ignore",
            message=(
                f"The specified number of permutations is {n_perm} "
                "and the number of jobs to be performed in parallel "
                rf"has set to {n_perm}\. "
            ),
            category=UserWarning,
        )
        res = permuted_ols(  # pyright: ignore[reportUnknownVariableType]
            tested_vars=x_mat[:, is_inference_term],
            target_vars=y_mat,  # pyright: ignore[reportUnknownArgumentType]
            confounding_vars=x_mat[:, ~is_inference_term],
            n_perm=n_perm,
            n_jobs=permutation_jobs,
            random_state=random_state,
            masker=masker,
            tfce=tfce,
            output_type="dict",
        )

    res["tested_var_names"] = x_mat_mm.columns[is_inference_term].to_list()  # pyright: ignore[reportIndexIssue, reportUnknownMemberType]

    # Attach OLS betas explicitly
    res["beta"] = beta_coef[is_inference_term, :]  # pyright: ignore[reportIndexIssue]
    res["r_square"] = r_square_results  # pyright: ignore[reportIndexIssue] # shape: (n_voxels,)
    res["f_stat"] = f_stat  # pyright: ignore[reportIndexIssue] # shape: (n_voxels,)
    res["f_pvalues"] = f_pvalues  # pyright: ignore[reportIndexIssue] # shape: (n_voxels,)

    # Include final table
    return res, tbl  # pyright: ignore[reportUnknownVariableType, reportReturnType]


def _extract_on_analysis_grid(
    source: str | Path | Nifti1Image,
    masker: MultiNiftiMasker,
    cropped_masker: MultiNiftiMasker,
) -> np.typing.ArrayLike:
    """Extract one observation, aligning it to the analysis grid if needed."""
    image = load_img(source)
    mask = cast("Nifti1Image", masker.mask_img_)  # pyright: ignore[reportUnknownMemberType]
    if image.shape[:3] != mask.shape or not np.allclose(
        np.asarray(image.affine), np.asarray(mask.affine)
    ):
        masker = cropped_masker
        mask = cast("Nifti1Image", masker.mask_img_)  # pyright: ignore[reportUnknownMemberType]
        image = cast(
            "Nifti1Image",
            resample_img(  # pyright: ignore[reportUnknownMemberType]
                load_img(image, dtype=masker.dtype),  # pyright: ignore[reportUnknownArgumentType, reportUnknownMemberType]
                target_affine=mask.affine,
                target_shape=mask.shape,
                interpolation="continuous",
                copy=False,
            ),
        )
    signals = cast(
        "Sequence[np.typing.ArrayLike]",
        masker.transform_imgs([image], n_jobs=1),  # pyright: ignore[reportUnknownMemberType]
    )
    return signals[0]


def _extract_with_resampling(
    sources: Sequence[str | Path | Nifti1Image], masker: MultiNiftiMasker
) -> Sequence[np.typing.ArrayLike]:
    """Reuse a cropped grid for interpolation and keep the full output mask."""
    # Match Nilearn's padded crop before smoothing resampled images.
    cropped_mask = cast("Nifti1Image", crop_img(masker.mask_img_))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    params = masker.get_params()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    params.update(  # pyright: ignore[reportUnknownMemberType]
        mask_img=cropped_mask,
        target_affine=None,
        target_shape=None,
        reports=False,
    )
    cropped_masker = MultiNiftiMasker(**params)  # pyright: ignore[reportUnknownArgumentType]
    cropped_masker.fit()  # pyright: ignore[reportUnknownMemberType]
    return cast(
        "Sequence[np.typing.ArrayLike]",
        Parallel(n_jobs=masker.n_jobs)(  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            delayed(_extract_on_analysis_grid)(source, masker, cropped_masker)  # pyright: ignore[reportUnknownMemberType]
            for source in sources
        ),
    )


def prepare_y_mat(
    lhs_values: np.typing.ArrayLike,
    masker: MultiNiftiMasker,
    handle_zero_voxels: str = ZERO_VOXEL_OPTS[0],  # pyright: ignore[reportUnknownParameterType, reportInvalidTypeForm])
    voxelwise_standardization: str = STANDARDIZATION_OPTS[0],
) -> np.typing.NDArray[Any]:
    """Exclude invalid voxels, update the masker, and standardize the data."""
    if masker.mask_img is None:  # pyright: ignore[reportUnknownMemberType]
        signals = masker.fit_transform(lhs_values)  # pyright: ignore[reportCallIssue, reportArgumentType, reportUnknownMemberType, reportUnknownVariableType]
    else:
        # Fit the supplied mask before passing data for signal extraction.
        masker.fit()  # pyright: ignore[reportUnknownMemberType]
        if masker.target_affine is None:  # pyright: ignore[reportUnknownMemberType]
            signals = masker.transform(lhs_values)  # pyright: ignore[reportArgumentType, reportUnknownMemberType, reportUnknownVariableType]
        else:
            signals = _extract_with_resampling(
                cast("Sequence[str | Path | Nifti1Image]", lhs_values), masker
            )
    y_mat = np.vstack(cast("Sequence[np.typing.ArrayLike]", signals))
    exclude_col = np.isnan(y_mat).any(axis=0)  # pyright: ignore[reportUnknownArgumentType]
    if handle_zero_voxels == "exclude":
        # Exclude voxels (columns) where any observation is 0.
        exclude_col = np.logical_or(exclude_col, (y_mat == 0).any(axis=0))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    keep_col = np.asarray(~exclude_col, dtype=bool)
    if not keep_col.any():
        msg = "No voxels remain after exclusion."
        raise ValueError(msg)

    if exclude_col.any():
        # Map the original column positions into 3D before updating the masker.
        updated_mask = masker.inverse_transform(keep_col.astype(np.uint8))  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
        masker.set_params(mask_img=updated_mask).fit()  # pyright: ignore[reportUnknownMemberType]
        y_mat = y_mat[:, keep_col]

    # center (or scale) voxelwise values by computing a single mean
    # (and a single standard deviation) across all voxels and observations
    # - center: x - mean
    # - scale (z-score): (x - mean) / sd
    if voxelwise_standardization in ["center", "scale"]:
        y_mat -= np.mean(y_mat)
    if voxelwise_standardization == "scale":
        y_mat /= np.std(y_mat)

    return y_mat
