"""MaxCombat: regularised ComBat batch-effect correction, largely based on reComBat (Michael F. Adamer: https://github.com/BorgwardtLab/reComBat).

# Original BSD-3-Clause license applies, see THIRD_PARTY_NOTICES.md.

Convention
----------
- ``data``: (n_genes, n_samples) — genes as rows, samples as columns.
- ``batches``: (n_samples,) array of batch labels (any hashable, compared with ==).
- ``preserved_covariates``, ``dropped_covariates``: (n_samples, k) covariate matrices, already numerically encoded
  (e.g. one-hot for categorical covariates). With the pandas version you passed
  DataFrames with a ``_numerical`` postfix; build the encoded matrix yourself,
  e.g. with ``sklearn.preprocessing.OneHotEncoder(drop="first")``.
"""

from __future__ import annotations

import inspect
import logging
import multiprocessing
import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from joblib import Parallel, delayed
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from tqdm import tqdm

Array = npt.NDArray[np.float64]

logger = logging.getLogger("maxcombat")

_MODELS = {
    "linear": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
    "elastic_net": ElasticNet,
}

CONFIG_DTYPES = {
    "alpha": float,
    "l1_ratio": float,
    "max_iter": int,
    "tol": float,
    "random_state": int,
}

DEFAULT_MODEL = "elastic_net"
DEFAULT_CONV_CRITERION = 1e-4
DEFAULT_MAX_ITER = 1000

DEFAULT_CONFIG = {
    "alpha": 1e-9,
    "copy_X": False,
    "selection": "random",
    "random_state": 42,
}

DEFAULT_NJOBS = 8


class SingleBatchException(Exception):
    pass


class MaxCombat:
    """Regularised ComBat batch-effect corrector.

    Parameters
    ----------
    parametric : bool
        Use parametric empirical Bayes optimization (True) or non-parametric (False).
    model : str
        Regression model used for standardization: "linear", "ridge", "lasso" or "elastic_net".
    config : dict | None
        Extra keyword arguments forwarded to the scikit-learn regressor.
    conv_criterion : float
        Relative convergence criterion of the parametric empirical Bayes optimization.
    max_iter : int
        Maximum number of steps of the parametric empirical Bayes optimization.
    n_jobs : int | None
        Number of parallel jobs in the non-parametric optimization. Defaults to min(<all CPUs>, 8)
    mean_only : bool
        Adjust the mean only, no scaling.
    optimize_params : bool
        Perform empirical Bayes optimization.
    reference_batch
        Batch label left unadjusted. None to adjust all batches.
    verbose : bool
        Enable info logging.
    """

    def __init__(
        self,
        parametric: bool = True,
        model: str | None = None,
        config: dict[str, Any] | None = None,
        conv_criterion: float | None = None,
        max_iter: int | None = None,
        n_jobs: int | None = None,
        mean_only: bool = False,
        optimize_params: bool = True,
        reference_batch: Any = None,
        clip_negative_values: bool = False,
        verbose: bool = True,
    ) -> None:
        if model is not None and model not in _MODELS:
            raise ValueError(
                f"Unknown model {model!r}, choose one of {sorted(_MODELS)}."
            )
        self.parametric = parametric
        self.model = model or DEFAULT_MODEL
        self.config: dict[str, Any] = build_config(config, self.model)
        self.conv_criterion = (
            conv_criterion if conv_criterion is not None else DEFAULT_CONV_CRITERION
        )
        self.max_iter = max_iter if max_iter is not None else DEFAULT_MAX_ITER
        self.n_jobs = (
            n_jobs
            if n_jobs is not None
            else min(DEFAULT_NJOBS, multiprocessing.cpu_count())
        )
        self.mean_only = mean_only
        self.optimize_params = optimize_params
        self.reference_batch = reference_batch
        self.clip_negative_values = clip_negative_values
        if not verbose:
            logger.setLevel(logging.WARNING)
        self._fitted = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        data: Array,
        batches: npt.NDArray[Any],
        preserved_covariates: Array | None = None,
        dropped_covariates: Array | None = None,
        sample_names: npt.NDArray[Any] | list | None = None,
    ) -> "MaxCombat":  # noqa UP037
        """Fit maxcombat.

        Samples that are alone in their batch (orphans) are dropped
        automatically, together with the matching rows of preserved_covariates and dropped_covariates. The
        boolean mask actually applied is exposed in ``self.keep_mask_`` so
        callers can realign sample names afterwards.

        Parameters
        ----------
        data : (n_genes, n_samples) array
        batches : (n_samples,) array of batch labels, aligned on data columns
        preserved_covariates : (n_samples, k) array, optional — covariates to be considered during batch effect correction
        dropped_covariates : (n_samples, k) array, optional — covariates to be ignored during batch effect correction
        sample_names : (n_samples,) array, optional — sample labels, used only
            for logging orphan-sample removal
        """
        # --------------------------------------------------------------
        # PREPROCESSING: drop orphan samples (batches with a single sample)
        # --------------------------------------------------------------
        orphans = find_orphan_samples(batches)
        keep = np.ones(batches.shape[0], dtype=bool)
        keep[orphans] = False

        if orphans.size:
            for idx in orphans:
                name = sample_names[idx] if sample_names is not None else f"#{idx}"
                warnings.warn(
                    f"Sample {name} is alone in its batch. Removing this sample."
                )
            data = data[:, keep]
            batches = batches[keep]
            preserved_covariates = (
                preserved_covariates[keep] if preserved_covariates is not None else None
            )
            dropped_covariates = (
                dropped_covariates[keep] if dropped_covariates is not None else None
            )
            logger.info(f"Removed {orphans.size} orphan samples.")

        # Exposed so callers can realign sample names on the kept samples.
        self.keep_mask_ = keep

        if data.shape[1] == 0:
            raise ValueError("No samples left after removing orphan samples.")

        data_sxg = self._validate(
            data, batches, preserved_covariates, dropped_covariates
        )
        logger.info("Fitting maxcombat.")

        unique_batches, batches_one_hot = self._one_hot(batches)

        if self.reference_batch is not None:
            if self.reference_batch not in unique_batches:
                warnings.warn(
                    "Reference batch %r not found; adjusting all batches.",
                    self.reference_batch,
                )
            else:
                self._reference_batch_idx = int(
                    np.flatnonzero(unique_batches == self.reference_batch)[0]
                )
                # True membership mask, independent of the one-hot trick below.
                self._reference_sample_mask = batches == self.reference_batch
                batches_one_hot[:, self._reference_batch_idx] = 1

        logger.info("Fitting the linear model.")
        Z = self._fit_model(
            data_sxg, batches_one_hot, preserved_covariates, dropped_covariates
        )

        if self.optimize_params:
            if self.parametric:
                logger.info("Starting the parametric empirical Bayes optimization.")
                self._parametric_optimization(Z, batches_one_hot)
            else:
                logger.info("Starting the non-parametric empirical Bayes optimization.")
                self._non_parametric_optimization(Z, batches_one_hot)
        else:
            logger.info("Computing parameters without optimization.")
            self.gamma_star_hat_, self.delta_star_squared_hat_ = self._initial_values(
                Z, batches_one_hot
            )

        if self.reference_batch is not None and self.reference_batch in unique_batches:
            self.gamma_star_hat_[self._reference_batch_idx] = 1.0
            self.delta_star_squared_hat_[self._reference_batch_idx] = 1.0

        self._fitted = True
        logger.info("maxcombat fitted.")
        return self

    def transform(
        self,
        data: Array,
        batches: npt.NDArray[Any],
        preserved_covariates: Array | None = None,
        dropped_covariates: Array | None = None,
    ) -> Array:
        """Adjust data. Batch labels, covariates and gene count must match the fitted model."""
        if not self._fitted:
            raise AttributeError("MaxCombat has not been fitted yet. Call fit() first.")
        data_sxg = self._validate(
            data, batches, preserved_covariates, dropped_covariates
        )
        if data_sxg.shape[1] != self.alpha_.shape[1]:
            raise ValueError("Wrong number of genes.")

        unique_batches, batches_one_hot = self._one_hot(batches)
        if batches_one_hot.shape[1] != self.gamma_star_hat_.shape[0]:
            raise ValueError("Wrong number of batches.")
        if self.reference_batch is not None and self.reference_batch in unique_batches:
            batches_one_hot[:, self._reference_batch_idx] = 1

        preserved_covariates_tmp = (
            preserved_covariates @ self.beta_x_
            if preserved_covariates is not None
            else 0.0
        )
        dropped_covariates_tmp = (
            dropped_covariates @ self.beta_c_ if dropped_covariates is not None else 0.0
        )  # fixed: original used beta_x_ here

        Z = (
            data_sxg - self.alpha_ - preserved_covariates_tmp - dropped_covariates_tmp
        ) / np.sqrt(self.sigma_)
        adjusted_sxg = self._adjust_data(Z, batches_one_hot, preserved_covariates)

        if self.reference_batch is not None:
            reference_samples = batches == self.reference_batch
            adjusted_sxg[reference_samples] = data_sxg[reference_samples]

        logger.info("Transform finished.")
        return adjusted_sxg.T  # back to (n_genes, n_samples)

    def fit_transform(
        self,
        data: Array,
        batches: npt.NDArray[Any],
        preserved_covariates: Array | None = None,
        dropped_covariates: Array | None = None,
        sample_names: npt.NDArray[Any] | list | None = None,
    ) -> Array:
        """Fit, then adjust data in one go.

        Orphan samples are dropped inside ``fit``; the returned array has
        ``keep_mask_.sum()`` columns, in the original column order.
        """
        return self.fit(
            data,
            batches,
            preserved_covariates,
            dropped_covariates,
            sample_names=sample_names,
        ).transform(
            data[:, self.keep_mask_],
            batches[self.keep_mask_],
            preserved_covariates=preserved_covariates[self.keep_mask_]
            if preserved_covariates is not None
            else None,
            dropped_covariates=dropped_covariates[self.keep_mask_]
            if dropped_covariates is not None
            else None,
        )

    def post_process(self, data: Array) -> Array:
        """Post-process data after correction."""
        corrected = data
        if self.clip_negative_values:
            logger.info("Clipping negative values to 0")
            total = data.size
            corrected, n_clipped = clip_negative_values(data)
            logger.info(
                f"Clipped {n_clipped} ({100 * n_clipped / max(total, 1):.2f}%) negative values to 0"
            )
        return corrected

    # ------------------------------------------------------------------
    # Validation and encoding
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(
        data: Array,
        batches: npt.NDArray[Any],
        preserved_covariates: Array | None = None,
        dropped_covariates: Array | None = None,
    ) -> Array:
        data = np.asarray(data, dtype=float)
        batches = np.asarray(batches)
        if data.ndim != 2:
            raise ValueError(f"data must be 2D (n_genes, n_samples), got {data.ndim}D.")
        if data.shape[1] != batches.shape[0]:
            raise ValueError("data has a different number of samples than batches.")
        if np.isnan(data).any():
            raise ValueError("The data contains NaN values.")
        if (
            batches.shape[0]
            and np.array(
                [b is None or (isinstance(b, float) and np.isnan(b)) for b in batches]
            ).any()
        ):
            raise ValueError("The batches contain NaN values.")
        for name, M in (
            ("preserved_covariates", preserved_covariates),
            ("dropped_covariates", dropped_covariates),
        ):
            if M is None:
                continue
            M = np.asarray(M, dtype=float)
            if M.shape[0] != data.shape[1]:
                raise ValueError(
                    f"Design matrix {name} has a different number of samples than data."
                )
            if np.isnan(M).any():
                raise ValueError(f"The design matrix {name} contains NaN values.")
        data_sxg = data.T  # (n_samples, n_genes)
        if np.unique(batches).size < 2:
            raise SingleBatchException(
                "There should be at least two batches in the dataset."
            )
        return data_sxg

    @staticmethod
    def _one_hot(batches: npt.NDArray[Any]) -> tuple[npt.NDArray[Any], Array]:
        unique_batches = np.unique(batches)
        batches_one_hot = (batches[:, None] == unique_batches[None, :]).astype(float)
        if np.any(batches_one_hot.sum(axis=0) == 1):
            raise ValueError("There should be at least two samples in each batch.")
        return unique_batches, batches_one_hot

    # ------------------------------------------------------------------
    # Linear model
    # ------------------------------------------------------------------

    def _fit_model(
        self,
        data_sxg: Array,
        batches_one_hot: Array,
        preserved_covariates: Array | None,
        dropped_covariates: Array | None,
    ) -> Array:
        n_batches = batches_one_hot.shape[1]
        covariates = [batches_one_hot]
        if preserved_covariates is not None:
            covariates.append(np.asarray(preserved_covariates, dtype=float))
        if dropped_covariates is not None:
            covariates.append(np.asarray(dropped_covariates, dtype=float))
        design = np.hstack(covariates)
        design = np.atleast_2d(np.asarray(design, dtype=float))
        x_dim = (
            0
            if preserved_covariates is None
            else np.asarray(preserved_covariates, dtype=float).shape[1]
        )
        c_dim = (
            0
            if dropped_covariates is None
            else np.asarray(dropped_covariates, dtype=float).shape[1]
        )

        regressor = _MODELS[self.model](fit_intercept=False, **self.config)
        regressor.fit(design, data_sxg)
        coef = regressor.coef_.T  # (n_covariates, n_genes)

        if self.reference_batch is None:
            self.alpha_ = (
                batches_one_hot.sum(axis=0, keepdims=True)
                @ coef[:n_batches]
                / batches_one_hot.sum()
            )
        else:
            self.alpha_ = coef[self._reference_batch_idx][None, :]
        self.beta_x_ = coef[n_batches : n_batches + x_dim]
        self.beta_c_ = coef[n_batches + x_dim : n_batches + x_dim + c_dim]

        data_hat = design @ coef
        if self.reference_batch is None:
            self.sigma_ = np.mean((data_sxg - data_hat) ** 2, axis=0, keepdims=True)
        else:
            mask = self._reference_sample_mask
            self.sigma_ = np.mean(
                (data_sxg[mask] - data_hat[mask]) ** 2, axis=0, keepdims=True
            )

        Z = (
            data_sxg
            - (
                design[:, n_batches : n_batches + x_dim] @ self.beta_x_
                if x_dim
                else 0.0
            )
            - (design[:, n_batches + x_dim :] @ self.beta_c_ if c_dim else 0.0)
            - self.alpha_
        ) / np.sqrt(self.sigma_)
        return Z

    # ------------------------------------------------------------------
    # Empirical Bayes
    # ------------------------------------------------------------------

    @staticmethod
    def _initial_values(Z: Array, batches_one_hot: Array) -> tuple[Array, Array]:
        gamma_hat = np.vstack(
            [
                Z[batches_one_hot[:, i] == 1].mean(axis=0)
                for i in range(batches_one_hot.shape[1])
            ]
        )
        delta_hat_squared = np.vstack(
            [
                Z[batches_one_hot[:, i] == 1].var(axis=0, ddof=1)
                for i in range(batches_one_hot.shape[1])
            ]
        )
        return gamma_hat, delta_hat_squared

    def _parametric_initial_values(self, Z: Array, batches_one_hot: Array):
        gamma_hat, delta_hat_squared = self._initial_values(Z, batches_one_hot)
        gamma_bar = gamma_hat.mean(axis=1)
        tau_bar_squared = gamma_hat.var(axis=1, ddof=1)
        v_bar = delta_hat_squared.mean(axis=1)
        s_bar_squared = delta_hat_squared.var(axis=1, ddof=1)
        lambda_bar = (v_bar**2 + 2 * s_bar_squared) / s_bar_squared
        theta_bar = (v_bar**3 + v_bar * s_bar_squared) / s_bar_squared
        return (
            gamma_hat,
            gamma_bar,
            delta_hat_squared,
            tau_bar_squared,
            lambda_bar,
            theta_bar,
        )

    @staticmethod
    def _new_gamma(
        n_i: float,  # scalar
        tau_bar_squared_i: float,  # scalar
        gamma_hat_i: Array,  # (n_genes,)
        delta_star_squared_i: Array,  # (n_genes,)
        gamma_bar_i: float,  # scalar
    ) -> Array:  # (n_genes,)
        num = n_i * tau_bar_squared_i * gamma_hat_i + delta_star_squared_i * gamma_bar_i
        den = n_i * tau_bar_squared_i + delta_star_squared_i
        return num / den

    @staticmethod
    def _new_delta_star_squared(
        theta_bar_i: float,  # scalar
        Z_i: Array,  # (n_i, n_genes)
        gamma_star_new_i: Array,  # (n_genes,)
        n_i: float,  # scalar
        lambda_bar_i: float,  # scalar
    ) -> Array:  # (n_genes,)
        num = theta_bar_i + 0.5 * np.sum((Z_i - gamma_star_new_i) ** 2, axis=0)
        den = 0.5 * n_i + lambda_bar_i - 1
        return num / den

    def _parametric_update(
        self,
        gamma_star_i: Array,  # (n_genes,)
        delta_star_squared_i: Array,  # (n_genes,)
        n_i: float,  # scalar
        tau_bar_squared_i: float,  # scalar
        gamma_hat_i: Array,  # (n_genes,)
        gamma_bar_i: float,  # scalar
        theta_bar_i: float,  # scalar
        lambda_bar_i: float,  # scalar
        Z_i: Array,  # (n_i, n_genes)
    ) -> tuple[Array, Array]:  # ((n_genes,), (n_genes,))
        iterations = 0
        convergence = self.conv_criterion + 1
        while convergence > self.conv_criterion and iterations < self.max_iter:
            gamma_star_new_i = self._new_gamma(
                n_i, tau_bar_squared_i, gamma_hat_i, delta_star_squared_i, gamma_bar_i
            )
            delta_star_squared_new_i = self._new_delta_star_squared(
                theta_bar_i, Z_i, gamma_star_new_i, n_i, lambda_bar_i
            )
            convergence = max(
                np.max(np.abs(gamma_star_new_i - gamma_star_i) / gamma_star_i),
                np.max(
                    np.abs(delta_star_squared_new_i - delta_star_squared_i)
                    / delta_star_squared_i
                ),
            )
            gamma_star_i, delta_star_squared_i = (
                gamma_star_new_i,
                delta_star_squared_new_i,
            )
            iterations += 1
        if iterations >= self.max_iter:
            warnings.warn(
                "Maximum number of iterations reached in the parametric optimization.",
                RuntimeWarning,
                stacklevel=2,
            )
        return gamma_star_i, delta_star_squared_i

    def _parametric_optimization(self, Z: Array, batches_one_hot: Array) -> None:
        (
            gamma_hat,
            gamma_bar,
            delta_hat_squared,
            tau_bar_squared,
            lambda_bar,
            theta_bar,
        ) = self._parametric_initial_values(Z, batches_one_hot)
        n = batches_one_hot.sum(axis=0)
        gamma_star = gamma_hat.copy()
        delta_star_squared = delta_hat_squared.copy()
        for i in range(batches_one_hot.shape[1]):
            if self.mean_only:
                gamma_star[i] = self._new_gamma(
                    1, tau_bar_squared[i], gamma_hat[i], 1.0, gamma_bar[i]
                )
                delta_star_squared[i] = np.ones_like(delta_hat_squared[i])
            else:
                gamma_star[i], delta_star_squared[i] = self._parametric_update(
                    gamma_star[i],
                    delta_star_squared[i],
                    n[i],
                    tau_bar_squared[i],
                    gamma_hat[i],
                    gamma_bar[i],
                    theta_bar[i],
                    lambda_bar[i],
                    Z[batches_one_hot[:, i] == 1],
                )
        self.gamma_star_hat_ = gamma_star
        self.delta_star_squared_hat_ = delta_star_squared
        logger.info("Optimization finished.")

    # ------------------------------------------------------------------
    # Non-parametric optimization
    # ------------------------------------------------------------------

    @staticmethod
    def _weights_for_gene(
        g: int,
        Z_ig: Array,  # (n_i,)
        gamma_hat_i: Array,  # (n_genes,)
        delta_hat_squared_i: Array,  # (n_genes,)
    ) -> Array:  # (n_genes - 1,)
        tmp = (Z_ig.reshape(-1, 1) - np.delete(gamma_hat_i, g)) ** 2 / np.delete(
            delta_hat_squared_i, g
        )
        return np.prod(
            (1 / np.sqrt(2 * np.pi * np.delete(delta_hat_squared_i, g)))
            * np.exp(-0.5 * tmp),
            axis=0,
        )

    def _compute_weights(
        self,
        Z_i: Array,  # (n_i, n_genes)
        gamma_hat_i: Array,  # (n_genes,)
        delta_hat_squared_i: Array,  # (n_genes,)
    ) -> Array:  # (n_genes, n_genes - 1)
        return np.vstack(
            Parallel(n_jobs=self.n_jobs)(
                delayed(self._weights_for_gene)(
                    g, Z_i[:, g], gamma_hat_i, delta_hat_squared_i
                )
                for g in range(Z_i.shape[1])
            )
        )

    def _non_parametric_optimization(self, Z: Array, batches_one_hot: Array) -> None:
        gamma_hat, delta_hat_squared = self._initial_values(Z, batches_one_hot)
        gamma_star = np.zeros_like(gamma_hat)
        delta_star_squared = np.zeros_like(delta_hat_squared)
        for i in tqdm(
            range(batches_one_hot.shape[1]),
            desc="Non-parametric optimization",
            disable=not logger.isEnabledFor(logging.INFO),
        ):
            if self.mean_only:
                delta_hat_squared[i] = np.ones_like(delta_hat_squared[i])
            Z_i = Z[batches_one_hot[:, i] == 1]
            weights = self._compute_weights(Z_i, gamma_hat[i], delta_hat_squared[i])
            gamma_star[i] = np.vstack(
                [weights[j] * np.delete(gamma_hat[i], j) for j in range(Z.shape[1])]
            ).sum(axis=1) / weights.sum(axis=1)
            delta_star_squared[i] = np.vstack(
                [
                    weights[j] * np.delete(delta_hat_squared[i], j)
                    for j in range(Z.shape[1])
                ]
            ).sum(axis=1) / weights.sum(axis=1)
        self.gamma_star_hat_ = gamma_star
        self.delta_star_squared_hat_ = delta_star_squared
        logger.info("Optimization finished.")

    # ------------------------------------------------------------------
    # Adjustment
    # ------------------------------------------------------------------

    def _adjust_data(
        self, Z: Array, batches_one_hot: Array, preserved_covariates: Array | None
    ) -> Array:
        adjusted = np.zeros_like(Z)
        for i in range(batches_one_hot.shape[1]):
            mask = batches_one_hot[:, i] == 1
            adjusted[mask] = (Z[mask] - self.gamma_star_hat_[i]) / np.sqrt(
                self.delta_star_squared_hat_[i]
            )
        adjusted = np.sqrt(self.sigma_) * adjusted + self.alpha_
        if preserved_covariates is not None:  # desired variation is added back
            adjusted += np.asarray(preserved_covariates, dtype=float) @ self.beta_x_
        return adjusted


# ----------------------------------------------------------------------
# Preprocessing helpers
# ----------------------------------------------------------------------


def build_config(config: dict | None, model: str) -> dict:
    recombat_config = dict(DEFAULT_CONFIG)
    if config is not None:
        recombat_config.update(config)
    # inspecting the model function signature to check if it accepts all params
    sig = inspect.signature(_MODELS[model])
    # cast config values to the dtypes declared in CONFIG_DTYPES
    return {
        key: CONFIG_DTYPES[key](value) if key in CONFIG_DTYPES else value
        for key, value in recombat_config.items()
        if key in sig.parameters
    }


def find_orphan_samples(batches: npt.NDArray[Any]) -> npt.NDArray[np.int64]:
    """Return indices of samples belonging to a batch containing a single sample."""
    batches = np.asarray(batches)
    values, counts = np.unique(batches, return_counts=True)
    orphans = np.flatnonzero(np.isin(batches, values[counts == 1]))
    return orphans


def drop_orphan_samples(
    data: Array, batches: npt.NDArray[Any]
) -> tuple[Array, npt.NDArray[Any], npt.NDArray[np.int64]]:
    """Drop samples that are alone in their batch.

    Returns (data, batches, dropped_indices)."""
    orphans = find_orphan_samples(batches)
    keep = np.ones(batches.shape[0], dtype=bool)
    keep[orphans] = False
    return data[:, keep], batches[keep], orphans


# ------------------------------------------------------------------
# Post-processing helpers
# ------------------------------------------------------------------


def clip_negative_values(data: Array) -> tuple[Array, int]:
    """Clip negative values to 0. Returns (clipped_data, n_clipped_values)."""
    n_clipped = int((data < 0).sum())
    return np.clip(data, 0.0, None), n_clipped
