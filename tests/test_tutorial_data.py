"""Integration tests: run maxcombat on the reComBat tutorial dataset.

The tutorial data is standardized expression data (samples x genes in the
original CSV, transposed here). Batches are the `gse` study accessions, as in
the original tutorial notebook. The tutorial uses ridge regression with a tiny
regularisation (alpha=1e-9), which is fast and known to work well on this
dataset; we follow it for the full-size tests.
"""

from __future__ import annotations

import numpy as np

from maxcombat.core import MaxCombat, find_orphan_samples

BASE_RECOMBAT_KWARGS = {"verbose": False}


def _batch_mean_dispersion(data: np.ndarray, batches: np.ndarray) -> float:
    """Mean over genes of the std over batches of the per-batch means.

    A batch-effect proxy: it should decrease after correction."""
    unique = np.unique(batches)
    batch_means = np.vstack(
        [data[:, batches == b].mean(axis=1) for b in unique]
    )  # (n_batches, n_genes)
    return float(np.mean(batch_means.std(axis=0)))


# ----------------------------------------------------------------------
# Full dataset, parametric (fast path)
# ----------------------------------------------------------------------


def test_fit_transform_tutorial_data(tutorial_dataset):
    """maxcombat runs on the full tutorial dataset and returns the same shape."""
    data, batches = tutorial_dataset["data"], tutorial_dataset["batches"]
    model = MaxCombat(**BASE_RECOMBAT_KWARGS)
    corrected = model.fit_transform(
        data, batches, sample_names=tutorial_dataset["sample_names"]
    )

    # orphan samples are dropped inside fit(); compare against the kept samples
    keep = np.isin(
        np.arange(batches.shape[0]), find_orphan_samples(batches), invert=True
    )
    assert corrected.shape == (data.shape[0], int(keep.sum()))
    assert np.isfinite(corrected).all()


def test_batch_effect_is_reduced(tutorial_dataset):
    """The dispersion of per-batch means must decrease after correction."""
    data, batches = tutorial_dataset["data"], tutorial_dataset["batches"]
    keep = np.isin(
        np.arange(batches.shape[0]), find_orphan_samples(batches), invert=True
    )
    data, batches = data[:, keep], batches[keep]

    model = MaxCombat(**BASE_RECOMBAT_KWARGS)
    corrected = model.fit_transform(data, batches)

    before = _batch_mean_dispersion(data, batches)
    after = _batch_mean_dispersion(corrected, batches)
    assert after < before


def test_reference_batch_left_unadjusted(tutorial_dataset):
    """With a reference batch, its samples must be returned unchanged."""
    data, batches = tutorial_dataset["data"], tutorial_dataset["batches"]
    keep = np.isin(
        np.arange(batches.shape[0]), find_orphan_samples(batches), invert=True
    )
    data, batches = data[:, keep], batches[keep]

    # pick a reference batch large enough to be robust
    values, counts = np.unique(batches, return_counts=True)
    reference_batch = values[np.argmax(counts)]

    model = MaxCombat(reference_batch=reference_batch, **BASE_RECOMBAT_KWARGS)
    corrected = model.fit_transform(data, batches)

    reference_samples = batches == reference_batch
    assert reference_samples.sum() >= 2
    np.testing.assert_allclose(
        corrected[:, reference_samples],
        data[:, reference_samples],
        rtol=1e-6,
        atol=1e-8,
    )
    # and the other batches must actually have been adjusted
    other = ~reference_samples
    assert not np.allclose(corrected[:, other], data[:, other])


def test_clip_negative_values_option(tutorial_dataset_small):
    """The clip_negative_values option must return an all-non-negative matrix."""
    data, batches = tutorial_dataset_small["data"], tutorial_dataset_small["batches"]
    model = MaxCombat(clip_negative_values=True, **BASE_RECOMBAT_KWARGS)
    corrected = model.fit_transform(data, batches)
    corrected = model.post_process(corrected)
    assert (corrected >= 0).all()


# ----------------------------------------------------------------------
# Small gene subset, non-parametric (O(n_genes^2), marked slow)
# ----------------------------------------------------------------------


# @pytest.mark.slow
def test_non_parametric_on_small_subset(tutorial_dataset_small):
    """The non-parametric optimization runs and corrects on a gene subset."""
    data, batches = tutorial_dataset_small["data"], tutorial_dataset_small["batches"]
    keep = np.isin(
        np.arange(batches.shape[0]), find_orphan_samples(batches), invert=True
    )
    data, batches = data[:, keep], batches[keep]

    model = MaxCombat(parametric=False, model="ridge", config={"alpha": 1e-10})
    corrected = model.fit_transform(data, batches)

    assert corrected.shape == data.shape
    assert np.isfinite(corrected).all()
    assert _batch_mean_dispersion(corrected, batches) < _batch_mean_dispersion(
        data, batches
    )
