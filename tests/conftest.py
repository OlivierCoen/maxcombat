"""Fixtures for the maxcombat test suite.

Data comes from the reComBat tutorial dataset
(https://github.com/BorgwardtLab/reComBat, BSD-3-Clause, Michael F. Adamer):

- data_standardized_20211027.csv: expression matrix, SAMPLES as rows (column
  ``gsm``), genes as columns. maxcombat expects genes as rows, samples as
  columns, hence the transposition done in the fixtures below.
- metadata_allChip_20211027.csv: per-sample metadata (gsm -> gse, etc.).
  The tutorial uses ``gse`` (the study accession) as the batch label.

Files are downloaded once and cached in tests/data. Set MAXCOMBAT_TEST_DATA_DIR
to point at an existing copy (e.g. on CI with pre-fetched artifacts).
"""

from __future__ import annotations

import csv
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from tempfile import gettempdir

DATA_DIR = Path(os.environ.get("MAXCOMBAT_TEST_DATA_DIR", Path(__file__).parent / "data"))

TUTORIAL_FILES = {
    "data_standardized_20211027.csv": (
        "https://raw.githubusercontent.com/BorgwardtLab/reComBat/main/tutorial/data_standardized_20211027.csv"
    ),
    "metadata_allChip_20211027.csv": (
        "https://raw.githubusercontent.com/BorgwardtLab/reComBat/main/tutorial/metadata_allChip_20211027.csv"
    ),
}


def _ensure_downloaded() -> None:
    """Download the tutorial files if they are not cached yet."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in TUTORIAL_FILES.items():
        target = DATA_DIR / filename
        if target.exists():
            continue
        try:
            urllib.request.urlretrieve(url, target)  # noqa: S310 (fixed https URL)
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"Could not download tutorial file {filename}: {exc}")


def _load_tutorial_dataset(n_genes: int | None = None) -> dict:
    """Load the tutorial expression matrix + batches as NumPy arrays.

    Returns a dict with:
    - data:        (n_genes, n_samples) float array, genes as rows
    - batches:     (n_samples,) array of `gse` study labels
    - gene_names:  list of gene IDs (rows of data)
    - sample_names: list of gsm sample IDs (columns of data)
    """
    _ensure_downloaded()

    counts_file = DATA_DIR / "data_standardized_20211027.csv"
    metadata_file = DATA_DIR / "metadata_allChip_20211027.csv"

    # --- counts: samples as rows, genes as columns in the CSV ---
    with open(counts_file, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        gene_names = header[1:]
        sample_names = []
        rows = []
        for row in reader:
            sample_names.append(row[0])
            rows.append(row[1:])
    data_samples_x_genes = np.asarray(rows, dtype=float)

    # optional gene subsampling (for the non-parametric test, which is O(n_genes^2))
    if n_genes is not None:
        gene_names = gene_names[:n_genes]
        data_samples_x_genes = data_samples_x_genes[:, :n_genes]

    # --- batches: gse label for each gsm, aligned on the counts column order ---
    gsm_to_gse = {}
    with open(metadata_file, newline="") as f:
        for record in csv.DictReader(f):
            gsm_to_gse[record["gsm"]] = record["gse"]
    missing = [s for s in sample_names if s not in gsm_to_gse]
    if missing:
        pytest.fail(f"{len(missing)} samples of the counts file have no gse in the metadata, e.g. {missing[:3]}.")
    batches = np.asarray([gsm_to_gse[s] for s in sample_names])

    # transpose: maxcombat wants genes as rows, samples as columns
    data = data_samples_x_genes.T

    return {
        "data": data,
        "batches": batches,
        "gene_names": gene_names,
        "sample_names": sample_names,
    }


@pytest.fixture(scope="session")
def tutorial_dataset() -> dict:
    """Full tutorial dataset (5900 genes x 784 samples), already transposed."""
    return _load_tutorial_dataset()


@pytest.fixture(scope="session")
def tutorial_dataset_small(tutorial_dataset: dict) -> dict:
    """Gene-subsampled dataset (40 genes) for O(n_genes^2) non-parametric tests."""
    small = dict(tutorial_dataset)
    small["data"] = tutorial_dataset["data"][:40]
    small["gene_names"] = tutorial_dataset["gene_names"][:40]
    return small


@pytest.fixture(scope="session")
def tmp_path():
    tmp = Path(gettempdir()) / "maxcombat"
    tmp.mkdir(exist_ok=True)
    return tmp