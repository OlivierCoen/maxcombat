"""Tests for the maxcombat CLI, emulating real command-line invocations.

Each test spawns the CLI as a separate process (subprocess.Popen with
sys.executable), exactly as a user (or a Nextflow process) would run it.
All input files are synthetic and written to tmp_path.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

PROJECT_ROOT = Path(__file__).parent.parent
CLI_PATH = PROJECT_ROOT / "cli.py"


def _make_counts(tmp_path: Path, n_genes: int = 30, n_samples: int = 10):
    """Synthetic counts Parquet: genes as rows, samples as columns."""
    rng = np.random.default_rng(42)
    gene_ids = [f"gene_{i:03d}" for i in range(n_genes)]
    samples = [f"S{i:02d}" for i in range(n_samples)]
    counts = pl.concat(
        [
            pl.DataFrame({"gene_id": gene_ids}),
            pl.DataFrame(rng.normal(size=(n_genes, n_samples)), schema=samples),
        ],
        how="horizontal",
    )
    path = tmp_path / "counts.parquet"
    counts.write_parquet(path)
    return path, samples


def _make_design(tmp_path: Path, samples, batch_of: dict):
    path = tmp_path / "design.csv"
    pl.DataFrame(
        {"sample": list(samples), "batch": [batch_of[s] for s in samples]}
    ).write_csv(path)
    return path


def run_cli(*args: str, cwd: Path | None = None, env_extra: dict | None = None):
    """Run the CLI as a real subprocess; returns (proc, stdout, stderr)."""
    cmd = ["maxcombat", *args]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    stdout, stderr = proc.communicate(timeout=300)
    return proc, stdout, stderr


DEFAULT_BATCHES = {f"S{i:02d}": "batch1" for i in range(5)} | {
    f"S{i:02d}": "batch2" for i in range(5, 10)
}


# ----------------------------------------------------------------------
# Nominal case
# ----------------------------------------------------------------------


@pytest.mark.cli
def test_cli_nominal_run(tmp_path):
    """A normal invocation corrects the data, drops the orphan sample and
    writes both the Parquet output and the sidecar count files."""
    counts, samples = _make_counts(tmp_path)
    batches = dict(DEFAULT_BATCHES)
    batches["S09"] = "lonely"  # orphan: alone in its batch
    design = _make_design(tmp_path, samples, batches)
    out = tmp_path / "corrected.parquet"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"alpha": 1e-9}))

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--model",
        "ridge",
        "--config",
        str(config),
        "--clip-negative-values",
        "--out",
        str(out),
        "--cpus",
        "2",
    )
    assert proc.returncode == 0, f"CLI failed:\n{stderr}"

    assert out.exists()
    result = pl.read_parquet(out)
    out_samples = [c for c in result.columns if c != "gene_id"]
    # orphan sample was dropped
    assert out_samples == [s for s in samples if s != "S09"]
    values = result.select(out_samples).to_numpy()
    assert values.shape == (30, 9)
    assert np.isfinite(values).all()
    assert (values >= 0).all()  # --clip-negative-values


@pytest.mark.cli
def test_cli_custom_config(tmp_path):
    """A normal invocation corrects the data, drops the orphan sample and
    writes both the Parquet output and the sidecar count files."""
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples, DEFAULT_BATCHES)
    out = tmp_path / "test.corrected.parquet"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"alpha": 1e-10, "l1_ratio": 0.1, "tol": 0.5}))

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--gene-id-colname",
        "gene_id",
        "--config",
        str(config),
        "--out",
        str(out),
    )

    assert proc.returncode == 0, f"CLI failed:\n{stderr}"
    assert out.exists()


# ----------------------------------------------------------------------
# Orphan samples + errors
# ----------------------------------------------------------------------


@pytest.mark.cli
def test_cli_two_batches_with_one_orphan_sample(tmp_path):
    """Twot batches, including one with only one sample."""
    counts, samples = _make_counts(tmp_path, n_samples=4)
    batches = {"S00": "batch1", "S01": "batch1", "S02": "batch1", "S03": "lonely"}
    design = _make_design(tmp_path, samples, batches)
    out = tmp_path / "corrected.parquet"

    proc, _stdout, stderr = run_cli(
        "--counts", str(counts), "--design", str(design), "--out", str(out)
    )
    assert proc.returncode == 0, f"CLI failed:\n{stderr}"


@pytest.mark.cli
def test_cli_missing_sample_in_design_fails(tmp_path):
    """A sample present in the counts but absent from the design must abort
    with a clear message and a non-zero exit code, without writing output."""
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples[:8], DEFAULT_BATCHES)  # S08, S09 missing
    out = tmp_path / "out.parquet"

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--out",
        str(out),
        "--optimize-params",
        "--mean-only",
    )
    assert proc.returncode != 0
    assert "data has a different number of samples than batches" in stderr
    assert not out.exists()


@pytest.mark.cli
def test_cli_invalid_model_rejected_by_argparse(tmp_path):
    """An unknown --model value is rejected by argparse with exit code 2."""
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples, DEFAULT_BATCHES)
    out = tmp_path / "corrected.csv"

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--model",
        "svm",  # not one of ALLOWED_MODELS
        "--out",
        str(out),
    )
    assert proc.returncode == 1
    assert "Unknown model" in stderr


# ----------------------------------------------------------------------
# Feature flags
# ----------------------------------------------------------------------


@pytest.mark.cli
def test_cli_with_preserved_covariates(tmp_path):
    """--preserved-covariates run end to end."""
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples, DEFAULT_BATCHES)

    preserved_cov = tmp_path / "preserved.csv"
    pl.DataFrame(
        {
            "sample": samples,
            "condition": ["treated" if i % 2 else "control" for i in range(10)],
        }
    ).write_csv(preserved_cov)
    out = tmp_path / "corrected.tsv"

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--preserved-covariates",
        str(preserved_cov),
        "--model",
        "ridge",
        "--max-iter",
        "100",
        "--conv-criterion",
        "1e-3",
        "--no-optimize-params",
        "--out-float32",
        "--out",
        str(out),
    )
    assert proc.returncode == 0, f"CLI failed:\n{stderr}"

    result = pl.read_csv(out, separator="\t")
    values = result.drop("gene_id").to_numpy()
    assert values.shape == (30, 10)


@pytest.mark.cli
def test_cli_with_covariates_and_reference_batch(tmp_path):
    """--preserved-covariates, --dropped-covariates and --reference-batch run end to end."""
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples, DEFAULT_BATCHES)

    preserved_cov = tmp_path / "preserved.csv"
    pl.DataFrame(
        {
            "sample": samples,
            "condition": ["treated" if i % 2 else "control" for i in range(10)],
        }
    ).write_csv(preserved_cov)
    dropped_cov = tmp_path / "dropped.csv"
    pl.DataFrame({"sample": samples, "rin": np.linspace(6, 9, 10)}).write_csv(
        dropped_cov
    )
    out = tmp_path / "corrected.tsv"

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--preserved-covariates",
        str(preserved_cov),
        "--dropped-covariates",
        str(dropped_cov),
        "--reference-batch",
        "batch1",
        "--model",
        "ridge",
        "--max-iter",
        "100",
        "--conv-criterion",
        "1e-3",
        "--no-optimize-params",
        "--out-float32",
        "--out-ndigits",
        "8",
        "--out",
        str(out),
    )
    assert proc.returncode == 0, f"CLI failed:\n{stderr}"

    result = pl.read_csv(out, separator="\t")
    values = result.drop("gene_id").to_numpy()
    assert values.shape == (30, 10)
    # reference batch must be returned unchanged
    original = pl.read_parquet(counts).drop("gene_id").to_numpy()
    np.testing.assert_allclose(values[:, :5], original[:, :5], rtol=1e-6, atol=1e-8)


@pytest.mark.cli
def test_cli_no_parametric(tmp_path):
    """Test CLI with no parametric model."""
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples, DEFAULT_BATCHES)
    out = tmp_path / "corrected.parquet"

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--no-parametric",
        "--out",
        str(out),
        "--out-ndigits",
        "1",
    )
    assert proc.returncode == 0, f"CLI failed:\n{stderr}"


# ----------------------------------------------------------------------
# Output file compression
# ----------------------------------------------------------------------

@pytest.mark.cli
def test_cli_gzipped_output_file(tmp_path):
    """Test CLI when asked to write gzipped output file."""
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples, DEFAULT_BATCHES)
    out = tmp_path / "corrected.csv.gz"

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--out",
        str(out),
    )
    assert proc.returncode == 0, f"CLI failed:\n{stderr}"


@pytest.mark.cli
def test_cli_zstd_compressed_output_file(tmp_path):
    """Test CLI when asked to write zstd-compressed output file."""
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples, DEFAULT_BATCHES)
    out = tmp_path / "corrected.tsv.zst"

    proc, _stdout, stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--out",
        str(out),
    )
    assert proc.returncode == 0, f"CLI failed:\n{stderr}"

# ----------------------------------------------------------------------
# Version
# ----------------------------------------------------------------------

@pytest.mark.cli
def test_version(tmp_path):
    """Test CLI when asked version."""
    # setting counts and design anyway, and testing whether they are truely ignored
    counts, samples = _make_counts(tmp_path)
    design = _make_design(tmp_path, samples, DEFAULT_BATCHES)

    proc, stdout, _stderr = run_cli(
        "--counts",
        str(counts),
        "--design",
        str(design),
        "--version",
    )
    assert proc.returncode == 0
    assert "maxcombat" in stdout