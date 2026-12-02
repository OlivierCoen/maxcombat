import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl

TEXTUAL_ALLOWED_FILE_FORMATS_TO_EXTENSIONS = {".csv": ",", ".tsv": "\t"}


def parse_header(file: Path, sep: str) -> list[str]:
    """Parse the header of a file, and return it as a list of strings."""
    if file.suffix == ".gz":
        fin = gzip.open(file, "rt")  # noqa SIM115
    else:
        fin = open(file)  # noqa SIM115
    header = fin.readline().strip().split(sep)
    first_row = fin.readline().strip().split(sep)

    fin.close()

    if len(header) != len(first_row):
        raise ValueError(
            f"Header has length: {len(header)} while first row has length: {len(first_row)}. Header: {header} / first row: {first_row}",
        )
    return header


def parse_count_table(file: Path, gene_id_col: str | None) -> tuple[pl.DataFrame, str]:
    """Parse a table file into a Polars DataFrame."""
    # parsing header first
    ext = file.suffixes[-2] if file.suffix == ".gz" else file.suffix

    if ext == ".parquet":
        df = pl.read_parquet(file)
        if gene_id_col is None:
            gene_id_col = df.columns[0]

    elif ext in TEXTUAL_ALLOWED_FILE_FORMATS_TO_EXTENSIONS:
        # parsing header manually
        sep = TEXTUAL_ALLOWED_FILE_FORMATS_TO_EXTENSIONS[ext]
        header = parse_header(file, sep)
        if gene_id_col is None:
            gene_id_col = header[0]
        df = pl.read_csv(
            file,
            schema_overrides={gene_id_col: pl.String()},
            separator=sep,
            has_header=False,
            skip_rows=1,
            new_columns=header,
            null_values=["NA", "N/A", "na", "n/a"],
        )
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    return df, gene_id_col


def build_covariates(covariates_file: Path, samples: list[str]) -> np.ndarray:
    """Load a covariates CSV, align it on the counts samples and one-hot
    encode the categorical columns (first level dropped, as in the pandas
    version of reComBat). Returns a (n_samples, k) float array."""
    df = pl.read_csv(covariates_file)
    if "sample" not in df.columns:
        raise ValueError(f"{covariates_file} must contain a 'sample' column.")
    covariate_cols = [c for c in df.columns if c != "sample"]

    # Align on the counts samples, same order, missing = error.
    df = pl.DataFrame({"sample": samples}).join(df, on="sample", how="left")
    missing = df.filter(pl.any_horizontal(pl.col(c).is_null() for c in covariate_cols))[
        "sample"
    ].to_list()
    if missing:
        raise ValueError(f"Covariates are missing for samples: {missing}.")

    blocks = []
    for col in covariate_cols:
        s = df[col]
        if s.dtype == pl.String or s.dtype == pl.Categorical:
            levels = s.unique().sort().to_list()
            # one-hot with first level dropped (reference level)
            one_hot = np.column_stack(
                [(s == level).to_numpy() for level in levels[1:]]
            ).astype(float)
            blocks.append(one_hot)
        else:
            blocks.append(s.cast(pl.Float64).to_numpy().reshape(-1, 1))
    return np.hstack(blocks).astype(float) if blocks else np.zeros((len(samples), 0))


def parse_config(config_file: Path | None) -> dict | None:
    if config_file is None:
        return None
    with open(config_file) as f:
        return json.load(f)


def export(df: pl.DataFrame, output_file: Path) -> None:
    """Export a DataFrame to .csv, .tsv, or .parquet.

    CSV/TSV output can be compressed by appending .gz or .zst
    to the filename, e.g. "data.csv.gz".
    """
    compression = "uncompressed"
    extension = output_file.suffix

    if extension in (".gz", ".zst"):
        compression = "gzip" if extension == ".gz" else "zstd"
        extension = output_file.suffixes[-2]  # true extension, e.g. ".csv" in "x.csv.gz"

    if extension == ".parquet":
        if compression != "uncompressed":
            raise ValueError("Compression is only supported for .csv and .tsv.")
        df.write_parquet(output_file)

    elif extension in (".csv", ".tsv"):
        separator = "\t" if extension == ".tsv" else ","
        kwargs = dict(separator=separator, include_header=True, compression=compression) # noqa C408
        df.write_csv(output_file, **kwargs)
        
    else:
        raise ValueError(
            f"Unhandled output format: {extension}. Use .csv, .tsv, or .parquet. "
            "Compression is supported for .csv and .tsv by appending .gz or .zst."
        )