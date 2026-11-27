#!/usr/bin/env python3
# Written by Olivier Coen. Released under the MIT license.

"""cli.py: thin command-line interface around maxcombat."""

from __future__ import annotations

import argparse
import logging
import os
from multiprocessing import cpu_count
from pathlib import Path

# ------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------

DEFAULT_NJOBS = 8

# --------------------------------------------------------------
# PARSE ARGUMENTS
# --------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="maxcombat: scalable batch-effect correction largely based on reComBat")
    parser.add_argument(
        "--counts", type=Path, dest="count_file", required=True,
        help="Parquet gathering all count data (genes as rows, samples as columns)"
    )
    parser.add_argument(
        "--design", type=Path, dest="design_file", required=True,
        help="CSV design file with 'sample' and 'batch' columns"
    )
    parser.add_argument(
        "--gene-id-colname", type=str, dest="gene_id_col",
        help="Name of the gene ID column in the counts file",
    )
    parser.add_argument(
        "--model", help="Regression model used to standardize the data"
    )
    parser.add_argument(
        "--parametric", action=argparse.BooleanOptionalAction, default=True,
        help="Parametric (default) or --no-parametric empirical Bayes optimization"
    )
    parser.add_argument(
        "--config", type=Path, dest="config_file",
        help="JSON file with keyword arguments for the scikit-learn regressor"
    )
    parser.add_argument(
        "--conv-criterion", dest="conv_criterion", type=float,
        help="Relative convergence criterion (default 1e-4)"
    )
    parser.add_argument(
        "--max-iter", dest="max_iter", type=int,
        help="Maximum number of iterations (default 1000)"
    )
    parser.add_argument(
        "--mean-only", dest="mean_only", action="store_true",
        help="Adjust the mean only, no scaling"
    )
    parser.add_argument(
        "--clip-negative-values", dest="clip_negative_values", action="store_true",
        help="Clip negative output values to 0"
    )
    parser.add_argument(
        "--reference-batch", dest="reference_batch", default=None,
        help="Batch label left unadjusted. Defaults to None (all batches adjusted)",
    )
    parser.add_argument(
        "--optimize-params", dest="optimize_params",
        action=argparse.BooleanOptionalAction, default=True,
        help="Perform empirical Bayes optimization (default). Use --no-optimize-params to skip it",
    )
    parser.add_argument(
        "--x-covariates", dest="x_covariates_file", type=Path, default=None,
        help="CSV with a 'sample' column plus covariates of desired variation (e.g. condition). Categorical columns are one-hot encoded (first level dropped)",
    )
    parser.add_argument(
        "--c-covariates", dest="c_covariates_file", type=Path, default=None,
        help="CSV with a 'sample' column plus covariates of unwanted variation (e.g. RIN, sex). Categorical columns are one-hot encoded (first level dropped)",
    )
    parser.add_argument(
        "--out-f32", dest="cast_output_to_float32",
        help="Cast corrected data to float32 before export to save memory",
    )
    parser.add_argument(
        "--out", type=Path, dest="outfile", required=True, 
        help="Output Parquet file"
    )
    parser.add_argument(
        "--cpus", type=int, 
        help="Number of threads for numpy/polars. Defaults to min(8, <number of available cores>"
    )
    return parser.parse_args()


# --------------------------------------------------------------
# OTHER IMPORTS + LIMITATION OF THREADS USED BY NUMPY / POLARS
# --------------------------------------------------------------

args = parse_args()

# Limit thread usage; must be set before importing numpy-heavy libs.
n_cpus = args.cpus or min(DEFAULT_NJOBS, cpu_count())
os.environ.update({
    "OMP_NUM_THREADS": str(n_cpus),
    "OPENBLAS_NUM_THREADS": str(n_cpus),
    "MKL_NUM_THREADS": str(n_cpus),
    "NUMEXPR_NUM_THREADS": str(n_cpus),
    "POLARS_MAX_THREADS": str(n_cpus),
})

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from maxcombat.core import ReComBat # noqa: E402
from maxcombat.utils import parse_table, build_covariates, parse_config, export


# --------------------------------------------------------------
# MAIN
# --------------------------------------------------------------

def main() -> None:
    

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    logger = logging.getLogger("maxcombat-cli")

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # READ AND ALIGN
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    logger.info(f"Parsing counts from {args.count_file}")
    counts, gene_id_col = parse_table(args.count_file, args.gene_id_col)
    logger.info(f"Getting design from {args.design_file}")
    design = pl.read_csv(args.design_file)

    samples = [c for c in counts.columns if c != gene_id_col]
    gene_ids = counts.select(gene_id_col)
    counts = counts.drop(gene_id_col)

    # taking only the subpart of the design that corresponds to the count data
    design = design.filter(pl.col('sample').is_in(samples))      
    
    data = counts.to_numpy()          # (n_genes, n_samples)
    batches = design["batch"].to_numpy()

    # parsing covariates if provided
    x_covariates = build_covariates(args.x_covariates_file, samples) if args.x_covariates_file else None
    c_covariates = build_covariates(args.c_covariates_file, samples) if args.c_covariates_file else None

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # BATCH CORRECTION
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

    if np.unique(batches).size == 1:
        logger.info("Only one batch found. Skipping batch correction.")
        corrected = data
        
    else:
        model = ReComBat(
            parametric=args.parametric, # False if --no-parametric is provided
            model=args.model,
            config=parse_config(args.config_file),
            conv_criterion=args.conv_criterion,
            max_iter=args.max_iter,
            mean_only=args.mean_only,
            optimize_params=args.optimize_params,
            reference_batch=args.reference_batch,
            clip_negative_values=args.clip_negative_values,
            n_jobs=n_cpus
        )
        
        corrected = model.fit_transform(
            data, 
            batches, 
            X=x_covariates,
            C=c_covariates,
            sample_names=samples
        )  # (n_genes, n_samples)

        # update new samples, removing orphans that were dropped
        samples = [s for s, k in zip(samples, model.keep_mask_) if k]
        assert corrected.shape[1] == len(samples)
        
        # post-processing (clipping negative values if needed)
        corrected = model.post_process(corrected)

    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    # POSTPROCESSING AND EXPORT
    # ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    
    out_df = pl.DataFrame(corrected, schema=samples)
    if args.cast_output_to_float32:
        out_df = out_df.select(pl.all().cast(pl.Float32))
    
    out_df = pl.concat([gene_ids, out_df], how="horizontal")

    logger.info(f"Exporting corrected counts to {args.outfile}")
    export(out_df, args.outfile)
    
    logger.info("Done")



if __name__ == "__main__":
    main()
