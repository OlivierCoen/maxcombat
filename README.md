# maxcombat

[![PyPI Latest Release](https://img.shields.io/pypi/v/maxcombat.svg)](https://pypi.org/project/maxcombat/) [![Conda Latest Release](https://anaconda.org/bioconda/maxcombat/badges/version.svg)](https://anaconda.org/bioconda/maxcombat/) [![PythonVersion](https://img.shields.io/pypi/pyversions/maxcombat)](https://pypi.org/project/maxcombat/) [![CI - Test](https://github.com/OlivierCoen/maxcombat/actions/workflows/ci.yml/badge.svg)](https://github.com/OlivierCoen/maxcombat/actions/workflows/ci.yml)


Scalable batch-effect correction based on [reComBat](https://github.com/BorgwardtLab/reComBat) (Michael F. Adamer, BSD-3-Clause).

This package is intended as a replacement for `reComBat`, whenever users require a high level of scalability.

It was originally developed for [nf-core/stableexpression](https://nf-co.re/stableexpression/) to correct batch effect among a potentially very large number of expression datasets.

## Citation

If you use `maxcombat` for your analysis, please cite [the original reComBat paper](https://academic.oup.com/bioinformaticsadvances/article/2/1/vbac071/6728137?login=false).


## Installation

```bash
conda install -c bioconda maxcombat
# or
uv add maxcombat
# or
pip install maxcombat
```

## Usage

### From the command line

#### Basic usage

```bash
maxcombat \
    --counts counts.parquet \
    --design design.csv \
    --out corrected_counts.parquet
```

The count dataframe should have the following structure:

```csv
gene_id,sample_A,sample_B,sample_C
gene_1,1,2,3
gene_2,1,2,3
```

The design should look like:

```csv title=design.csv
sample,batch
sample_A,batch_1
sample_B,batch_1
sample_C,batch_1
sample_D,batch_2
sample_E,batch_2
```

> [!NOTE]
> Prior to running `maxcombat`:
> - the design dataframe is filtered to keep only samples that are present in the count dataframe
> - the design dataframe may contain other columns, but only the `sample` and `batch` columns will be parsed
> - batches containing only one sample are removed from the analysis

#### Add preserved and dropped covariates

```bash
maxcombat \
    --counts counts.csv \
    --design design.csv \
    --out corrected_counts.csv \
    --preserved-covariates preserved_covariate.csv \
    --dropped-covariates dropped_covariate.csv
```

Example of preserved (desired) covariates file:

```csv title=preserved_covariate.csv
sample,condition,age
sample_A,treated,34
sample_B,treated,52
sample_C,control,41
sample_D,control,29
sample_E,control,63
```

Example of unwanted (dropped) covariates file:

```csv title=dropped_covariate.csv
sample,rin
sample_A,8.1
sample_B,7.4
sample_C,9.0
sample_D,8.8
sample_E,6.9
```

> [!NOTE]
> - only sample and the covariate columns may be present (every extra column silently becomes a covariate)
> - sample names must match those in the counts / design files exactly.


#### Mandatory arguments:

`--counts`: file in `parquet`, or `csv` / `tsv` (possibly gzipped) formats. The format is automatically detected. Genes must be provided as rows, samples as columns.

`--design`: CSV with sample and batch columns.

`--out`: path to output file; the format is parsed from the output file extension. Supported extensions: `.parquet`, `.csv`, `.tsv`.

#### Optional arguments:

`--model`: sklearn model to use. Choose between: `linear`, `ridge`, `lasso`, `elastic_net`. Default: `elastic_net`.

`--no-parametric`: switch to the non-parametric empirical Bayes optimization (default: false, ie. use the parametric mode).

`--gene-id-col`: name of the column containing gene IDs (default: first column).

`--conv-criterion`: Relative convergence criterion (default 1e-4).

`--max-iter`: Maximum number of iterations (default 1000).

`--mean-only`: Adjust the mean only, no scaling.

`--preserved-covariates` / `--dropped-covariates`: CSVs with a sample column plus covariate columns; categorical columns are one-hot encoded automatically (first level dropped).

`--reference-batch`: batch label left unadjusted.

`--no-optimize-params`: skip the empirical Bayes optimization.

`--cpus`: parallelism for the numerical backends / joblib (controls the `n_jobs` argument in `MaxCombat`)

`--clip-negative-values`: clip negative values to 0 after correction (useful for specific downstream analyses requiring only positive values)

`--out-float32`: convert corrected data to float32 before export (useful for very large datasets)

`--out-ndigits`: round corrected data to `n` decimal digits before export (useful for very large datasets)


### Import as a Python package

```python
from maxcombat import MaxCombat

data = ...      # (n_genes, n_samples) array
batches = ...   # (n_samples,) array of batch labels

model = MaxCombat() # default model: elastic_net
model.fit(data,batches)
model.transform(data,batches)
```

or:
    
```python
corrected = model.fit_transform(data, batches)
```

Optional: with covariates and / or a reference batch:
```python
preserved_covariates = ...  # (n_samples, k) covariates to be considered during batch effect correction: the biological signal that must be preserved
dropped_covariates = ...  # (n_samples, k) covariates to be ignored during batch effect correction (batch-related confounders)

model = MaxCombat(model="elastic_net", reference_batch="batch_1")
corrected = model.fit_transform(data, batches, preserved_covariates, dropped_covariates)
```

> [!NOTE]
> Categorical covariates must be one-hot encoded beforehand (e.g. sklearn.preprocessing.OneHotEncoder(drop="first")); numerical covariates are passed as is.

Non-parametric empirical Bayes (leave-one-out, more expensive):
```python
model = MaxCombat(parametric=False, model="linear", n_jobs=8)
```

## Feature improvement over `reComBat`

- NumPy-only: no pandas dependency, arrays in, arrays out in the `MaxCombat` class. Polars is used to parse and export dataframes when using the CLI.
- Genes as rows, samples as columns (the usual omics convention, unlike reComBat)
- Automatic removal of orphan samples (samples alone in their batch)
- Optional clipping of negative output values (safety net for count data)
- [CLI]: Automatic detection of input and output file extension (`parquet` / `csv` / `tsv`)
- [CLI]: Possibility to export data in `float32` and / or to reduce the number of decimal digits, to reduce to memory footprint when dealing with a very large dataset

## License

MIT (see [LICENSE](LICENSE)). This package incorporates code from reComBat (BSD-3-Clause), see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
