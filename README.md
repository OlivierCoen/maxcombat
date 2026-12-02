# maxcombat

| | |
| --- | --- |
| Testing | [![CI - Test](https://github.com/OlivierCoen/maxcombat/actions/workflows/ci.yml/badge.svg)](https://github.com/OlivierCoen/maxcombat/actions/workflows/ci.yml)
| Package | [![PyPI Latest Release](https://img.shields.io/pypi/v/maxcombat.svg)](https://pypi.org/project/maxcombat/) [![Conda Latest Release](https://anaconda.org/bioconda/maxcombat/badges/version.svg)](https://anaconda.org/bioconda/maxcombat/) [![PythonVersion](https://img.shields.io/pypi/pyversions/maxcombat)](https://pypi.org/project/maxcombat/)


Scalable batch-effect correction based on [reComBat](https://github.com/BorgwardtLab/reComBat) (Michael F. Adamer, BSD-3-Clause).

This package is meant as a drop-in replacement for `reComBat`, whenever users need a high level of scalability.

## Citation

If you use `maxcombat` for your analysis, please cite [the original reComBat paper](https://academic.oup.com/bioinformaticsadvances/article/2/1/vbac071/6728137?login=false).

## Features

- NumPy-only: no pandas dependency, arrays in, arrays out
- Genes as rows, samples as columns (the usual omics convention, unlike reComBat)
- All reComBat features: parametric and non-parametric empirical Bayes,
- linear / ridge / lasso / elastic net (default) standardization, covariates of desired (X) and unwanted (C) variation, reference batch, mean-only adjustment
- Automatic removal of orphan samples (samples alone in their batch)
- Optional clipping of negative output values (safety net for count data)
- Sensible default parallelism: min(8, number of CPUs) jobs


## Installation

```bash
pip install maxcombat
# or
conda install -c bioconda maxcombat
```

## Usage

### From Python


```python
from maxcombat import MaxCombat

data = ...      # (n_genes, n_samples) array
batches = ...   # (n_samples,) array of batch labels

model = MaxCombat() # default model: elastic_net
corrected = model.fit_transform(data, batches)
```

Optional: with covariates and a reference batch:
```python
preserved_covariates = ...  # (n_samples, k) covariates to be considered during batch effect correction: the biological signal that must be preserved
dropped_covariates = ...  # (n_samples, k) covariates to be ignored during batch effect correction (batch-related confounders)

model = MaxCombat(model="elastic_net", reference_batch="batch_1")
corrected = model.fit_transform(data, batches, preserved_covariates, dropped_covariates)
```

Categorical covariates must be one-hot encoded beforehand
(e.g. sklearn.preprocessing.OneHotEncoder(drop="first")); numerical
covariates are passed as is.

Non-parametric empirical Bayes (leave-one-out, more expensive):
```python
model = MaxCombat(parametric=False, model="linear", n_jobs=8)
```

### From the command line


```bash
maxcombat \
    --counts counts.parquet \
    --design design.csv \
    --out <path/to/output.file>
```

#### Mandatory arguments:

`--counts`: file in `parquet`, or `csv` / `tsv` (possibly gzipped) formats. The format is automatically detected. Genes must be provided as rows, samples as columns.

`--design`: CSV with sample and batch columns.

`--out`: path to output file; the format is parsed from the output file extension. Supported extensions: `.parquet`, `.csv`, `.tsv`.

#### Optional arguments:

`--model` (optional): sklearn model to use. Choose between: `linear`, `ridge`, `lasso`, `elastic_net`. Default: `elastic_net`.

`--no-parametric` (optional): switch to the non-parametric empirical Bayes optimization (default: false, ie. use the parametric mode)

`--gene-id-col` (optional): name of the column containing gene IDs (default: first column)

`--conv-criterion` (optional): Relative convergence criterion (default 1e-4)

`--max-iter` (optional): Maximum number of iterations (default 1000)

`--mean-only` (optional): Adjust the mean only, no scaling

`--x-covariates` / `--c-covariates` (optional): CSVs with a sample column plus covariate columns; categorical columns are one-hot encoded automatically (first level dropped).

`--reference-batch` (optional): batch label left unadjusted.

`--no-optimize-params` (optional): skip the empirical Bayes optimization.

`--cpus` : parallelism for the numerical backends / joblib (controls the `n_jobs` argument in `MaxCombat`)

`--clip-negative-values` (optional): clip negative values to 0 after correction (useful for specific downstream analyses requiring only positive values)

`--out-f32` (optional): convert corrected data to float32 before export

## License

MIT (see [LICENSE](LICENSE)). This package incorporates code from reComBat (BSD-3-Clause), see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
