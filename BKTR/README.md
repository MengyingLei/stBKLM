# Bayesian kernelized tensor regression (BKTR)

BKTR estimates a coefficient for each covariate, location, and time. In the Montréal BIXI example, the response is daily bike departures at a station. The model estimates how their association with weather and station capacity varies across the network and over time. [Journal article](https://doi.org/10.1214/24-BA1428).

## Run the Montréal BIXI example

From the repository root, install the Python example dependencies and run the script. The light version of the BIXI dataset ships with `pyBKTR` and covers 25 stations and 50 days.

```bash
python -m pip install -r BKTR/requirements.txt
python BKTR/bixi_example.py
```

The example uses a rank-two decomposition, 20 burn-in iterations and 30 retained draws. It prints the sampler summary and the posterior distribution summary for the temperature coefficient at one station on one day. The BIXI loader scales both departures and covariates. The reported coefficients are on these normalized scales, and the summary's MAE and RMSE are in-sample errors. [Example script](bixi_example.py) · [Python package](https://github.com/julien-hec/pyBKTR).

The R implementation and its BIXI example are available on CRAN. [R package and vignette](https://cran.r-project.org/package=BKTR).

## Citation

Mengying Lei, Aurélie Labbe, and Lijun Sun (2025). *Scalable Spatiotemporally Varying Coefficient Modeling with Bayesian Kernelized Tensor Regression*. Bayesian Analysis, 20(3), 919–947. [Journal article](https://doi.org/10.1214/24-BA1428) · [Local PDF of the advance publication](https://mengyinglei.github.io/papers/BKTR.pdf) · [BibTeX](../README.md#bktr-bayesian-kernelized-tensor-regression).
