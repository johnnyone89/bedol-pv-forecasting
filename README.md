# BEDOL PV Forecasting

Reproducibility resources for **BEDOL (bounded energy dynamics with observation-conditioned latents)**, a shared selective state-space framework for 24-step-ahead multisite photovoltaic (PV) power forecasting.

## Methodological scope

BEDOL learns an input-dependent **shared selective-state transition** from historical observations across six South Korean PV sites. **Site identity is introduced downstream of the shared temporal encoder**, rather than conditioning the shared transition itself. A recurrent decoder produces a 24-step forecast. The stochastic variational latent layer is used for **uncertainty representation**; the ablation evidence does not establish an improvement in point accuracy from this layer.

The state update has a bounded invariant domain by construction. A separate analysis provides **sufficient conditions** for local contraction and perturbation control; it does **not** certify global contractivity of the fitted network. BEDOL is a finite-dimensional discrete state-transition model, **not a neural operator in the function-space sense**, and is not presented as a Mamba implementation. Claims of cross-site sharing concern the **six observed sites**, not zero-shot transfer to unseen sites.

## Reproducibility philosophy

This repository supports re-execution of the **released BEDOL core workflow** using six public site CSV files. It does **not** contain every fitted prediction, checkpoint, bootstrap draw, full common-protocol baseline implementation, or complete MCS/SPA analysis underlying the paper. Instead, it provides the data specification, fixed chronological split, validation-selected configuration, compact paper-reference metrics, and purpose-specific notebooks for BEDOL training, evaluation, selected ablations, grouped XAI, and uncertainty diagnostics.

Training budgets, seeds, hardware and library versions can affect results. No reference scores are used to fit models or select settings on the test set.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── configs/
│   ├── chronological_splits.csv
│   ├── data_dictionary.csv
│   ├── experiment_config.csv
│   └── site_manifest.csv
├── data/
│   ├── README.md
│   └── 01_..._FILLED.csv through 06_..._FILLED.csv
├── notebooks/
│   ├── 00_data_audit_and_split.ipynb
│   ├── 01_train_bedol_core.ipynb
│   ├── 02_evaluate_and_statistics.ipynb
│   ├── 03_ablation_study.ipynb
│   ├── 04_xai_and_uncertainty.ipynb
│   └── 05_supplementary_experiments.ipynb
├── reference/
│   └── paper_reference_metrics.csv
└── src/
    ├── bedol_models.py
    └── bedol_repro.py
```

## Released six-site data files

The following six CSV files are **already included** in `data/`. Keep these filenames unchanged when running the notebooks:

- `01_Busan_New_Port_FILLED.csv`
- `02_Busan_Water_Treatment_FILLED.csv`
- `03_Dangjin_Landfill_Solar_FILLED.csv`
- `04_Donghae_Solar_FILLED.csv`
- `05_Gwangyang_Port_2_FILLED.csv`
- `06_Hadong_Water_Treatment_FILLED.csv`

## Notebook workflow

### 00 — Data audit and chronological split
Checks filenames, hashes, target completeness, quality flags, and the frozen split rule. It writes only compact audit files.

### 01 — Train BEDOL core
Rebuilds leakage-safe preprocessing, trains the frozen BEDOL configuration, saves fresh checkpoints, and generates held-out predictions. `FAST` mode is provided for a quick pipeline check; `PAPER` mode uses seeds 11, 29, and 47 and the longer training budget.

### 02 — Evaluate and statistical inference
Reads the newly generated predictions, computes site-level and macro metrics, compares them with compact reference values, and runs a moving-block bootstrap sanity check.

### 03 — Ablation study
Retrains only the mechanism variants needed to test the main architectural claims: fixed transition, no site embedding, no Bayesian latent, no NLinear anchor, and no teacher forcing. It is intentionally separate because these runs are computationally expensive.

### 04 — XAI and uncertainty
Uses the freshly trained BEDOL checkpoint(s) for grouped blocked-permutation model-reliance analysis and Monte Carlo latent sampling for interval diagnostics. The variance combines dispersion across sampled means and conditional observation variance. A single scale factor is estimated on validation origins spaced six hours apart. Permutations of future calendar variables are reported separately from permutations of the history.

### 05 — [Supplementary experiments](notebooks/05_supplementary_experiments.ipynb)

Select **Run All** in Notebook 05 from the repository root or the notebooks folder. The public path runs independently of 00–04. It uses the six CSVs, two CPU threads at most, and one seed (11). Each short fit uses six epochs with ten updates per epoch and batches of 64. The output directory and a verified ZIP are written to `reproduction_outputs/05_fresh_<timestamp>`. Each run records the mode, environment, elapsed times, and checksums.

| Analysis | Scope |
| --- | --- |
| A0–A5 | State bounds, paired forecasts, volatility, hourly and weather strata, calibration curves, resource proxy and block-length sensitivity |
| M01–M03 | Exact encoder Jacobians, predictive distributions with and without weight sampling, and sensitivity to five simulated disruptions in observed history |
| M04–M05 | Matched short refits, simplified models, a volatility-gated hybrid probe, local loss-weight sensitivity, parameter counts and timing |
| M06 | Six held-out plants in turn and an all-site control. The held-out site provides its historical scale, and its embedding is the mean of the five source embeddings. |
| M07 | Point and interval latency on the machine running the notebook |

**Interpretation.** The short refits implement the limited-budget comparisons in Appendix E. They do not replace the validation-selected main experiment. For diagnostics that originally used archived models, the public path evaluates the same procedures on fresh short fits. The fresh path uses a refitted AdaptiveDecoder and a 24-hour persistence baseline. The hybrid is an illustrative comparator. Input perturbations measure forecast sensitivity and cannot establish equipment reliability.

An optional path is available to users who already have the original local review ZIP. Set `BEDOL_REVIEW_ARCHIVE` to that trusted file before launching the kernel. This path validates archived forecasts, includes the archived BiGRU comparison, and uses the stored three-seed checkpoints and calibration factor where applicable. It still refits M04–M06. Its outputs are marked `05_archive_`. Neither the archive nor the original checkpoints are distributed here.

### Compatibility with earlier checkouts

The updated core shares the input-only state transition and stochastic weight projection with Notebook 05. **Rerun 01 before 02 or 04** if you used an earlier checkout. The old weights have a different layout. In training, a target can enter the decoder only after its own forecast has been made. The bootstrap samples paired origin losses within each site without wrapping the end of the series to the beginning.

Run `python -m unittest discover -s tests` from the project root to check the target windows, scale, decoder timing and paired bootstrap without fitting a full model.

## Validation-locked protocol

- Historical lookback: **168 h**
- Forecast horizon: **24 h**
- Last complete year: **test**
- Preceding complete year: **validation**
- Earlier period: **training**
- Training / validation / test origin strides: **6 / 12 / 6 h**
- Canonical encoder: **SelectiveSSM**
- Final paper seeds: **11, 29, 47**
- Architecture and hyperparameters are selected using validation data only. The held-out test year is not used for model selection.

Each origin is indexed by the first target hour. All 24 targets must remain inside their split and satisfy its eligibility flag. Training uses `recommended_for_training_filled=1` and validation and testing use `recommended_for_evaluation=1`. The 99.5th percentile of all filled training values defines the site scale before masking. The public data yield **8,565** eligible test origins. The validation stride for model selection is 12 hours and that for interval calibration is 6 hours. See `data/README.md` and `configs/data_dictionary.csv`.

## Running the reproduction

```bash
pip install -r requirements.txt
jupyter lab
```

Use 00 for the data audit. Run 01 before 02 and 04. Both 03 and 05 can be run independently. In 01, `FAST` checks the pipeline at posterior-mean weights and `PAPER` uses 50 weight draws per seed for test forecasts. Training to the longer budget may take substantial time on a CPU.

## Reference values

`reference/paper_reference_metrics.csv` contains only a small set of paper-level reference values for sanity checking. It is not a cache of the full results. Newly generated predictions and analyses are written locally under `reproduction_outputs/`.

## Citation

For use of this repository's data and code, cite this repository using the **Cite this repository** option (generated from `CITATION.cff`). The associated manuscript is *BEDOL: Bounded Energy Dynamics with Observation-Conditioned Latents for 24-Step-Ahead Multisite Solar Power Forecasting* (Jihoon Moon and Seungmin Rho); its journal citation and DOI should be added only after publication.

Repository: https://github.com/johnnyone89/bedol-pv-forecasting

## Licensing and reuse

No software or dataset license is currently declared in this repository. Public availability should not be interpreted as permission for unrestricted reuse or redistribution. Verify the rights to the six source datasets before adding a license.
