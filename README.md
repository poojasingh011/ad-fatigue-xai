# Explainable Machine Learning for Advertising Campaign Fatigue Prediction

**Project 15A --- Big Data Analytics, Goa Institute of Management**

**Team:** Aditi Grover, Pooja Singh, and Shardul Datir

This project develops an explainable machine-learning framework to
estimate whether an advertising impression will be followed by a
conversion and to investigate how conversion patterns vary with repeated
exposure to the same campaign.

The analysis uses the **Criteo Attribution Modeling for Bidding**
dataset. It combines a reproducible Python analysis pipeline, model
evaluation, SHAP explanations, user-segment and campaign-level analysis,
and an interactive Streamlit dashboard.

> **Important interpretation:** The dataset is observational. The
> results describe predictive and descriptive associations; they do not
> establish that repeated ad exposure causes conversion or fatigue.

------------------------------------------------------------------------

## Project objectives

-   Build chronological user--campaign exposure histories.
-   Create impression-time features for exposure frequency, previous
    clicks, recency, cost, campaign and anonymous context.
-   Predict conversion within a defined seven-day window after an
    impression.
-   Compare a frequency-based benchmark with Logistic Regression, Random
    Forest, XGBoost and LightGBM.
-   Select the final model using validation-period PR-AUC and report its
    performance on a held-out test period.
-   Explain model behaviour with SHAP.
-   Examine observed conversion patterns across exposure frequency,
    engagement segments and campaigns.
-   Present the measured results in an interactive dashboard.

## Dataset and methodology

The source data is the Criteo Attribution Modeling for Bidding dataset.

The verified analysis sample contains:

  Item                                            Value
  -------------------------- --------------------------
  Sampling unit                                   Users
  User sample                                        3%
  Random seed                                        42
  Impressions in sample                         493,208
  Unique users                                  184,568
  Campaigns                                         674
  User--campaign histories                      234,514
  Conversion label window                        7 days
  Duplicate rows                                      0
  Missing values               None in the sampled data

The target is impression-level: an impression is labelled positive when
it is followed by a conversion within seven days.

The data is split chronologically:

-   **Training:** days 1--14
-   **Validation:** days 15--18
-   **Test:** days 19--23
-   The later days provide the label-maturity buffer.

Features are calculated using information available at the time of the
impression. The current impression's click and post-outcome fields are
not used as predictors. Categorical frequency encodings are estimated
from the training period.

## Main findings

### Model selection and test performance

XGBoost was selected because it achieved the highest **validation PR-AUC
(0.2504)** among the evaluated machine-learning models.

On the held-out test period, the selected XGBoost model achieved:

  Metric          XGBoost test result
  ------------- ---------------------
  ROC-AUC                      0.8496
  PR-AUC                       0.2335
  F1-score                     0.3137
  Brier score                  0.0271

The frequency-based benchmark achieved a test ROC-AUC of 0.6430 and
PR-AUC of 0.0506. Random Forest had a slightly higher test PR-AUC
(0.2500), but XGBoost was retained because model selection was based on
validation results, not test-set performance.

### Exposure frequency and engagement

When user and campaign context are held fixed in the model-based
frequency simulation, predicted conversion remains approximately
**3.2%--3.4% from the first to the eleventh exposure**. The analysis
therefore finds no evidence of overall model-predicted fatigue across
that range.

Observed patterns differ by prior engagement:

-   **Previously engaged users:** observed conversion rises from 2.43%
    at the first exposure to 5.07% at exposures 6--10.
-   **Users with no prior click:** observed conversion falls from 2.01%
    at the first exposure to 1.18% at exposures 6--10.

These segment comparisons are descriptive. Differences in audience
composition and targeting may contribute to the observed patterns.

### Explainability

SHAP identifies media cost and anonymous campaign/context variables as
stronger drivers of model predictions than exposure frequency. Exposure
frequency ranks 13th among the 20 model features.

SHAP values explain how the fitted model uses features; they do not show
that changing a feature will cause a change in conversion.

### Campaign analysis

The campaign comparison identifies **108 of 674 campaigns** with
sufficient support for the specified frequency-band comparison. The
dashboard highlights campaigns with the largest observed conversion-rate
declines and increases between the lower- and higher-exposure bands.

These comparisons are potential signals for further review, not proof
that frequency caused the change.

------------------------------------------------------------------------

## Interactive Streamlit dashboard

The dashboard is implemented in `app.py`. It reads the saved model,
processed sample and analysis outputs from the `results/` folder. It
does not retrain the models when it starts.

The dashboard has five sections:

1.  **Project Overview** --- sample summary, selected-model test
    metrics, and validation/test model comparisons.
2.  **User Engagement** --- conversion rates across exposure-frequency
    bands for previously engaged and no-prior-click users.
3.  **Campaign Intelligence** --- campaign performance and potential
    frequency-related declines or increases.
4.  **Conversion Prediction** --- an interactive form that estimates
    conversion probability for an illustrative impression.
5.  **Model Explainability** --- SHAP summary and feature-importance
    information.

The dashboard is a decision-support prototype, not an automatic
campaign-control or production bidding system. Predictions from the
input form are illustrative and depend on the values entered.

### Run the dashboard locally

From the project directory, install the dependencies and start
Streamlit:

``` bash
pip install -r requirements.txt
pip install streamlit
streamlit run app.py
```

Then open the local URL printed in the terminal (usually
`http://localhost:8501`).

**Keep the `results/` folder in the same project directory as
`app.py`.** The dashboard requires the saved model and processed data
files in that folder.

------------------------------------------------------------------------

## Repository structure

``` text
ad-fatigue-xai/
├── app.py
├── criteo_fatigue_pipeline.py
├── requirements.txt
├── README.md
├── Project15A_Final_Report.pdf
├── report/
│   ├── report.tex
│   └── figures and supporting report files
└── results/
    ├── 01_data_audit.json
    ├── 02_model_comparison_validation.csv
    ├── 02_model_comparison_test.csv
    ├── 03_calibration_XGBoost.csv
    ├── 04_observed_rate_by_frequency.csv
    ├── 05_simulated_frequency_response.csv
    ├── 06_feature_importance.csv
    ├── 06_shap_summary.png
    ├── 07_selected_model.joblib
    ├── 07_processed_sample.joblib
    ├── 08–10_*_features.csv
    ├── 12_campaign_frequency_analysis.csv
    ├── 13_campaign_overall_performance.csv
    ├── 14_corrected_user_segments.csv
    ├── 15_campaign_fatigue_comparison.csv
    └── supporting charts and analysis outputs
```

The `results/` directory contains the saved outputs used by the report
and dashboard. Keep the full folder structure intact when running the
dashboard.

## Reproducing the analysis

### 1. Obtain the dataset

Download the Criteo Attribution Modeling for Bidding dataset:

-   [Criteo dataset on Hugging
    Face](https://huggingface.co/datasets/criteo/criteo-attribution-dataset)
-   [Criteo AI Lab dataset page](https://ailab.criteo.com/?p=649)

Place `criteo_attribution_dataset.tsv.gz` in the project directory, or
provide its path when running the pipeline.

The raw dataset is **not included** in this repository because it is
distributed under its own licence (CC BY-NC-SA 4.0). Review the dataset
terms before using or redistributing it.

### 2. Install the analysis dependencies

``` bash
pip install -r requirements.txt
```

### 3. Run the pipeline

From the project directory:

``` bash
python criteo_fatigue_pipeline.py \
  --data criteo_attribution_dataset.tsv.gz \
  --out results \
  --user-sample 0.03 \
  --seed 42
```

The pipeline reads the source data in chunks, creates the user-level
sample, builds the target and past-only features, fits and evaluates the
models, and writes analysis outputs to `results/`.

Running the pipeline again will regenerate files in the output
directory. The dashboard can be run separately using the saved outputs;
model training is not required just to open the dashboard.

## Limitations and responsible interpretation

-   The data is observational, not a randomized frequency-cap
    experiment. Results should not be interpreted as causal effects.
-   Ad delivery and targeting can favour users who are already more
    likely to convert. This selection effect can make observed
    conversion rise with frequency.
-   The seven-day conversion label and temporal split require careful
    handling of label maturity near split boundaries. The report
    documents this issue and identifies a purged development/test
    protocol as further validation work before treating the estimates as
    definitive.
-   The dashboard is a research prototype. Its single-impression
    prediction is illustrative and should not be used as a production
    decision or guarantee of conversion.
-   Campaign-level comparisons are shown only for campaigns meeting the
    analysis support threshold; smaller groups may have unstable rates.

## Report

The final project report is provided as `Project15A_Final_Report.pdf`.
It documents the research questions, dataset audit, feature engineering,
model evaluation, SHAP analysis, frequency and segment findings,
dashboard design, limitations and references.

## AI use declaration

The project report declares that Claude (Anthropic) was used during the
revised project versions for report restructuring and language editing,
reference suggestions and formatting, and drafting an initial version of
the pipeline script. The team reviewed and ran the code and is
responsible for the project. The report states that empirical results
were generated by running the team's code on the Criteo data, not by AI.
