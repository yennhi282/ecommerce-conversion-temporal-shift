# Predicting E-commerce Conversion Under Temporal Shift

**Independent applied statistics working paper: feature availability, discrimination, calibration and held-out month evaluation.**

[Live research dashboard](https://yennhi282.github.io/ecommerce-conversion-temporal-shift/) (after GitHub Pages deployment) · [Working paper](docs/research_report.pdf)

## Research question
How much predictive information is available when session behavior and context are the only predictors, and how does performance change when page-level analytics are included? This independent study is **not** the group's VaR research, and no group data, manuscript, results or code are included.

Data: Sakar & Kastro (2018), **Online Shoppers Purchasing Intention Dataset**, UCI Machine Learning Repository, [DOI 10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). CC BY 4.0. See [attribution and provenance](data/README.md). The source CSV is redistributed unchanged with attribution; the original authors are not responsible for this analysis.

## Design

- 12,330 sessions; 1,908 converted. No missing values; 125 duplicated complete vectors retained as potentially distinct sessions.
- Fit on February–July (6,175), select model and threshold on August–September (881), evaluate October–December (5,274). Month labels approximate temporal groups; precise timestamps are absent.
- Three feature sets: behavior/context, add BounceRates and ExitRates, and add PageValues.
- Three predictors: logistic regression, random forest, histogram gradient boosting. Constant training prevalence is the descriptive baseline.
- Validation-only selection within conservative features: random forest. Report discrimination (ROC AUC, average precision), Brier/log loss, calibration, F1, ranking capture, month-level metrics and paired bootstrap intervals.
- PageValues and other page-level metrics have uncertain pre-purchase availability: this is a sensitivity study, **not a demonstrated early-session deployment model**.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/study.py --input data/online_shoppers_intention.csv --out results
python src/render_dashboard.py
python -m pip install reportlab pillow
python src/make_report.py
```

Open `docs/index.html` locally for the dashboard. Aggregate result files are included in `results/`; the script also regenerates row-level test predictions locally. Seven numerical/data/pipeline tests passed in the recorded environment. The report and charts use the exact computed results; the source dataset consists of historical anonymized session feature vectors, not YENELUNE's customer data.

## Key findings

The validation-selected random forest using behavior/context achieves held-out AP 0.3046, ROC AUC 0.6705, Brier 0.1600. Using all analytics improves AP to 0.6685; this added information is not necessarily available before conversion. The paired within-month bootstrap interval for AP difference (full minus conservative) is approximately [0.3355, 0.3875]. The simple logistic model has higher observed AP than the validation-selected forest using the conservative features on the specific holdout, but is not reselected after testing.

The capacity-constrained ranking is descriptive: lift relative to observed prevalence is not causal uplift, and the data do not contain marketing interventions or costs. No clinical, financial, or commercial decision is recommended from the demo.

## Attribution and status

Independent student research draft prepared with AI assistance. Not a peer-reviewed publication or a claim of global novelty. Verify methods and interpretation before academic submission; follow the university's AI-use and authorship policy. Original source citation: Sakar et al. (2019), *Real-time prediction of online shoppers’ purchasing intention using multilayer perceptron and LSTM recurrent neural networks*, Neural Computing and Applications 31, 6893–6908.
