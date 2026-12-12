# Healthcare Cost & Utilization Analytics

Four analyses a health plan's analytics team runs every year, each answering one business question with SQL,
statistics and a clear recommendation:

| # | Question | Method | Notebook |
|---|----------|--------|----------|
| 1 | Where does the money go? | Lorenz curve, Gini, top-N% cost share, high-cost member profile | [01_cost_concentration](notebooks/01_cost_concentration.ipynb) |
| 2 | What drives cost per member? | Gamma GLM (log link), cost multipliers with 95% CIs | [02_cost_drivers](notebooks/02_cost_drivers.ipynb) |
| 3 | Who gets readmitted, and does follow-up help? | CMS-style 30-day readmission flags, logistic regression, scenario estimate | [03_readmissions](notebooks/03_readmissions.ipynb) |
| 4 | Which providers over-bill top-level visits? | Robust z-score within specialty, funnel plot with control limits | [04_provider_coding_outliers](notebooks/04_provider_coding_outliers.ipynb) |

> **About the data.** Everything here runs on **synthetic** data from `src/cost_analytics/data.py` (20,000
> members, 400 providers, ~39k office visits, ~1.3k inpatient stays, one year). No real patient data is used. The
> generator has known effects built in, such as true cost multipliers and six planted upcoding providers, so each
> method can be checked against an answer key as well as producing a finding.

## Findings

All numbers below come from the committed notebook outputs and are reproduced by `pytest` in CI.

### 1 · Spending is highly concentrated

![Lorenz curve](reports/figures/lorenz.png)

- The **top 5% of members account for 36.6% of allowed cost**, and the top 1% for 20.6%. Gini = 0.59.
- Average cost goes from **$2,448** for members with no chronic conditions to **$23,198** for members with four or more.
- Compared with everyone else, the top 5% have about 3.4× as many chronic conditions, are 10× as likely to have heart
  failure, and are much more likely to have had an inpatient stay (14% vs 5%).

**So what:** a care-management program aimed at the top few percent reaches over a third of spend with a small,
identifiable caseload.

### 2 · Heart failure, kidney disease and COPD drive cost

![Cost drivers](reports/figures/cost_drivers.png)

| Driver | Cost multiplier | 95% CI |
|---|---|---|
| Heart failure | 2.63× | 2.02 – 3.43 |
| Kidney disease | 2.14× | 1.78 – 2.57 |
| COPD | 1.96× | 1.63 – 2.36 |
| Diabetes | 1.56× | 1.38 – 1.77 |
| Age 65+ (Medicare Advantage) | 1.55× | 1.37 – 1.75 |

- Model check: all six condition multipliers land inside their 95% CI of the generator's true values, with errors of
  1–6%.
- Modelling note: in this book every Medicare Advantage member is 65+ and vice versa, so plan and age are modelled as
  one segment rather than as two collinear terms.

### 3 · Readmissions: heart failure is the big risk; follow-up looks protective

![Readmission rates](reports/figures/readmission_rates.png)

- 1,176 index stays, **30-day readmission rate 10.9%**. With heart failure: 24.8%.
- Adjusted odds ratios: heart failure **3.0×** (CI 1.75–5.18); a follow-up visit within 7 days **0.68×** (CI 0.46–1.01).
- The follow-up effect points the right way, but its CI just reaches 1. **It is suggestive, not proven** at this sample
  size. Raising follow-up from 56% to 80% would avoid about 10 readmissions (~$165k allowed) in this population.

**So what:** run a measured pilot (7-day follow-up scheduling for heart-failure discharges, with a comparison group)
before a plan-wide rollout.

### 4 · Seven providers flagged for 99215 coding review

![Funnel plot](reports/figures/coding_funnel.png)

- Overall, 12.5% of established-patient visits are billed at level 5. **Seven providers bill it 30–55% of the time**,
  against a specialty median of 11–14%.
- Their patients average 0.75 chronic conditions, the same as everyone else's, so patient complexity doesn't explain
  the gap.
- Against the answer key, the method found **all 6 planted providers with 1 false alarm** (precision 86%, recall 100%).

## Project layout

```
├── notebooks/                 # the four analyses, committed with outputs
├── sql/                       # DuckDB queries that run straight over Parquet
│   ├── member_cost_profile.sql
│   └── provider_level5_share.sql
├── src/cost_analytics/
│   ├── data.py                # synthetic data generator (seeded, deterministic)
│   ├── metrics.py             # gini, lorenz, top_share, flag_readmissions, robust_z
│   └── sql.py                 # query("name") → DataFrame
├── reports/figures/           # charts saved by the notebooks
└── tests/                     # unit tests, SQL reconciliation, notebook execution
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m cost_analytics.data                          # writes data/*.parquet (also done on first query)
jupyter lab notebooks/                                 # or: pytest, which executes every notebook
```

## Tests

`pytest` runs 15 checks:
- **metrics**: Gini edge cases, Lorenz shape, top-share arithmetic, readmission flag rules (the 30-day boundary,
  readmissions not counting as index stays, stays too close to the end of the data), and robust z.
- **data and SQL**: the generator is deterministic, foreign keys hold, and both SQL outputs reconcile to a pandas
  recount.
- **notebooks**: all four notebooks execute end to end without errors.

CI runs ruff and pytest on every push.

## Tools

Python · pandas · DuckDB (SQL) · statsmodels · NumPy · Matplotlib · Jupyter · pytest · GitHub Actions
