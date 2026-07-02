# Project: EoE Incidence Predictive Model

Predict eosinophilic esophagitis (EoE) incidence per 100k from environmental /
geographic variables (`simulated_eoe_ontario_data.csv`). Main program: `eoe_model.py`.

## Performance logging convention (IMPORTANT)

Every time we change the model, fine-tune hyperparameters, add/remove features, or
benchmark anything, **append an entry to `MODEL_LOG.md`** so we always have a record
of what was tried and what the best-performing configuration is.

Each entry must capture:
- **Date** and a short **description** of the change.
- **What changed** (model type, hyperparameters, feature set, data, preprocessing).
- **Metrics**: test R², RMSE, MAE (and CV R² mean ± std when relevant). Note which
  dataset split / random seed was used so numbers are comparable.
- **Verdict**: did it improve, regress, or stay flat vs. the previous best?
- Keep the **"Current best"** line at the top of `MODEL_LOG.md` up to date.

Do this proactively without being asked — treat it as part of finishing any modeling change.
Always log losing experiments too (a negative result is still worth keeping).
