# 0001. Frame the task as a same-day forecast; validate with a rolling origin

**Status:** Accepted

## Context

Training data holds day 48 (all 96 slots) and day 49 slots 0–8 (00:00–02:00). The test set is
day 49 slots 9–55 (02:15–13:45). The first version of the project used shuffled 5-fold CV over
the day-49 training rows and reported 95.29.

With shuffled folds, a model trained on 01:00 rows is scored on 00:45 rows from the same night.
That measures interpolation within hours it has already seen. The real task is extrapolating to
later, unseen hours.

## Decision

- Treat the problem as a forecast issued at 02:15.
- Use **rolling-origin (forward) validation** for every modelling decision: for each cutoff
  `c ∈ {4, 5, 6}`, train on day-49 slots `< c` and score slots `≥ c`, with same-day features
  limited to slots `< c`.
- Keep shuffled K-fold as a reported comparison only. It is never used for model selection,
  early stopping or blend weights.

## Consequences

- The original feature set scores **92.75** under forward validation, against 95.29 under shuffled
  CV. Decisions are now made on the more honest number.
- Validation folds are small (about 2.6k–4.4k rows), and horizons only reach about 7 slots,
  because labelled day-49 data stops at 02:00. Test horizons reach 47 slots. That gap can't be
  closed with the data available, so it is documented in the README and model card.
- Early-stopping rounds from forward folds are averaged and scaled by 1.1 for the final refit on
  all observed rows.
