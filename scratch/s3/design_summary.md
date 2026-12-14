# design agent: test design, churner share, metric, and how many to label 1

Scripts: r3_design_data.py (data), r3_design_mix.py (mixture fits + fake tests), r3_design_drift.py (drift checks),
r3_design_post.py (joint posterior, writes scratch/s3/design_posterior.json), r3_design_pick_q.py (q curve for any OOF).

Posterior (prior: designs equal, W 7/11/14 = .2/.4/.4, metric acc/F1/bacc/macroF1 = .55/.25/.10/.10):
- design: S1 0.55, S3 0.37, S2 0.08. Window: 14 0.54, 11 0.35, 7 0.12.
- pi: mean 0.395, 80% [0.31, 0.46]. Given S1 about 0.43, given S3 about 0.37, given S2 about 0.29.
- metric: accuracy 0.53, balanced accuracy 0.34, macro-F1 0.12, F1 0.005. With only {acc, F1}, accuracy is about 0.99.
- The public pair (A=.69 at top 50%, B=.70 at top 42%) fits S1 with pi .43-.46 best: predicted .689/.703.
  S3 with pi .38-.39 predicts .680/.704, so it fits about 3x worse. The dormant tail points the other way (weight S1 x0.3).

Evidence and checks:
- Score-mixture fit of the test with the logit blend (classes from cuts 10-31..11-06): S1 .36/.39/.40 (W7/11/14),
  S3 .23/.30/.33, S2 .23/.25/.27. Fake tests at 11-06 with known pi, using reference cuts with the same history ratio as
  the real test: 0.30 came back as 0.25-0.28 and 0.40 as 0.34-0.37. So the estimator is about 0.035 too low;
  the posterior adds +0.035, sd 0.03.
- Dormant tail: the class dormant shares grow over the cuts. With no drift correction it favours S3. With partial
  drift it favours S2. With linear drift no design fits. So it is weak evidence (S1 x0.3, S2 x0.8, S3 x1).
- Train users still alive at 11-20 contain the usual share of next-week churners: 0.035 [0.022, 0.049] by a
  rank-mixture fit. The fit gives 0.033 where the truth is 0.033 and 0.001-0.004 where the truth is 0. So the
  organizers did NOT move every future churner into the test, and the user counts put no bound on pi.
- Public-score likelihood: each test user gets a churn posterior from the blend calibrated under the hypothesis.
  The public split (30/40/50%) is simulated per group (A&B / A only 244 / B only 11 / neither), and the boxes are
  [.685,.695) x [.695,.705). kappa (CV-to-test sharpness) has posterior mass at 1.0-1.1.

How many to label 1 (round-2 blend), expected accuracy if the metric is accuracy:
- train cuts reweighted (r3_design_pick_q.py): q .35 .710 | .38 .713 | .40 .713 | .42 .714 (best) | .50 .700
- test-side posteriors (r3_design_post.py): q .34 .705 | .36 .705 (best) | .38 .704 | .40 .703 | .42 .701 | .50 .688
- Per design: S1 is best near .40-.44, S3 near .26-.30. The mix and the two methods disagree by about 0.04-0.07 in q.
  The curves are flat, though: q = 0.40 is within 0.002 of the best on all four curves
  (2 methods x accuracy / metric-mixed).
- Recommendation: q = 0.40 (1161 of 2903). Expected public accuracy is about 0.703 (test-side). The public noise is
  about +-0.01. Going from 0.42 to 0.40 is worth at most +0.002, so q is not the lever for 0.71-0.72; better
  ranking (AUC) is.
- For a new model: uv run python r3_design_pick_q.py <oof aligned to s3kit rows> [test scores]. It prints both curves
  and q = (min-regret q on the train cuts) - 0.03.

Not done (time): the full public-score likelihood was not re-run on a fake test with known design. Note: the raw
parquet files carry __index_level_0__ (the original row index). It may leak post-11-20 information. It was not used.
