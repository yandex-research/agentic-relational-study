# rel-stack / user-badge

Run `python /input/submission/run.py` in the supplied environment. The default `EVALUATION_SEED` is `0`. No downloads, checkpoints, or previously generated files are needed. `requirements.txt` lists the direct dependencies used with Python 3.12. Seeds for folds and auxiliary models are fixed in the source; the final fits use the evaluation seed and fixed offsets. GPU CatBoost can vary slightly across runs.

## Approach

The actual task window in `UserBadgeTask` is **91 days**, open on the left and closed on the right. I rebuilt these windows from badge timestamps so that I could also label *what kind* of award was earned. For the final fit I use 21 training dates from 2015-10-08 through 2020-10-01. For each, the event features are computed at the start of its window. For backtests the entire modeling pipeline sees only the database through the validation start. This includes the text, historical vote and question-popularity models. The masked query file is used only for the final key lookup, after all predictions have been computed.

I model three events:

* **V: question traffic.** Estimate exposure to Popular, Notable and Famous Question using the whole thread, including the timing of votes on answers. Badge records have no post ID. I learn milestone probabilities and timing from single-question histories, then use them to estimate which questions have earned awards in larger histories. Features include exposure still outstanding, time between milestones, and TF-IDF ridge estimates of demand. A small neural set model also pools thread-level predictions.
* **P: post score and reputation**, conditional on no V. Reconstruct approximate reputation, including the change in question upvote value, evidence for the network association bonus, anniversaries and progress toward Yearling. Cross-fitted classifiers forecast upvotes for individual posts. Pool these at distances to score thresholds for badges such as Teacher, Student, Revival and Nice Answer.
* **A: engagement**, conditional on neither V nor P. Use time since participation vs. incoming reactions, return frequency, prior badges, profile completeness and estimated account age on the wider network. Multi-task networks also learn to forecast posts, edits and comments.

I use CatBoost and neural ensembles and combine conditional probabilities as `1 - (1-V)(1-P)(1-A)`. The auxiliary regressions/classifiers use user-level folds. See `models.py` for fixed blend weights and tree settings, and `activation.py` and `setmodel.py` for network training.

## Selection

Run `python /input/submission/run.py --validate 2020-10-01` to repeat the official temporal backtest. The validation window included a moderator election: 1,003 of 7,301 positives had only election badges. I also checked ordinary quarters and a diagnostic AUROC without irregular awards. For training, I excluded election badges, discontinued Tumbleweed and two identifiable 2019 bulk retroactive awards, not the users. The official metric below uses the unchanged validation labels.

| Development variant | Official Oct 2020 AUROC | Oct excluding election awards |
|---|---:|---:|
| Direct CatBoost, 20 training snapshots | 0.9070 | 0.9005 |
| Direct LightGBM, 10 training snapshots | 0.9075 | 0.9005 |
| Three CatBoost components, before the transfer models | 0.9075 | 0.9014 |
| Final ensemble, full rerun | **0.9107** | **0.9063** |

I kept the component approach because the thread and vote forecasts improved ranking on both the October and July holdouts. The neural networks helped most on engagement; the blend was more consistent than either learner on its own. On the 2020-07-02 split a development blend reached 0.8999 vs. 0.8940 for direct CatBoost. A separate 2020-01-02 backtest of the component ensemble before adding the set model gave 0.8979. Shifted monthly windows and a standalone model for users with no posts didn't consistently improve the blend, so I omitted them.

The full October run took 990 seconds to produce predictions on the development GPU. I checked the raw label reconstruction against all 3,235,061 released rows in the selected fitting periods and found no differences.
