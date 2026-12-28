# last-one-out

I wanted to see how much the evaluation split alone can change a recommender's score. This is a small, reproducible check on MovieLens 1M: same data, four models, two leave-one-out protocols.

![HR@10 and NDCG@10 under random and temporal holdouts](results/protocol_gap.png)

## What I found

- **Random leave-one-out is about 2.2-2.8x more flattering than temporal leave-one-out.** For ALS, HR@10 goes from 0.093 (95% CI 0.087-0.099) under the temporal split to 0.222 (0.217-0.227) under the random split; NDCG@10 goes from 0.047 (0.044-0.051) to 0.120 (0.116-0.123). Every model moves by a similar factor.
- **The model order does not change.** ALS beats PureSVD, item-kNN and popularity under both protocols. Only the absolute numbers change, which is enough to make cross-paper comparisons meaningless if the splits differ.
- **The held-out items only explain part of it.** Temporal test items are less popular: mean popularity percentile 0.81 vs 0.87, and 64% vs 77% come from the top 20% most-rated movies. Restricting both protocols to holdouts in the most popular quartile (83% of random holdouts, 71% of temporal) still leaves a 1.9-2.2x gap on HR@10.
- **Cold items are not driving it.** On average 2.6 (random) and 4.2 (temporal) held-out items per split have no positive interactions left in training. Dropping them changes HR@10 by at most 0.0001.

The likely explanation is simple: a random holdout is a rating the user already made somewhere in the middle of their history, and the model gets to train on their later ratings before being asked to rank it. The temporal holdout asks the model to predict the next positive from the past only. Those are not the same task.

## Setup

- **Data:** MovieLens 1M (1,000,209 ratings, 6,040 users, 3,706 movies). I kept ratings >= 4 as positives and dropped users with fewer than two positives, giving **6,037 users, 3,533 movies and 575,280 positives**. Everything else is treated as unobserved, not as a negative.
- **Random leave-one-out:** per user, sample one positive item uniformly at random and train on the rest. Repeated over seeds 0-4.
- **Temporal leave-one-out:** per user, hold out the positive item with the latest timestamp and train on everything before it. Timestamps are in seconds, and 1,904 users rated at least two positives within their final second. Ties are broken at random and averaged over seeds 0-4, so the result does not depend on file order.
- **Models:** popularity by positive count; item-kNN cosine on the binary matrix with 100 neighbours per item; PureSVD with 64 factors; implicit ALS with 64 factors, confidence `1 + 10x`, L2 regularization 0.01 and 15 iterations. I picked round defaults and did not tune anything on the test split.
- **Evaluation:** rank every item in the training catalog that the user has not interacted with, compute HR@10 and NDCG@10 against the held-out item, and average over users. Intervals are 95% bootstrap CIs over users (1,000 resamples); ratios use a paired bootstrap over users. Held-out items with no training interactions count as misses.

## Results

HR@10 and NDCG@10, mean over 5 seeds (HR CIs in brackets):

| Model | HR@10 random | HR@10 temporal | HR ratio | NDCG@10 random | NDCG@10 temporal | NDCG ratio |
|---|---:|---:|---:|---:|---:|---:|
| Popularity | 0.093 [0.089, 0.096] | 0.042 [0.037, 0.046] | 2.23 | 0.048 | 0.020 | 2.36 |
| Item-kNN | 0.154 [0.149, 0.158] | 0.060 [0.055, 0.065] | 2.55 | 0.087 | 0.031 | 2.84 |
| PureSVD | 0.184 [0.179, 0.189] | 0.080 [0.074, 0.086] | 2.28 | 0.107 | 0.041 | 2.60 |
| ALS | 0.222 [0.217, 0.227] | 0.093 [0.087, 0.099] | 2.38 | 0.120 | 0.047 | 2.54 |

Seed-to-seed standard deviation of HR@10 is 0.004-0.006 for random and 0.001-0.002 for temporal. The full set of CIs, including the paired ratio CIs, is in [`results/summary.csv`](results/summary.csv).

Held-out items in the most popular quartile only:

![HR@10 on popular-item holdouts only](results/popularity_matched.png)

| Model | HR@10 random | HR@10 temporal | ratio |
|---|---:|---:|---:|
| Popularity | 0.113 | 0.058 | 1.93 |
| Item-kNN | 0.186 | 0.084 | 2.21 |
| PureSVD | 0.223 | 0.113 | 1.98 |
| ALS | 0.265 | 0.129 | 2.06 |

The four candidates are all strong on popular movies, so the top-quartile comparison has fewer easy differences to exploit; the gap still does not close.

## Caveats

- This is one dataset from 2000-2003. MovieLens users chose what to rate, so the positives are not a random sample of what they were shown, and taste and catalog drift across other domains may look different.
- One held-out item per user is a narrow evaluation. A rolling multi-item temporal split (for example, each user's last 20% of positives) would be a better estimate of top-10 quality and is the first thing I would add.
- I did not tune hyperparameters on a validation split and did not include sequential models that use timestamps explicitly. A model built for next-item prediction might close some of the temporal gap.
- Matching on item popularity does not make the two test sets identical; it just removes the largest obvious difference.

## Reproduce

The dataset downloads to `data/` on the first run (about 6 MB) and is ignored by git.

```bash
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
python run.py          # writes results/, ~30s on a laptop CPU
python -m pytest -q    # metric sanity checks
```

`run.py` reruns everything with seeds 0-4 and overwrites the CSVs and plots in `results/`. Numbers in the README come from that run.
