#!/usr/bin/env python3
"""Random vs temporal leave-one-out on MovieLens 1M."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (
    load_positives,
    make_train,
    random_split,
    temporal_split,
    test_items_by_user,
)
from src.metrics import (
    bootstrap_ci,
    hit_rate_at_k,
    ndcg_at_k,
    paired_bootstrap_ratio_ci,
    rank_scores,
)
from src.models import MODELS
from src.plots import plot_popularity_matched, plot_protocol_gap

K = 10
N_BOOT = 1000
SPLITS = {"random": random_split, "temporal": temporal_split}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    pos, n_users, n_items = load_positives(args.data_dir)
    shape = (n_users, n_items)
    full_counts = np.bincount(pos["i"].to_numpy(), minlength=n_items)

    # item groups use popularity over the full positive data, not the split
    q25 = np.quantile(full_counts, 0.25)
    top_quartile = full_counts >= q25
    pop_pct = (full_counts.argsort().argsort() + 0.5) / n_items
    top20 = np.zeros(n_items, dtype=bool)
    top20[np.argsort(-full_counts)[: int(0.2 * n_items)]] = True

    print(f"{n_users:,} users | {n_items:,} movies | {len(pos):,} positives (rating >= 4)")

    per_user = {}
    seed_means = {}
    warm_hr = {}
    profile = {}
    matched = {}
    matched_share = {}

    for protocol, split_fn in SPLITS.items():
        hr_seeds = {name: [] for name in MODELS}
        ndcg_seeds = {name: [] for name in MODELS}
        warm_seeds = {name: [] for name in MODELS}
        matched_seeds = {name: [] for name in MODELS}
        share_seeds = []
        seed_profile = []
        cold_counts = []

        for seed in range(args.seeds):
            train_mask, test_rows = split_fn(pos, n_users, seed)
            train = make_train(pos, train_mask, shape)
            test = test_items_by_user(pos, test_rows, n_users)
            cold_counts.append(int((~np.diff(train.tocsc().indptr)[test].astype(bool)).sum()))
            seed_profile.append(
                (pop_pct[test].mean(), top20[test].mean(), np.log1p(full_counts[test]).mean())
            )
            is_popular = top_quartile[test]
            share_seeds.append(is_popular.mean())

            for name, score_fn in MODELS.items():
                tick = time.time()
                scores = score_fn(train, seed=seed)
                top, warm = rank_scores(scores, train, k=K)
                hr = hit_rate_at_k(top, test, k=K)
                ndcg = ndcg_at_k(top, test, k=K)
                hr_seeds[name].append(hr)
                ndcg_seeds[name].append(ndcg)
                warm_seeds[name].append(hr[warm[test]].mean())
                matched_seeds[name].append(hr[is_popular].mean())
                print(
                    f"  {protocol:8s} seed {seed} {name:10s} "
                    f"HR@10={hr.mean():.4f} NDCG@10={ndcg.mean():.4f} ({time.time() - tick:.1f}s)"
                )

        for name in MODELS:
            per_user[(protocol, name, "hr")] = np.mean(hr_seeds[name], axis=0)
            per_user[(protocol, name, "ndcg")] = np.mean(ndcg_seeds[name], axis=0)
            seed_means[(protocol, name, "hr")] = [x.mean() for x in hr_seeds[name]]
            seed_means[(protocol, name, "ndcg")] = [x.mean() for x in ndcg_seeds[name]]
            warm_hr[(protocol, name)] = float(np.mean(warm_seeds[name]))
            matched[(protocol, name)] = float(np.mean(matched_seeds[name]))
        matched_share[protocol] = float(np.mean(share_seeds))

        profile[protocol] = {
            "protocol": protocol,
            "mean_popularity_percentile": float(np.mean([x[0] for x in seed_profile])),
            "top20_percent_share": float(np.mean([x[1] for x in seed_profile])),
            "mean_log1p_positives": float(np.mean([x[2] for x in seed_profile])),
            "cold_test_items_avg": float(np.mean(cold_counts)),
        }

    summary_rows = []
    matched_rows = []
    for name in MODELS:
        r_hr = per_user[("random", name, "hr")]
        t_hr = per_user[("temporal", name, "hr")]
        r_nd = per_user[("random", name, "ndcg")]
        t_nd = per_user[("temporal", name, "ndcg")]
        r_lo, r_hi = bootstrap_ci(r_hr, N_BOOT, seed=101)
        t_lo, t_hi = bootstrap_ci(t_hr, N_BOOT, seed=102)
        rn_lo, rn_hi = bootstrap_ci(r_nd, N_BOOT, seed=103)
        tn_lo, tn_hi = bootstrap_ci(t_nd, N_BOOT, seed=104)
        ratio_lo, ratio_hi = paired_bootstrap_ratio_ci(r_hr, t_hr, N_BOOT, seed=105)
        nd_lo, nd_hi = paired_bootstrap_ratio_ci(r_nd, t_nd, N_BOOT, seed=106)
        summary_rows.append(
            {
                "model": name,
                "hr_random": r_hr.mean(),
                "hr_random_lo": r_lo,
                "hr_random_hi": r_hi,
                "hr_random_seed_sd": float(np.std(seed_means[("random", name, "hr")], ddof=1)),
                "hr_temporal": t_hr.mean(),
                "hr_temporal_lo": t_lo,
                "hr_temporal_hi": t_hi,
                "hr_temporal_seed_sd": float(np.std(seed_means[("temporal", name, "hr")], ddof=1)),
                "hr_ratio": r_hr.mean() / t_hr.mean(),
                "hr_ratio_lo": ratio_lo,
                "hr_ratio_hi": ratio_hi,
                "ndcg_random": r_nd.mean(),
                "ndcg_random_lo": rn_lo,
                "ndcg_random_hi": rn_hi,
                "ndcg_temporal": t_nd.mean(),
                "ndcg_temporal_lo": tn_lo,
                "ndcg_temporal_hi": tn_hi,
                "ndcg_ratio": r_nd.mean() / t_nd.mean(),
                "ndcg_ratio_lo": nd_lo,
                "ndcg_ratio_hi": nd_hi,
                "warm_hr_random": warm_hr[("random", name)],
                "warm_hr_temporal": warm_hr[("temporal", name)],
            }
        )
        matched_rows.append(
            {
                "model": name,
                "share_random": matched_share["random"],
                "share_temporal": matched_share["temporal"],
                "hr_random": matched[("random", name)],
                "hr_temporal": matched[("temporal", name)],
                "ratio": matched[("random", name)] / matched[("temporal", name)],
            }
        )

    summary = pd.DataFrame(summary_rows)
    matched_df = pd.DataFrame(matched_rows)
    prof = pd.DataFrame(profile.values())

    summary.to_csv(args.out_dir / "summary.csv", index=False)
    matched_df.to_csv(args.out_dir / "popularity_matched.csv", index=False)
    prof.to_csv(args.out_dir / "item_profile.csv", index=False)

    plot_protocol_gap(summary, args.out_dir / "protocol_gap.png")
    plot_popularity_matched(matched_df, args.out_dir / "popularity_matched.png")

    print("\nsummary")
    print(
        summary[
            [
                "model",
                "hr_random",
                "hr_temporal",
                "hr_ratio",
                "ndcg_random",
                "ndcg_temporal",
                "ndcg_ratio",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )
    print("\nheld-out item profile")
    print(prof.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nrestricted to holdouts in the top popularity quartile")
    print(matched_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nfinished in {time.time() - started:.1f}s; wrote {args.out_dir}/")


if __name__ == "__main__":
    main()
