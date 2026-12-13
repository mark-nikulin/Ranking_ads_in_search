import math
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = ["search_id", "item_id"]
LOAD_COLS = [
    "search_id", "item_id", "day", "pctr", "price", "item_age_days",
    "category", "location_id", "query", "title", "user_known",
    "user_history_present", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_item_hours_since_view",
    "user_logcat_view_share_7d", "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]
TOP_K = 10
DISCOUNTS = np.array([1.0 / math.log2(i + 1) for i in range(1, TOP_K + 1)])


def load_rows(path, with_target=True):
    cols = LOAD_COLS + (["target"] if with_target else [])
    return pd.read_csv(path, usecols=cols, dtype={"search_id": str, "item_id": str})


def baseline_scores(rows):
    return rows["pctr"].fillna(0.0).astype(float)


def ndcg_at_10(frame, score_col="score", target_col="target"):
    values = []
    for _, group in frame.groupby("search_id", sort=False):
        ideal_targets = np.sort(group[target_col].to_numpy())[::-1][:TOP_K]
        ideal = ideal_targets @ DISCOUNTS[: len(ideal_targets)]
        if ideal == 0:
            continue
        ranked = group.sort_values([score_col, "item_id"], ascending=[False, True]).head(TOP_K)
        values.append(ranked[target_col].to_numpy() @ DISCOUNTS[: len(ranked)] / ideal)
    return float(np.mean(values)) if values else float("nan")


def baseline_ndcg(rows, val_day):
    val = rows[rows["day"] == val_day].copy()
    val["score"] = baseline_scores(val)
    return ndcg_at_10(val)


def sorted_group_index(frame, mask):
    idx = np.flatnonzero(mask.to_numpy())
    order = np.argsort(frame["search_id"].to_numpy()[idx], kind="stable")
    idx = idx[order]
    sizes = frame.iloc[idx].groupby("search_id", sort=False).size().to_numpy()
    return idx, sizes


def rank_ensemble(frame, first_scores, second_scores):
    tmp = frame[["search_id"]].copy()
    tmp["first"] = first_scores
    tmp["second"] = second_scores
    ranks = tmp.groupby("search_id", sort=False)[["first", "second"]].rank(pct=True)
    return (ranks["first"] + ranks["second"]).to_numpy()


def write_submission(scored_rows, sample_path, output_path):
    sample = pd.read_csv(sample_path, usecols=ID_COLS, dtype={"search_id": str, "item_id": str})
    submission = sample.merge(scored_rows[ID_COLS + ["score"]], on=ID_COLS, how="left")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission
