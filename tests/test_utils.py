import math

import pandas as pd
import pytest

from utils import baseline_scores, load_rows, ndcg_at_10, write_submission


def scored_frame(rows):
    frame = pd.DataFrame(rows)
    for col in ("search_id", "item_id"):
        frame[col] = frame[col].astype(str)
    return frame


def test_ndcg_is_one_for_ideal_order():
    frame = scored_frame([
        {"search_id": "s1", "item_id": "a", "score": 0.9, "target": 3},
        {"search_id": "s1", "item_id": "b", "score": 0.1, "target": 1},
        {"search_id": "s1", "item_id": "c", "score": 0.0, "target": 0},
    ])
    assert ndcg_at_10(frame) == pytest.approx(1.0)


def test_ndcg_discounts_second_position():
    frame = scored_frame([
        {"search_id": "s1", "item_id": "a", "score": 0.9, "target": 0},
        {"search_id": "s1", "item_id": "b", "score": 0.8, "target": 3},
    ])
    assert ndcg_at_10(frame) == pytest.approx((3 / math.log2(3)) / 3)


def test_ndcg_ignores_searches_without_positive_target():
    frame = scored_frame([
        {"search_id": "s1", "item_id": "a", "score": 0.9, "target": 1},
        {"search_id": "s2", "item_id": "b", "score": 0.9, "target": 0},
        {"search_id": "s2", "item_id": "c", "score": 0.1, "target": 0},
    ])
    assert ndcg_at_10(frame) == pytest.approx(1.0)


def test_ndcg_breaks_ties_by_item_id():
    frame = scored_frame([
        {"search_id": "s1", "item_id": "b", "score": 0.5, "target": 1},
        {"search_id": "s1", "item_id": "a", "score": 0.5, "target": 0},
    ])
    assert ndcg_at_10(frame) == pytest.approx(1 / math.log2(3))


def test_ndcg_is_nan_when_no_positive_target():
    frame = scored_frame([
        {"search_id": "s1", "item_id": "a", "score": 0.1, "target": 0},
    ])
    assert math.isnan(ndcg_at_10(frame))


def test_baseline_scores_replace_missing_with_zero():
    rows = pd.DataFrame({"pctr": [0.5, float("nan"), 0.1]})
    assert baseline_scores(rows).tolist() == [0.5, 0.0, 0.1]


def test_write_submission_keeps_sample_order(submission_files):
    test_path, sample_path, output_path = submission_files
    rows = load_rows(test_path, with_target=False)
    scored = rows.assign(score=baseline_scores(rows))

    submission = write_submission(scored, sample_path, output_path)

    assert submission["item_id"].tolist() == ["a", "b"]
    assert submission["score"].tolist() == [0.9, 0.3]
    on_disk = pd.read_csv(output_path, dtype={"search_id": str, "item_id": str})
    assert on_disk["item_id"].tolist() == ["a", "b"]
    assert on_disk["score"].tolist() == [0.9, 0.3]
