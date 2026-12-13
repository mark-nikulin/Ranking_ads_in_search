import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def impressions():
    base = {
        "search_id": "s1", "item_id": "i1", "day": 0, "pctr": 0.1,
        "price": 1000, "item_age_days": 10.0, "category": 1, "location_id": 7,
        "query": "бак топливный", "title": "Бак топливный BMW",
        "user_known": 1, "user_history_present": 1, "user_views_7d": 5.0,
        "user_item_views_7d": 0.0, "user_logcat_views_7d": 3.0,
        "user_item_hours_since_view": np.nan, "user_logcat_view_share_7d": 0.5,
        "user_logcat_hours_since_view": 12.0,
        "user_logcat_median_view_price_7d": 900.0,
        "price_vs_user_logcat_median_7d": 0.1, "target": 1,
    }
    rows = [
        base,
        {**base, "item_id": "i2", "title": "Совсем другое объявление про телефон",
         "price": 500, "target": 0},
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def text_pairs():
    templates = [
        "бак топливный bmw", "бак топливный audi", "топливный бак ваз",
        "телефон samsung galaxy", "телефон apple iphone", "смартфон xiaomi",
        "колесо зимнее r16", "шина летняя r15", "диск литой r17",
        "двигатель бензиновый турбо", "коробка передач механика",
        "фара передняя левая", "бампер задний пластик",
    ]
    suffixes = ["новый", "срочно", "дешево", "отличный", "оригинал",
                "гарантия", "доставка", "торг", "состояние", "комплект"]
    titles = [f"{t} {suffixes[i % len(suffixes)]} вариант{i}"
              for i in range(20) for t in templates]
    queries = ["топливный бак", "телефон", "колесо", "двигатель"] * 65
    return pd.DataFrame({"title": titles, "query": queries})


@pytest.fixture
def submission_files(tmp_path, impressions):
    test_path = tmp_path / "test.csv.gz"
    sample_path = tmp_path / "sample.csv"
    output_path = tmp_path / "submission.csv"

    test_rows = impressions.drop(columns=["target"]).copy()
    test_rows["item_id"] = ["b", "a"]
    test_rows["pctr"] = [0.3, 0.9]
    test_rows.to_csv(test_path, index=False, compression="gzip")
    pd.DataFrame([
        {"search_id": "s1", "item_id": "a", "score": 0},
        {"search_id": "s1", "item_id": "b", "score": 0},
    ]).to_csv(sample_path, index=False)
    return test_path, sample_path, output_path
