import lightgbm as lgb
import numpy as np
import pandas as pd

from features import TextEmbedder, build_features
from utils import ndcg_at_10, rank_ensemble, sorted_group_index

BASE_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=127,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    verbosity=-1,
)
EMBEDDING_COLUMNS = ["emb_word_cosine", "emb_char_cosine", "emb_word_dot", "emb_char_dot"]


def make_regressor(n_estimators=3000):
    return lgb.LGBMRegressor(objective="regression", n_estimators=n_estimators, **BASE_PARAMS)


def make_ranker(n_estimators=3000):
    return lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=n_estimators,
        label_gain=[0, 1, 2, 3],
        lambdarank_truncation_level=10,
        **BASE_PARAMS,
    )


def add_embedding_features(features, raw_rows, embedder, search_ids):
    extended = pd.concat(
        [features, embedder.transform_scalars(raw_rows).reset_index(drop=True)], axis=1
    )
    for col in EMBEDDING_COLUMNS:
        extended[f"{col}_rank_in_search"] = (
            extended.groupby(search_ids.values)[col].rank(pct=True).to_numpy()
        )
    return extended


def fit_regressor(train_x, train_y, val_x, val_y):
    model = make_regressor()
    model.fit(
        train_x, train_y,
        eval_X=val_x, eval_y=val_y, eval_metric="rmse",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


def fit_ranker(train_x, train_y, train_groups, val_x, val_y, val_groups):
    model = make_ranker()
    model.fit(
        train_x, train_y, group=train_groups,
        eval_X=val_x, eval_y=val_y, eval_group=[val_groups], eval_metric="ndcg", eval_at=[10],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    return model


def evaluate_day(features, raw_text, meta, val_day):
    train_idx, train_groups = sorted_group_index(meta, meta["day"] < val_day)
    val_idx, val_groups = sorted_group_index(meta, meta["day"] == val_day)
    train_y = meta["target"].to_numpy()[train_idx]
    val_y = meta["target"].to_numpy()[val_idx]
    val_frame = meta.iloc[val_idx][["search_id", "item_id", "target"]].reset_index(drop=True)

    train_x_base = features.iloc[train_idx].reset_index(drop=True)
    val_x_base = features.iloc[val_idx].reset_index(drop=True)

    base_regressor = fit_regressor(train_x_base, train_y, val_x_base, val_y)
    val_frame["score"] = base_regressor.predict(val_x_base)
    base_ndcg = ndcg_at_10(val_frame)

    embedder = TextEmbedder()
    embedder.fit(raw_text.iloc[np.flatnonzero((meta["day"] < val_day).to_numpy())])
    train_x = add_embedding_features(
        train_x_base, raw_text.iloc[train_idx], embedder,
        meta.iloc[train_idx]["search_id"].reset_index(drop=True),
    )
    val_x = add_embedding_features(
        val_x_base, raw_text.iloc[val_idx], embedder,
        meta.iloc[val_idx]["search_id"].reset_index(drop=True),
    )

    regressor = fit_regressor(train_x, train_y, val_x, val_y)
    regressor_scores = regressor.predict(val_x)
    val_frame["score"] = regressor_scores
    regressor_ndcg = ndcg_at_10(val_frame)

    ranker = fit_ranker(train_x, train_y, train_groups, val_x, val_y, val_groups)
    ranker_scores = ranker.predict(val_x, num_iteration=ranker.best_iteration_)
    val_frame["score"] = ranker_scores
    ranker_ndcg = ndcg_at_10(val_frame)

    val_frame["score"] = rank_ensemble(val_frame, regressor_scores, ranker_scores)
    return {
        "val_day": val_day,
        "regressor_base": base_ndcg,
        "regressor_embeddings": regressor_ndcg,
        "ranker_embeddings": ranker_ndcg,
        "ensemble": ndcg_at_10(val_frame),
        "regressor_iterations": int(regressor.best_iteration_),
        "ranker_iterations": int(ranker.best_iteration_),
    }


def train_and_predict(features, raw_text, meta, test_rows, regressor_iterations, ranker_iterations):
    train_idx, train_groups = sorted_group_index(meta, pd.Series(True, index=meta.index))
    embedder = TextEmbedder()
    embedder.fit(raw_text)

    train_x = add_embedding_features(
        features.iloc[train_idx].reset_index(drop=True),
        raw_text.iloc[train_idx], embedder,
        meta.iloc[train_idx]["search_id"].reset_index(drop=True),
    )
    train_y = meta["target"].to_numpy()[train_idx]

    regressor = make_regressor(n_estimators=regressor_iterations)
    regressor.fit(train_x, train_y)
    ranker = make_ranker(n_estimators=ranker_iterations)
    ranker.fit(train_x, train_y, group=train_groups)

    test_x = add_embedding_features(
        build_features(test_rows).reset_index(drop=True),
        test_rows[["query", "title"]], embedder,
        test_rows["search_id"].reset_index(drop=True),
    )[train_x.columns]
    return rank_ensemble(test_rows, regressor.predict(test_x), ranker.predict(test_x))
