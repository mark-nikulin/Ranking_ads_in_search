import pytest

from features import TextEmbedder, build_features


def test_text_overlap_features(impressions):
    features = build_features(impressions)
    assert features.loc[0, "q_overlap_ratio"] == 1.0
    assert features.loc[0, "all_query_in_title"] == 1.0
    assert features.loc[1, "q_overlap_ratio"] == 0.0
    assert features.loc[0, "stem_overlap_ratio"] >= features.loc[1, "stem_overlap_ratio"]


def test_within_search_price_rank(impressions):
    features = build_features(impressions)
    assert features.loc[1, "log_price_rank_in_search"] < features.loc[0, "log_price_rank_in_search"]


def fitted_embedder(text_pairs):
    embedder = TextEmbedder(word_dim=4, char_dim=4, max_word_features=200,
                            max_char_features=200, svd_sample=1000)
    return embedder.fit(text_pairs)


def test_embedder_returns_finite_scalar_columns(text_pairs):
    scores = fitted_embedder(text_pairs).transform_scalars(text_pairs)
    assert list(scores.columns) == [
        "emb_word_cosine", "emb_char_cosine", "emb_word_dot", "emb_char_dot"
    ]
    assert scores.notna().all().all()
    assert scores["emb_word_cosine"].between(-1.01, 1.01).all()
    assert scores["emb_char_cosine"].between(-1.01, 1.01).all()


def test_embedder_scores_relevant_pair_higher(text_pairs):
    scores = fitted_embedder(text_pairs).transform_scalars(text_pairs)
    relevant = scores.loc[text_pairs["query"] == "топливный бак", "emb_word_cosine"].mean()
    irrelevant = scores.loc[text_pairs["query"] == "телефон", "emb_word_cosine"].mean()
    assert relevant > irrelevant
