import math
import re

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN_RE = re.compile(r"[0-9a-zа-яё]+")
STEMMER = SnowballStemmer("russian")
TEXT_FEATURES = [
    "q_overlap_count", "q_overlap_ratio", "q_title_jaccard", "all_query_in_title",
    "numeric_token_overlap", "stem_overlap_ratio", "first_query_token_in_title",
    "title_token_count", "query_token_count", "avg_title_token_len",
    "title_has_digit", "title_number_price_logdiff", "title_missing",
    "query_missing", "title_has_hidden",
]
GROUP_COLS = [
    "pctr", "log_price", "log_age", "log_user_item_views_7d",
    "q_overlap_ratio", "stem_overlap_ratio",
]


def tokenize(text):
    return frozenset(TOKEN_RE.findall(text.lower()))


def text_features(rows):
    queries = rows["query"].fillna("").astype(str)
    titles = rows["title"].fillna("").astype(str)
    prices = np.log1p(rows["price"].clip(lower=0).astype(float).to_numpy())

    token_cache = {}
    stem_cache = {}
    stemmed_cache = {}
    first_token_cache = {}

    def tokens_for(text):
        if text not in token_cache:
            token_cache[text] = tokenize(text)
        return token_cache[text]

    def stems_for(text):
        if text not in stemmed_cache:
            toks = tokens_for(text)
            stems = set()
            for tok in toks:
                if tok not in stem_cache:
                    stem_cache[tok] = STEMMER.stem(tok)
                stems.add(stem_cache[tok])
            stemmed_cache[text] = frozenset(stems)
        return stemmed_cache[text]

    def first_token_for(query):
        if query not in first_token_cache:
            match = TOKEN_RE.search(query.lower())
            first_token_cache[query] = match.group() if match else None
        return first_token_cache[query]

    loop_columns = [
        "q_overlap_count", "q_overlap_ratio", "q_title_jaccard", "numeric_token_overlap",
        "stem_overlap_ratio", "first_query_token_in_title", "title_token_count",
        "query_token_count", "avg_title_token_len", "title_has_digit",
        "title_number_price_logdiff",
    ]
    columns = {name: [] for name in loop_columns}
    for position, (query, title) in enumerate(zip(queries, titles)):
        query_tokens = tokens_for(query)
        title_tokens = tokens_for(title)
        overlap = query_tokens & title_tokens
        query_stems = stems_for(query)
        numbers_log = [math.log1p(float(n)) for n in re.findall(r"\d+", title)]
        first_token = first_token_for(query)

        columns["q_overlap_count"].append(len(overlap))
        columns["q_overlap_ratio"].append(len(overlap) / len(query_tokens) if query_tokens else 0.0)
        columns["q_title_jaccard"].append(
            len(overlap) / len(query_tokens | title_tokens) if query_tokens or title_tokens else 0.0
        )
        columns["numeric_token_overlap"].append(sum(tok.isdigit() for tok in overlap))
        columns["stem_overlap_ratio"].append(
            len(query_stems & stems_for(title)) / len(query_stems) if query_stems else 0.0
        )
        columns["first_query_token_in_title"].append(
            1.0 if first_token and first_token in title_tokens else 0.0
        )
        columns["title_token_count"].append(np.log1p(len(title_tokens)))
        columns["query_token_count"].append(len(query_tokens))
        columns["avg_title_token_len"].append(
            float(np.mean([len(tok) for tok in title_tokens])) if title_tokens else 0.0
        )
        columns["title_has_digit"].append(1.0 if numbers_log else 0.0)
        columns["title_number_price_logdiff"].append(
            -min(abs(n - prices[position]) for n in numbers_log) if numbers_log else np.nan
        )

    out = pd.DataFrame(columns, index=rows.index)
    out["all_query_in_title"] = (out["q_overlap_ratio"] == 1.0).astype(float)
    out["title_missing"] = (titles.str.strip() == "").astype(float)
    out["query_missing"] = (queries.str.strip() == "").astype(float)
    out["title_has_hidden"] = titles.str.contains("[скрыто]", regex=False).astype(float)
    return out


def build_features(rows):
    out = pd.DataFrame(index=rows.index)
    out["pctr"] = rows["pctr"].astype(float)
    out["log_price"] = np.log1p(rows["price"].clip(lower=0).astype(float))
    out["log_age"] = np.log1p(rows["item_age_days"].clip(lower=0).astype(float))
    out["user_known"] = rows["user_known"].astype(float)
    out["user_history_present"] = rows["user_history_present"].astype(float)
    out["log_user_views_7d"] = np.log1p(rows["user_views_7d"].clip(lower=0))
    out["log_user_item_views_7d"] = np.log1p(rows["user_item_views_7d"].clip(lower=0))
    out["log_user_logcat_views_7d"] = np.log1p(rows["user_logcat_views_7d"].clip(lower=0))
    out["log_user_item_hours_since_view"] = np.log1p(rows["user_item_hours_since_view"].clip(lower=0))
    out["log_user_logcat_hours_since_view"] = np.log1p(rows["user_logcat_hours_since_view"].clip(lower=0))
    out["user_item_hours_missing"] = rows["user_item_hours_since_view"].isna().astype(float)
    out["user_logcat_hours_missing"] = rows["user_logcat_hours_since_view"].isna().astype(float)
    out["user_logcat_view_share_7d"] = rows["user_logcat_view_share_7d"].astype(float)
    out["log_user_logcat_median_price_7d"] = np.log1p(rows["user_logcat_median_view_price_7d"].clip(lower=0))
    out["price_vs_user_logcat_median_7d"] = rows["price_vs_user_logcat_median_7d"].astype(float)
    out["abs_price_vs_user_logcat_median_7d"] = out["price_vs_user_logcat_median_7d"].abs()

    text = text_features(rows)
    for col in TEXT_FEATURES:
        out[col] = text[col]

    grouped = rows.groupby("search_id", sort=False)
    out["search_size"] = grouped["search_id"].transform("size").astype(float)
    out["title_dup_in_search"] = (
        rows.groupby(["search_id", "title"], sort=False)["title"].transform("size").fillna(1).astype(float)
    )
    for col in GROUP_COLS:
        group = out.groupby(rows["search_id"], sort=False)[col]
        out[f"{col}_rank_in_search"] = group.rank(pct=True)
        out[f"{col}_minus_search_median"] = out[col] - group.transform("median")
    return out


def cosine_similarity(first, second):
    norm_product = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    norm_product[norm_product == 0] = 1.0
    return (np.einsum("ij,ij->i", first, second) / norm_product).astype(np.float32)


class TextEmbedder:
    def __init__(self, word_dim=48, char_dim=48, max_word_features=80_000,
                 max_char_features=80_000, svd_sample=400_000, random_state=42):
        self.word_dim = word_dim
        self.char_dim = char_dim
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.svd_sample = svd_sample
        self.random_state = random_state

    def fit(self, rows):
        titles = pd.unique(rows["title"].fillna("").astype(str))
        queries = pd.unique(rows["query"].fillna("").astype(str))
        docs = np.concatenate([titles, queries])

        self.word_vectorizer = TfidfVectorizer(
            token_pattern=TOKEN_RE.pattern, ngram_range=(1, 2), min_df=3,
            max_features=self.max_word_features, sublinear_tf=True, dtype=np.float32,
        )
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=5,
            max_features=self.max_char_features, sublinear_tf=True, dtype=np.float32,
        )
        word_matrix = self.word_vectorizer.fit_transform(docs)
        char_matrix = self.char_vectorizer.fit_transform(docs)

        rng = np.random.RandomState(self.random_state)
        if len(docs) > self.svd_sample:
            sample_idx = rng.choice(len(docs), self.svd_sample, replace=False)
        else:
            sample_idx = np.arange(len(docs))
        self.word_svd = TruncatedSVD(n_components=self.word_dim, random_state=self.random_state)
        self.word_svd.fit(word_matrix[sample_idx])
        self.char_svd = TruncatedSVD(n_components=self.char_dim, random_state=self.random_state)
        self.char_svd.fit(char_matrix[sample_idx])
        return self

    def embed_unique(self, texts):
        word = self.word_svd.transform(self.word_vectorizer.transform(texts)).astype(np.float32)
        char = self.char_svd.transform(self.char_vectorizer.transform(texts)).astype(np.float32)
        return word, char

    def transform_scalars(self, rows, chunk=200_000):
        titles = rows["title"].fillna("").astype(str).to_numpy()
        queries = rows["query"].fillna("").astype(str).to_numpy()
        title_codes, title_unique = pd.factorize(titles)
        query_codes, query_unique = pd.factorize(queries)
        title_word, title_char = self.embed_unique(np.asarray(title_unique, dtype=object))
        query_word, query_char = self.embed_unique(np.asarray(query_unique, dtype=object))

        scalars = {
            name: np.zeros(len(rows), dtype=np.float32)
            for name in ["emb_word_cosine", "emb_char_cosine", "emb_word_dot", "emb_char_dot"]
        }
        for start in range(0, len(rows), chunk):
            sl = slice(start, min(start + chunk, len(rows)))
            title_w, query_w = title_word[title_codes[sl]], query_word[query_codes[sl]]
            title_c, query_c = title_char[title_codes[sl]], query_char[query_codes[sl]]
            scalars["emb_word_cosine"][sl] = cosine_similarity(title_w, query_w)
            scalars["emb_char_cosine"][sl] = cosine_similarity(title_c, query_c)
            scalars["emb_word_dot"][sl] = np.einsum("ij,ij->i", title_w, query_w)
            scalars["emb_char_dot"][sl] = np.einsum("ij,ij->i", title_c, query_c)
        return pd.DataFrame(scalars, index=rows.index)
