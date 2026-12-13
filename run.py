import argparse
import time

import numpy as np
import pandas as pd

from features import build_features
from model import evaluate_day, train_and_predict
from utils import baseline_ndcg, baseline_scores, load_rows, write_submission

DEFAULT_REGRESSOR_ITERATIONS = 92
DEFAULT_RANKER_ITERATIONS = 61


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv.gz")
    parser.add_argument("--test", default="data/test.csv.gz")
    parser.add_argument("--sample", default="data/sample_submission.csv")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--val-days", default="3,4")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--final", action="store_true")
    return parser.parse_args()


def write_baseline_submission(args):
    test_rows = load_rows(args.test, with_target=False)
    scored = test_rows[["search_id", "item_id"]].assign(score=baseline_scores(test_rows))
    submission = write_submission(scored, args.sample, args.output)
    print(f"{args.output}: {len(submission):,} rows")


def evaluate_days(args, features, raw_text, meta):
    results = []
    for val_day in [int(day) for day in args.val_days.split(",") if day.strip()]:
        print(f"day {val_day}: baseline NDCG@10 = {baseline_ndcg(meta, val_day):.8f}", flush=True)
        result = evaluate_day(features, raw_text, meta, val_day)
        results.append(result)
        print(f"  regressor base:          {result['regressor_base']:.8f}", flush=True)
        print(f"  regressor + embeddings:  {result['regressor_embeddings']:.8f}", flush=True)
        print(f"  ranker + embeddings:     {result['ranker_embeddings']:.8f}", flush=True)
        print(f"  ensemble:                {result['ensemble']:.8f}", flush=True)
    for key in ["regressor_base", "regressor_embeddings", "ranker_embeddings", "ensemble"]:
        print(f"mean {key}: {np.mean([r[key] for r in results]):.8f}", flush=True)
    return results


def main():
    args = parse_args()
    started = time.time()

    if args.baseline:
        write_baseline_submission(args)
        return

    raw_train = load_rows(args.train, with_target=True)
    features = build_features(raw_train)
    meta = raw_train[["search_id", "item_id", "day", "pctr", "target"]].copy()
    raw_text = raw_train[["query", "title"]].copy()
    del raw_train
    print(f"features: {features.shape[1]} columns, {time.time() - started:.0f}s", flush=True)

    results = []
    if args.evaluate or not args.final:
        results = evaluate_days(args, features, raw_text, meta)

    if args.final:
        if results:
            regressor_iterations = int(np.mean([r["regressor_iterations"] for r in results]))
            ranker_iterations = int(np.mean([r["ranker_iterations"] for r in results]))
        else:
            regressor_iterations = DEFAULT_REGRESSOR_ITERATIONS
            ranker_iterations = DEFAULT_RANKER_ITERATIONS
        test_rows = load_rows(args.test, with_target=False)
        scores = train_and_predict(
            features, raw_text, meta, test_rows, regressor_iterations, ranker_iterations
        )
        scored = test_rows[["search_id", "item_id"]].assign(score=scores)
        submission = write_submission(scored, args.sample, args.output)
        print(f"{args.output}: {len(submission):,} rows, {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
