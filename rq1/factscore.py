"""Compute FActScore for the generations written by generate.py, using the scorer in factuality_eval/.

For each generation, the scorer LM (Llama-3.1-8B-Instruct by default) breaks the text into atomic
facts and checks each fact against the original Wikipedia article with that title (BM25 picks the
5 most relevant passages of the article). A response's FActScore is the fraction of its facts that
are supported, multiplied by the length penalty exp(1 - gamma / #facts) when it has fewer than
gamma facts.

Each generation is scored n_repeat times, because the fact decomposition samples from the LM.

Outputs:
    <output_prefix>.csv            one row per scored response
    <output_prefix>_facts.jsonl    each response's atomic facts and whether each one is supported
    <output_prefix>_summary.json   averages over all titles, and over Wiki AI / Wiki Science for wiki-merged
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from factuality_eval.factscorer import FactScorer  # noqa: E402
from factuality_eval.utils import titles_in_db, truncate_to_last_sentence  # noqa: E402

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generations_csv", required=True, help="CSV with title and output_text columns, e.g. from generate.py")
    parser.add_argument("--db_path", required=True, help="Knowledge database built with factuality_eval/build_db.py")
    parser.add_argument("--knowledge_source", default=None, help="Name for the retrieval cache; defaults to the database file name")
    parser.add_argument("--output_prefix", required=True)
    parser.add_argument("--scorer", default="retrieval+metallama", help="One of the names in factuality_eval/factscorer.py MODELS")
    parser.add_argument("--n_repeat", type=int, default=3)
    parser.add_argument("--gamma", type=int, default=10, help="Length penalty; 0 turns it off")
    parser.add_argument("--cache_dir", default=".cache/factscore")
    return parser.parse_args()


def load_generations(path, db_path, n_repeat):
    df = pd.read_csv(path)
    df = df.dropna(subset=["output_text"])
    df["output_text"] = df["output_text"].astype(str).apply(truncate_to_last_sentence)  # drop a trailing unfinished sentence
    if "sample_id" not in df.columns:  # CSVs from train/inference.py have no sample_id
        df["sample_id"] = df.groupby("title").cumcount()

    in_db = titles_in_db(db_path, df["title"].tolist())
    print(f"{len(df)} generations loaded, {sum(in_db)} have an article in {db_path}")
    df = df[in_db].reset_index(drop=True)

    # Repeat every row n_repeat times in a row, as factuality_eval/evaluate.py does.
    df = df.loc[df.index.repeat(n_repeat)]
    df["repeat"] = df.groupby(level=0).cumcount()
    return df.reset_index(drop=True)


def per_response_scores(out):
    """Put FactScorer's output back in the order of the responses.

    out["decisions"] has one entry per response: None when no atomic facts were found, otherwise a
    list of {"atom", "is_supported"}. out["scores"] and out["init_scores"] skip the None responses.
    """
    scores = iter(out["scores"])
    no_penalty_scores = iter(out.get("init_scores", out["scores"]))  # init_scores is missing when gamma is 0
    rows = []
    for decision in out["decisions"]:
        if decision is None:
            rows.append({"num_facts": 0, "factscore": np.nan, "factscore_no_length_penalty": np.nan})
        else:
            rows.append({"num_facts": len(decision), "factscore": next(scores), "factscore_no_length_penalty": next(no_penalty_scores)})
    return pd.DataFrame(rows)


def summarize(df):
    """Averages over responses. Responses with no atomic facts count only in respond_ratio, as in FactScorer."""
    responded = df[df["factscore"].notna()]
    return {
        "factscore": responded["factscore"].mean(),  # average over responses
        "factscore_topic_level": responded.groupby("title")["factscore"].mean().mean(),  # average within each title, then over titles
        "factscore_no_length_penalty": responded["factscore_no_length_penalty"].mean(),
        "num_facts_per_response": responded["num_facts"].mean(),
        "respond_ratio": len(responded) / len(df),
        "num_responses": len(df),
        "num_titles": df["title"].nunique(),
    }


def main():
    args = parse_args()
    knowledge_source = args.knowledge_source or os.path.splitext(os.path.basename(args.db_path))[0]
    df = load_generations(args.generations_csv, args.db_path, args.n_repeat)

    scorer = FactScorer(model_name=args.scorer, cache_dir=args.cache_dir, db_path=args.db_path)
    out = scorer.get_score(df["title"].tolist(), df["output_text"].tolist(), gamma=args.gamma, knowledge_source=knowledge_source)
    df = pd.concat([df, per_response_scores(out)], axis=1)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_prefix)), exist_ok=True)
    df.to_csv(args.output_prefix + ".csv", index=False)

    with open(args.output_prefix + "_facts.jsonl", "w") as f:
        for (_, row), decision in zip(df.iterrows(), out["decisions"]):
            facts = [{"fact": d["atom"], "supported": bool(d["is_supported"])} for d in decision or []]
            f.write(json.dumps({"title": row["title"], "sample_id": int(row["sample_id"]), "repeat": int(row["repeat"]), "facts": facts}) + "\n")

    summary = {"all": summarize(df)}
    if knowledge_source == "wiki-merged" and "category" in df.columns:
        # wiki-merged holds both evaluation sets of the paper: the Wiki AI articles have an empty
        # category (read back from the CSV as NaN), the Wiki Science articles have one, e.g. "Genetics".
        is_ai = df["category"].isna() | (df["category"].astype(str).str.strip() == "")
        for name, subset in [("wiki-ai", df[is_ai]), ("wiki-science", df[~is_ai])]:
            if len(subset) > 0:  # a quick check on a few titles may cover only one of the two
                summary[name] = summarize(subset)
    summary["settings"] = {"generations_csv": args.generations_csv, "db_path": args.db_path, "scorer": args.scorer,
                           "n_repeat": args.n_repeat, "gamma": args.gamma}
    with open(args.output_prefix + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    for name, s in summary.items():
        if name == "settings":
            continue
        print(f"{name:13s} FActScore {100 * s['factscore']:.1f} | topic-level {100 * s['factscore_topic_level']:.1f} | "
              f"no length penalty {100 * s['factscore_no_length_penalty']:.1f} | facts/response {s['num_facts_per_response']:.1f} | "
              f"respond ratio {100 * s['respond_ratio']:.1f}% | {s['num_titles']} titles")
    print(f"Saved {args.output_prefix}.csv, {args.output_prefix}_facts.jsonl and {args.output_prefix}_summary.json")


if __name__ == "__main__":
    main()
