"""Compute training-only similarity diagnostics, keeping question IDs and sentence order."""
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from reqa import read_frame, result_path, results_parser


def parse_vector(value):
    try:
        data = json.loads(value)
    except json.JSONDecodeError:
        # Older CSVs may use NumPy's space-separated 1-D format.
        if not re.fullmatch(r"\[\s*[-+0-9.eE\s]+\s*\]", value.strip()):
            raise ValueError("Invalid embedding syntax") from None
        data = [float(token) for token in value.strip()[1:-1].split()]
    array = np.asarray(data, dtype=float)
    if array.ndim not in (1, 2) or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Expected a finite vector or matrix")
    return array


def similarity(vector, targets):
    targets = np.atleast_2d(targets)
    nonzero = targets[np.any(targets != 0, axis=1)]
    if not len(nonzero):
        return np.nan
    return cosine_similarity(vector.reshape(1, -1), nonzero).mean()


def rank_training_sentences(frame):
    columns = [c for c in frame if re.fullmatch(r"emb_reason_sentence_\d+", c)]
    if not columns:
        raise ValueError("Missing sentence embeddings. Run bert_emb.py first.")
    rows = []
    for index, row in frame.iterrows():
        targets = {col: parse_vector(row[col]) for col in
                   ("emb_Q", "emb_A", "topic_embedding", "top_words_vectors")}
        for col in columns:
            sentence = parse_vector(row[col])
            if not sentence.any():
                continue  # padding slot
            sims = {"cosine_sim_with_" + k: similarity(sentence, v) for k, v in targets.items()}
            finite = [value for value in sims.values() if np.isfinite(value)]
            rows.append({"id": row["id"], "sample_index": index,
                         "sentence_index": int(col.rsplit("_", 1)[1]), **sims,
                         "average_cosine_similarity": np.mean(finite) if finite else np.nan})
    return pd.DataFrame(rows)


def main(argv=None):
    args = results_parser(__doc__).parse_args(argv)
    frame = read_frame(result_path(args.result_dir, "train"))
    results = rank_training_sentences(frame)
    results.to_csv(args.result_dir / "common_train_data_cos.csv", index=False)


if __name__ == "__main__":
    main()
