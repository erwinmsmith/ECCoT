"""Build split-local contrastive triples for the auxiliary sentence encoder."""
from collections import defaultdict
import json
import random
import re

import pandas as pd

from reqa import read_frame, result_path, results_parser


def make_pairs(frame, seed=42):
    cols = [c for c in frame if re.fullmatch(r"reason_sentence_\d+", c)]
    if not cols:
        raise ValueError("Run buildsentence.py before preparing contrastive data")
    positives = []
    reasons = defaultdict(set)
    for q, a, *sentences in frame[["Q", "A", *cols]].itertuples(index=False, name=None):
        if not q.strip() or not a.strip():
            raise ValueError("Missing supervised question or answer")
        for text in sentences:
            r = text.strip()
            if r and r not in reasons[q]:
                positives.append((q, r, a, 1))
                reasons[q].add(r)

    # Draw a sentence belonging to another question. Never label a known
    # positive as negative, even when sentences recur across questions.
    rng = random.Random(seed)
    pool = sorted(set().union(*reasons.values()))
    if len(reasons) < 2 or any(len(group) == len(pool) for group in reasons.values()):
        raise ValueError("Need a distinct reasoning negative for every question")
    negatives = []
    for q, _, a, _ in positives:
        index = rng.randrange(len(pool))
        while pool[index] in reasons[q]:
            index = (index + 1) % len(pool)
        negatives.append((q, pool[index], a, 0))
    pairs = positives + negatives
    rng.shuffle(pairs)
    return pd.DataFrame(pairs, columns=["Q", "R", "A", "label"])


def build_pairs(directory, seed=42):
    for split in ("train", "val"):
        frame = read_frame(result_path(directory, split))
        if split == "val":
            # Validation keys are used only to measure validation loss.
            with (directory / "val_references.jsonl").open(encoding="utf-8") as f:
                refs = pd.DataFrame(json.loads(line) for line in f).set_index("id", verify_integrity=True)
            if set(refs.index) != set(frame["id"]) or not frame["id"].is_unique:
                raise ValueError("Mismatched validation IDs")
            frame["A"] = frame["id"].map(refs["answer"])
        make_pairs(frame, seed).to_csv(directory / f"output_{split}_results.csv", index=False)


if __name__ == "__main__":
    parser = results_parser(__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_pairs(args.result_dir, args.seed)
