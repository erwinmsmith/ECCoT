"""Build optional MRF edges from training questions only."""
import argparse
import bz2
from pathlib import Path
import pickle

import numpy as np

from edge2 import generate_edge_links
from reqa import read_split


def training_edges(path, questions, vectorizer):
    vocab = vectorizer.vocabulary_
    vectors = {}
    with bz2.open(path, "rt", encoding="utf-8") as stream:
        _, dim = map(int, next(stream).split())
        for line in stream:
            word, _, values = line.strip().partition(" ")
            if word in vocab:
                vector = np.fromstring(values, sep=" ", dtype=np.float32)
                if len(vector) != dim:
                    raise ValueError(f"{path}: invalid vector for {word!r}")
                vectors[word] = vector
    tokens = questions.map(vectorizer.build_analyzer()).to_frame("cleaned_text")
    return generate_edge_links(vectors, tokens, vocab, edges_threshold=0.5)


if __name__ == "__main__":
    from main_en import fit_vectorizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="ANLI/R1new/train.json")
    parser.add_argument("--word-vectors", default="numberbatch-en.bz2")
    parser.add_argument("--stopwords", type=Path)
    parser.add_argument("--output", default="edge_links.pkl")
    args = parser.parse_args()
    questions = read_split(args.train, "train")["Q"]
    stopfile = args.stopwords or Path("enstop.txt")
    words = stopfile.read_text(encoding="utf-8").splitlines() if args.stopwords or stopfile.is_file() else None
    with open(args.output, "wb") as out:
        pickle.dump(training_edges(args.word_vectors, questions, fit_vectorizer(questions, words)), out)
