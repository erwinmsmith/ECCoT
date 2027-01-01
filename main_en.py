"""Train the topic model and transform each split in its original row order."""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
import torch
from torch.utils.data import DataLoader

from inference import inference
from model import MRF_ETM
from reqa import SPLITS, read_splits, result_path, results_parser
from trainer_mrfetm import Trainer_MRF_ETM
from train_mrfetm import Train_MRF_ETM
from utils import clean_text


def fit_vectorizer(questions, stopwords=None):
    vectorizer = CountVectorizer(preprocessor=clean_text, stop_words=stopwords,
                                 dtype=np.float32)
    return vectorizer.fit(questions)


def make_loader(matrix, batch_size, shuffle=False):
    # Densify one minibatch rather than all documents at once.
    def collate(indices):
        features = torch.from_numpy(matrix[indices].toarray())
        return features, torch.zeros(len(indices), dtype=torch.long)

    if shuffle:
        if batch_size < 2 or matrix.shape[0] < 2:
            raise ValueError("Batch normalization requires at least two training examples")
        # Avoid a final batch of one without dropping a training example.
        while matrix.shape[0] % batch_size == 1:
            batch_size += 1
    return DataLoader(range(matrix.shape[0]), batch_size=batch_size,
                      shuffle=shuffle, collate_fn=collate)


def infer_labels(trainer, matrix, batch_size):
    labels = []
    for features, indices in make_loader(matrix, batch_size):
        theta, *_ = inference(trainer, features, indices, return_embeddings=False)
        labels.extend(theta.argmax(axis=1).tolist())
    return labels


def export_split(directory, split, frame, labels, topics):
    out = frame.copy()
    if split in ("val", "test"):
        # References stay outside generation, topic summaries and selection.
        refs = [{"id": uid, "answer": answer} for uid, answer in zip(out["id"], out.pop("A"))]
        with (directory / f"{split}_references.jsonl").open("w", encoding="utf-8") as f:
            for ref in refs:
                f.write(json.dumps(ref, ensure_ascii=False) + "\n")
    out["topic_label"] = labels
    for col in ("topic_top_words", "topic_embedding", "top_words_vectors"):
        out[col] = [topics[i][col] for i in labels]
    out.to_csv(result_path(directory, split), index=False)


def main(argv=None):
    parser = results_parser(__doc__)
    parser.add_argument("--train", type=Path, default=Path("Common/train.txt"))
    parser.add_argument("--dev", type=Path, default=Path("Common/dev.txt"))
    parser.add_argument("--test", type=Path, default=Path("Common/test.txt"))
    parser.add_argument("--stopwords", type=Path)
    parser.add_argument("--word-vectors", type=Path, help="Optional Numberbatch .bz2 for MRF edges")
    parser.add_argument("--epochs", default=1000, type=int)
    parser.add_argument("--batch-size", default=256, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Expected --epochs >= 1 and --batch-size >= 2")
    frames = read_splits(args.train, args.dev, args.test)
    stopfile = args.stopwords or Path("enstop.txt")
    stopwords = (stopfile.read_text(encoding="utf-8").splitlines()
                 if args.stopwords or stopfile.is_file() else None)
    torch.manual_seed(args.seed)
    train = frames["train"]["Q"]
    vectorizer = fit_vectorizer(train, stopwords)
    matrices = {s: vectorizer.transform(frames[s]["Q"]) for s in SPLITS}
    edges = None
    if args.word_vectors:
        from buildedge import training_edges
        edges = training_edges(args.word_vectors, train, vectorizer)
    # One corpus, all batch indices are zero.
    trainer = Trainer_MRF_ETM(*MRF_ETM(len(vectorizer.vocabulary_), 1, 50, 100,
                                       device=args.device))
    Train_MRF_ETM(trainer, make_loader(matrices["train"], args.batch_size, shuffle=True),
                  make_loader(matrices["val"], args.batch_size), args.epochs, edges)
    words = vectorizer.get_feature_names_out()
    topics = []
    with torch.no_grad():
        decoder = trainer.decoder
        top = (decoder.beta @ decoder.alpha_mod.T).topk(min(10, len(words)), dim=1).indices
        for index, indices in enumerate(top):
            topics.append({
                "topic_top_words": ", ".join(words[indices.cpu().numpy()]),
                "topic_embedding": decoder.beta[index].tolist(),
                "top_words_vectors": decoder.alpha_mod[indices].tolist(),
            })

    args.result_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        labels = infer_labels(trainer, matrices[split], args.batch_size)
        export_split(args.result_dir, split, frames[split], labels, topics)
        print(f"{split}: {len(labels)} examples")


if __name__ == "__main__":
    main()
