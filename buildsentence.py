"""Split successful teacher outputs without breaking decimal numbers."""
import re

from reqa import read_frame, result_path, results_parser


def split_sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def build_sentences(directory):
    for split in ("train", "val"):
        path = result_path(directory, split)
        df = read_frame(path)
        stale = [c for c in df if c.startswith(("reason_sentence_", "emb_reason_sentence_"))]
        df = df.drop(columns=stale)
        sentences = df["reason"].map(split_sentences)
        if not sentences.map(bool).all():
            raise ValueError(f"{path}: missing reasoning text")
        for i in range(max(sentences.map(len))):
            df[f"reason_sentence_{i+1}"] = sentences.str.get(i).fillna("")
        df.to_csv(path, index=False)


if __name__ == "__main__":
    args = results_parser(__doc__).parse_args()
    build_sentences(args.result_dir)
