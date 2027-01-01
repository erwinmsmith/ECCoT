"""Embed training triples for the offline ranking diagnostic."""
import json
import re

import torch

from bert_ft import SentenceBert, encode
from reqa import read_frame, result_path, results_parser


@torch.no_grad()
def generate_embeddings(model, tokenizer, file_paths, base_columns, batch_size=4):
    model.eval()
    device = next(model.parameters()).device
    for path in file_paths:
        frame = read_frame(path)
        # Never embed a label column, previous embeddings or arbitrary CSV fields.
        cols = list(base_columns) + [
            c for c in frame if re.fullmatch(r"reason_sentence_\d+", c)]
        frame = frame.drop(columns=[c for c in frame if c.startswith("emb_")])
        for col in cols:
            texts = frame[col].tolist()
            values = [[0.0] * model.output_dim] * len(texts)
            present = [k for k, text in enumerate(texts) if text.strip()]
            for start in range(0, len(present), batch_size):
                indices = present[start:start+batch_size]
                vectors = encode(model, tokenizer, [texts[k] for k in indices], device)
                for k, vector in zip(indices, vectors.tolist()):
                    values[k] = vector
            frame["emb_" + col] = [json.dumps(v, allow_nan=False) for v in values]
        frame.to_csv(path, index=False)


def main(argv=None):
    from transformers import BertTokenizer
    parser = results_parser(__doc__)
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceBert(args.model)
    checkpoint = args.result_dir / "sentence_bert_best_model.pth"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    generate_embeddings(model.to(device), BertTokenizer.from_pretrained(args.model),
                        [result_path(args.result_dir, "train")],
                        ["Q", "A", "topic_explanation"], batch_size=args.batch_size)


if __name__ == "__main__":
    main()
