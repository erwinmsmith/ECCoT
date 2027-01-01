"""Exercise a full optimizer step and checkpoint reload without any downloads."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd
import torch

from bert_emb import main as embed
from bert_ft import main as train
from fbert import build_pairs
from read_np import main as rank
from reqa import read_frame, result_path


class TestEncoder(unittest.TestCase):
    def test_tiny_bert_round_trip(self):
        from transformers import BertConfig, BertModel, BertTokenizer

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.set_num_threads(1)
            torch.manual_seed(0)
            vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "first", "second",
                     "red", "green", "yes", "no", "topic", "other"]
            (root / "vocab.txt").write_text("\n".join(vocab)+"\n")
            BertTokenizer(vocab_file=str(root/"vocab.txt")).save_pretrained(root)
            config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=16)
            BertModel(config).save_pretrained(root)
            vectors = [1.0] * 100
            frame = pd.DataFrame([{
                "id": str(i), "Q": q, "A": a, "topic_embedding": str(vectors),
                "top_words_vectors": str([vectors]), "topic_explanation": "topic",
                "reason_sentence_1": r, "reason_sentence_2": ""} for i, (q,a,r)
                in enumerate([("first","yes","red"),("second","no","green")])])
            frame.to_csv(result_path(root, "train"), index=False)
            val = frame.drop(columns=["A"]).assign(Q=["other first", "other second"])
            val.to_csv(result_path(root, "val"), index=False)
            (root / "val_references.jsonl").write_text(
                '{"id":"1","answer":"no"}\n{"id":"0","answer":"yes"}\n')
            build_pairs(root)
            args = ["--result-dir", str(root), "--model", str(root), "--batch-size", "2"]
            train(args+["--epochs", "1", "--lr", "0.0001"])
            embed(args)
            rank(["--result-dir", str(root)])
            first = read_frame(result_path(root, "train"))
            embed(args)
            pd.testing.assert_frame_equal(first, read_frame(result_path(root, "train")))
            self.assertEqual(read_frame(root/"common_train_data_cos.csv")["id"].tolist(), ["0", "1"])
            self.assertNotIn("emb_A", read_frame(result_path(root, "val")))
            self.assertFalse(result_path(root, "test").exists())


if __name__ == "__main__":
    unittest.main()
