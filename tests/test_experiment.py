import bz2
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd
import torch

from bert_ft import contrastive_loss
from buildcot import build_summaries
from buildcotreason import build_reasons
from buildedge import training_edges
from buildjson import export
from buildsentence import build_sentences, split_sentences
from evaluate import evaluate, load_records
from fbert import build_pairs, make_pairs
from main_en import fit_vectorizer, main
from read_np import parse_vector, rank_training_sentences
from reqa import parse_record, read_frame, read_splits, result_path, split_text
from train_mrfetm import Train_MRF_ETM


class TestData(unittest.TestCase):
    def test_formats_keep_answers_out(self):
        raw = {"hypothesis": 'A "quoted" text.', "context": "Known fact", "label": "n"}
        q, a = split_text(json.dumps(raw))
        self.assertEqual(a, "neutral")
        self.assertIn(raw["hypothesis"], q)
        self.assertNotIn(a, q)
        self.assertEqual(parse_record({"Body": "A", "Question": "B", "Answer": 0,
                                       "Equation": "secret"}), ("A\nB", "0", "svamp"))
        item = {"question": {"stem": "Where?", "choices": [{"label":"A", "text":"Home"}]},
                "answerKey":"SECRET"}
        self.assertEqual(parse_record(item), ("Where?\nA. Home", "SECRET", "commonqa"))
        legacy = "{the stem is When, where?, the choices are A: park, B: shop, and the answer is SECRETLABEL}"
        q, a = split_text(legacy)
        self.assertIn("When, where?", q)
        self.assertEqual(a, "SECRETLABEL")
        self.assertNotIn(a, q)
        self.assertRaises(ValueError, split_text, '{"unsupported": "text"}')
        self.assertEqual(split_text("{the choices are A: cat, B: dog , the stem is pet? the answer is A}"),
                         ("pet?\nA: cat, B: dog", "A"))

    def test_repeated_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for name in ["a","b","c"]:
                (p/name).write_text(json.dumps([{"Q":"same", "A":name}]))
            with self.assertRaisesRegex(ValueError, "separate"):
                read_splits(p/"a",p/"b",p/"b")
            with self.assertRaisesRegex(ValueError, "identical"):
                read_splits(p/"a",p/"b",p/"c")
            (p/"b").write_text('{"Q":"other", "A":"a"}')
            (p/"c").write_text('{"Q":"third"}\n{"Q":"same"}')
            with self.assertRaisesRegex(ValueError, "identical"):
                read_splits(p/"a",p/"b",p/"c")

    def test_train_only_edges(self):
        training = pd.Series(["red apples", "green pears"])
        vec = fit_vectorizer(training)
        vec.transform(["unseen"])
        self.assertNotIn("unseen", vec.vocabulary_)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"numberbatch.bz2"
            path.write_bytes(bz2.compress(b"3 2\napples 1 0\nred 1 0\nunseen 1 0\n"))
            links = training_edges(path, training, vec)
        self.assertEqual(links, [(vec.vocabulary_["apples"], vec.vocabulary_["red"])])

    def test_contrastive_negatives(self):
        self.assertEqual(split_sentences("It is 2.5. Is it? Yes."), ["It is 2.5.", "Is it?", "Yes."])
        frame = pd.DataFrame({"Q": ["Q1", "Q2"], "A": ["A1", "A2"],
                              "reason_sentence_1": ["one", "two"],
                              "reason_sentence_2": ["shared", "shared"],
                              "emb_Q": ["ignored"] * 2})
        first = make_pairs(frame)
        pd.testing.assert_frame_equal(first, make_pairs(frame))
        self.assertEqual(first.label.value_counts().to_dict(), {1:4,0:4})
        self.assertEqual(set(first["R"]), {"one", "two", "shared"})
        self.assertTrue((first.groupby(["Q","A","R"])["label"].nunique() == 1).all())
        with self.assertRaises(ValueError):
            make_pairs(frame.iloc[:1])

    def test_loss_is_per_example(self):
        q = torch.tensor([[1., 0.], [1., 0.]])
        r = torch.tensor([[1., 0.], [0., 1.]])
        self.assertEqual(contrastive_loss(q, r, q, torch.tensor([1,0])).item(), 0)
        self.assertGreater(contrastive_loss(q, r, q, torch.tensor([0,1])).item(), 0)
        r = torch.tensor([[1., 0.1], [1., 0.1]], requires_grad=True)
        contrastive_loss(q, r, q, torch.tensor([1,0])).backward()
        self.assertGreater(r.grad[0,1].item(), 0)
        self.assertLess(r.grad[1,1].item(), 0)

    def test_ranking_shapes_and_no_eval(self):
        self.assertRaises(ValueError, parse_vector, "foo([1,2])")
        out = rank_training_sentences(pd.DataFrame([{
            "id":"a", "emb_Q":"[1 0]", "emb_A":"[0,1]", "topic_embedding":"[1,0]",
            "top_words_vectors":"[[1,0]]", "emb_reason_sentence_1":"[1,0]",
            "emb_reason_sentence_2":"[0,0]"}]))
        self.assertEqual(out["id"].tolist(), ["a"])
        self.assertEqual(out["average_cosine_similarity"].tolist(), [.75])


class FakeTeacher:
    def __init__(self):
        self.prompts = []

    def chat(self, **kw):
        self.prompts.append(kw["messages"][0]["content"])
        return SimpleNamespace(message=SimpleNamespace(content=f"Distinct step {len(self.prompts)}."))


class TestPipeline(unittest.TestCase):
    def test_restore_encoder_and_decoder_from_same_best_epoch(self):
        encoder = torch.nn.Linear(1, 1, bias=False)
        decoder = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD([*encoder.parameters(), *decoder.parameters()], lr=.01)
        weights = iter([1.0, 9.0])

        def train(*_):
            value = next(weights)
            with torch.no_grad():
                encoder.weight.fill_(value)
                decoder.weight.fill_(-value)
            optimizer.step()
            return value, 0, 0, 0

        trainer = SimpleNamespace(encoder=encoder, decoder=decoder, optimizer=optimizer,
                                  train=train, validate=lambda *_: (encoder.weight.item(), 0, 0, 0))
        loader = [(torch.ones(2, 1), torch.zeros(2, dtype=torch.long))]
        Train_MRF_ETM(trainer, loader, loader, 2, None)
        self.assertEqual(trainer.encoder.weight.item(), 1.0)
        self.assertEqual(trainer.decoder.weight.item(), -1.0)

    def test_failed_generation_does_not_become_a_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = result_path(root, "train")
            pd.DataFrame([{"Q":"question", "topic_explanation":"topic"}]).to_csv(path, index=False)
            before = path.read_bytes()
            teacher = SimpleNamespace(chat=lambda **kw: SimpleNamespace(message=SimpleNamespace(content="")))
            self.assertRaises(ValueError, build_reasons, root, teacher)
            self.assertEqual(path.read_bytes(), before)

    def test_answer_invariance(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, names in (("train", ["lemon", "lime", "apple", "pear", "orange"]),
                                 ("dev", ["salad", "tomato"]), ("test", ["mango"])):
                rows = [{"id": name, "Q": f"How many {name} fruits?", "A": "hidden_" + name}
                        for name in names]
                (root/split).write_text(json.dumps(rows))

            def run():
                argv = ["--epochs", "1", "--batch-size", "2", "--device", "cpu",
                        "--result-dir", str(root)]
                for split in ("train", "dev", "test"):
                    argv += ["--"+split, str(root/split)]
                main(argv)
                teacher = FakeTeacher()
                build_summaries(root, teacher)
                self.assertFalse(any("salad" in p or "tomato" in p for p in teacher.prompts))
                build_reasons(root, teacher)
                build_sentences(root)
                build_pairs(root)
                export(root)
                for prompt in teacher.prompts:
                    self.assertNotIn("hidden_", prompt)
                    self.assertNotIn("mango", prompt)
                self.assertNotIn("A", read_frame(result_path(root, "test")))
                self.assertFalse((root/"output_test_results.csv").exists())
                self.assertEqual(len(json.loads((root/"train_val_output.json").read_text())), 5)
                self.assertEqual(len(json.loads((root/"val_output.json").read_text())), 2)
                inputs = json.loads((root/"test_output.json").read_text())
                self.assertEqual(inputs[0]["id"], "mango")
                self.assertEqual(inputs[0]["output"], "")
                self.assertNotIn("hidden_", str(inputs))
                return teacher.prompts, {f.name:f.read_bytes() for f in root.iterdir()
                                         if f.suffix in {".csv", ".json"}}

            original = run()
            changed = {"id":"mango", "Q":"How many mango fruits?", "A":"different_key"}
            (root/"test").write_text(json.dumps([changed]))
            self.assertEqual(run(), original)
            self.assertEqual(load_records(root/"test_references.jsonl")["mango"]["answer"], "different_key")
            del changed["A"]
            (root/"test").write_text(json.dumps([changed]))
            self.assertEqual(run(), original)


class TestScoring(unittest.TestCase):
    def test_numeric_answers_require_explicit_option(self):
        refs = {"a": {"answer": "1.0"}, "b": {"answer": "2"}}
        pred = {"a": {"answer": "1"}, "b": {"answer": "2 dollars"}}
        self.assertEqual(evaluate(refs, pred)["correct"], 0)
        self.assertEqual(evaluate(refs, pred, numeric=True)["correct"], 1)

    def test_distinct_rouge_and_alignment(self):
        refs = {"a":{"id":"a", "answer":"1","reason":"red blue green"},
                "b":{"id":"b", "answer":"2","reason":"one two three four"}}
        pred = {"b":refs["b"], "a":{"id":"a","answer":"0","reason":"green blue red"}}
        result = evaluate(refs, pred, True)
        self.assertEqual(result["accuracy"], 50)
        self.assertEqual(result["ROUGE-1"], 100)
        self.assertEqual(result["ROUGE-2"], 50)
        self.assertAlmostEqual(result["ROUGE-L"], 100 * 2/3)
        self.assertEqual(evaluate(refs, refs, True)["BLEU-4"], 100)
        self.assertNotIn("ROUGE-1", evaluate(refs, pred))
        self.assertRaises(ValueError, evaluate, refs, {"b":pred["b"]})
        self.assertRaises(ValueError, evaluate, refs, {"a":{"id":"a", "answer":"1"}, "b":pred["b"]}, True)

    def test_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"file.jsonl"
            path.write_text('{"id":"a"}\n{"id":"a"}\n')
            self.assertRaises(ValueError, load_records, path)


if __name__ == "__main__":
    unittest.main()
