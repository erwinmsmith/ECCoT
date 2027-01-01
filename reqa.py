"""Read benchmark records without putting the answer in the model input."""
import argparse
import json
from pathlib import Path
import re

import pandas as pd

from dataprocess import label_mapping

SPLITS = ("train", "val", "test")
DEFAULT_DIR = Path("Common_result")


def result_path(directory, split):
    return Path(directory) / f"{split}_results_with_embeddings.csv"


def results_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_DIR)
    return parser


def read_frame(path):
    # "NA", '001' and numeric answers must survive a CSV round trip.
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def legacy_commonqa(text):
    """Read the original {the stem is ..., the choices are ..., the answer is ...}."""
    fields = re.split(
        r"(?:^|,\s*|\s+(?=(?:and\s+)?the answer is\s+))"
        r"(?:and\s+)?(?:the\s+)?(stem is|choices are|answer is)\s+",
        text.strip().strip("{}").strip(), flags=re.I,
    )
    keys = [s.lower() for s in fields[1::2]]
    if fields[0] or len(keys) != len(set(keys)):
        raise ValueError("Ambiguous CommonQA record")
    parts = dict(zip(keys, (v.strip() for v in fields[2::2])))
    if not parts.get("stem is") or not parts.get("choices are"):
        raise ValueError("Expected a stem and choices in the CommonQA record")
    return {"Q": parts["stem is"] + "\n" + parts["choices are"],
            "A": parts.get("answer is"), "task": "commonqa"}


def parse_record(record):
    """Use only explicitly selected question fields, never a serialized record."""
    if ("known_fact" in record or "context" in record) and "hypothesis" in record:
        fact = record.get("known_fact", record.get("context"))
        question = f"Known {fact}. Based on the known information, determine if the assumption '{record['hypothesis']}' is correct."
        label = record.get("conclusion", record.get("label"))
        answer = label_mapping.get(label, label)
        task = "anli"
    elif "Body" in record and "Question" in record:
        question = f"{record['Body']}\n{record['Question']}"
        answer = record.get("Answer")
        task = "svamp"
    elif isinstance(record.get("question"), dict):
        item = record["question"]
        choices = [f"{entry['label']}. {entry['text']}" for entry in item["choices"]]
        question = "\n".join([item["stem"]] + choices)
        answer = record.get("answerKey")
        task = "commonqa"
    elif "Q" in record:
        question, answer = record["Q"], record.get("A")
        task = record.get("task", "commonqa")
    else:
        raise ValueError("Expected CommonQA, ANLI, SVAMP or an explicit Q/A record")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Missing question")
    return question.strip(), "" if answer is None else str(answer).strip(), task


def records(text):
    text = text.strip()
    if not text:
        raise ValueError("Empty split")
    if text.startswith("["):
        yield from json.loads(text)
        return
    if re.match(r"^\{\s*(?:the\s+)?(?:stem is|choices are)\s+", text, re.I):
        for item in re.split(r"\}\s*,?\s*\{", text):
            yield legacy_commonqa(item)
        return
    decoder = json.JSONDecoder()
    pos = 0
    while pos < len(text):
        record, pos = decoder.raw_decode(text, pos)
        yield record
        while pos < len(text) and text[pos].isspace():
            pos += 1


def read_split(path, split):
    rows = []
    for index, item in enumerate(records(Path(path).read_text(encoding="utf-8-sig"))):
        question, answer, task = parse_record(item)
        if split != "test" and not answer:
            raise ValueError(f"{path}: missing answer at record {index+1}")
        uid = item.get("id", item.get("ID", item.get("uid", f"{split}:{index}")))
        if uid is None or not str(uid).strip():
            raise ValueError(f"{path}: empty ID at record {index+1}")
        rows.append({"id": str(uid), "task": task, "file_path": f"{path}:{index}",
                     "text": question, "Q": question, "A": answer})
    frame = pd.DataFrame(rows)
    if frame.empty or frame["id"].duplicated().any() or not frame["id"].str.strip().all():
        raise ValueError(f"{path}: expected a nonempty split with unique, nonempty IDs")
    return frame


def read_splits(train, dev, test):
    paths = [Path(p) for p in (train, dev, test)]
    if len({p.resolve(strict=True) for p in paths}) != len(SPLITS):
        raise ValueError("Train, dev and test must be separate files")
    frames, seen = {}, {}
    for split, path in zip(SPLITS, paths):
        frame = read_split(path, split)
        signatures = {" ".join(q.split()) for q in frame["Q"]}
        for other, previous in seen.items():
            overlap = len(signatures & previous)
            if overlap:
                raise ValueError(f"{split} and {other} contain {overlap} identical questions")
        seen[split] = signatures
        frames[split] = frame
    return frames


def split_text(text):
    # Legacy ANLI intermediates sometimes omit the outer braces.
    text = text.strip()
    if text.startswith('"known_fact"'):
        text = "{" + text + "}"
    items = list(records(text))
    if len(items) != 1:
        raise ValueError("Expected exactly one record per CSV row")
    return parse_record(items[0])[:2]


def process_csv(file_path, inplace=True):
    """Convert older CSVs. New main_en.py exports Q and A directly."""
    path = Path(file_path)
    frame = read_frame(path)
    if "Q" not in frame:
        pairs = [split_text(text) for text in frame["text"]]
        frame[["Q", "A"]] = pd.DataFrame(pairs, columns=["Q", "A"])
    frame["text"] = frame["Q"]
    output = path if inplace else path.with_name("processed_" + path.name)
    frame.to_csv(output, index=False)


if __name__ == "__main__":
    args = results_parser("Extract questions from legacy CSV files").parse_args()
    for split in SPLITS:
        process_csv(result_path(args.result_dir, split))
