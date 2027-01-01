"""Score ID-aligned exports. Accuracy and reasoning use separate fields."""
import argparse
from collections import Counter
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re


def load_records(path):
    result = {}
    with Path(path).open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            obj = json.loads(line)
            uid = obj.get("id")
            if not isinstance(uid, (str, int)) or not str(uid).strip():
                raise ValueError(f"{path}:{i}: missing ID")
            if str(uid) in result:
                raise ValueError(f"{path}:{i}: duplicate ID {uid}")
            result[str(uid)] = obj
    if not result:
        raise ValueError(f"{path}: empty file")
    return result


def ngram_counts(tokens, n):
    return Counter(zip(*(tokens[i:] for i in range(n))))


def lcs_length(x, y):
    if len(y) > len(x):
        x, y = y, x
    row = [0] * (len(y) + 1)
    for left in x:
        diagonal = 0
        for j, right in enumerate(y, 1):
            previous = row[j]
            row[j] = diagonal + 1 if left == right else max(row[j-1], previous)
            diagonal = previous
    return row[-1]


def f1(matches, counts):
    return 2 * matches / counts if counts else 0.0


def reason_tokens(record):
    value = record.get("reason")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing reason for ID {record['id']}. Supply a separate reference and prediction.")
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    if not tokens:
        raise ValueError(f"No English tokens for ID {record['id']}")
    return tokens


def same_answer(reference, prediction, numeric):
    a, b = str(reference).strip(), str(prediction).strip()
    if not numeric:
        return a == b
    try:
        target = Decimal(a)
        if not target.is_finite():
            raise ValueError("Non-finite reference")
    except InvalidOperation:
        raise ValueError(f"Invalid numeric reference {a!r}") from None
    try:
        value = Decimal(b)
        return value.is_finite() and value == target
    except InvalidOperation:
        return False


def evaluate(references, predictions, reasoning=False, numeric=False):
    missing = references.keys() - predictions.keys()
    extra = predictions.keys() - references.keys()
    if missing or extra or not references:
        raise ValueError(f"ID mismatch: {len(missing)} missing, {len(extra)} extra")
    correct = 0
    totals = Counter()
    matches, counts = [0] * 4, [0] * 4
    nref = npred = 0
    for uid, ref in references.items():
        pred = predictions[uid]
        a, b = ref.get("answer"), pred.get("answer")
        if a is None or not str(a).strip() or b is None:
            raise ValueError(f"Missing reference or predicted answer for ID {uid}")
        correct += same_answer(a, b, numeric)
        if not reasoning:
            continue
        x, y = reason_tokens(ref), reason_tokens(pred)
        nref += len(x)
        npred += len(y)
        for i in range(4):
            ref_ngrams, pred_ngrams = ngram_counts(x, i+1), ngram_counts(y, i+1)
            overlap = sum((ref_ngrams & pred_ngrams).values())
            candidate_count = sum(pred_ngrams.values())
            if i < 2:
                totals[f"ROUGE-{i+1}"] += f1(overlap, sum(ref_ngrams.values()) + candidate_count)
            matches[i] += overlap
            counts[i] += candidate_count
        totals["ROUGE-L"] += f1(lcs_length(x, y), len(x) + len(y))
    size = len(references)
    result = {"n": size, "correct": correct, "accuracy": 100 * correct / size}
    if reasoning:
        # Unsmoothed corpus BLEU-4, one reference per item, no effective-order shortcut.
        bleu = 0.0
        if all(matches):
            precision = sum(math.log(m / n) for m, n in zip(matches, counts)) / 4
            bleu = math.exp(min(0, 1 - nref / npred) + precision)
        result["BLEU-4"] = 100 * bleu
        result.update({name: 100 * total / size for name, total in totals.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--reasoning", action="store_true", help="Score separate 'reason' fields")
    parser.add_argument("--numeric", action="store_true", help="Compare decimal answers, e.g. 2 and 2.0")
    args = parser.parse_args()
    if args.references.samefile(args.predictions):
        parser.error("References and predictions must be separate files")
    try:
        scores = evaluate(load_records(args.references), load_records(args.predictions),
                          args.reasoning, args.numeric)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
