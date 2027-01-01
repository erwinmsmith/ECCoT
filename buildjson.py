"""Export supervised training examples and independent, answer-free prediction inputs."""
import csv
import json

from reqa import SPLITS, result_path, results_parser

INSTRUCTIONS = {
    "anli": "Explain your reasoning and answer entailment, neutral or contradiction.",
    "svamp": "Explain your calculation and give the numerical answer.",
    "commonqa": "Please select the most correct option.",
}


def read_csv(file_path):
    with open(file_path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def process_data(data_list, *, training=False):
    examples = []
    for row in data_list:
        example = {
            "instruction": INSTRUCTIONS[row.get("task", "commonqa")],
            "input": row["Q"],
            "output": "",
        }
        if training:
            if not row["reason"].strip() or not row["A"].strip():
                raise ValueError("Missing training reasoning or answer")
            example["output"] = f"because {row['reason']}, so the answer is {row['A']}"
        else:
            example["id"] = row["id"]
        examples.append(example)
    return examples


def save_to_json(data, file_name):
    with open(file_name, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def export(directory):
    for split in SPLITS:
        rows = read_csv(result_path(directory, split))
        data = process_data(rows, training=split == "train")
        # Preserve the existing filename, but never fold validation rows into training.
        filename = "train_val_output.json" if split == "train" else f"{split}_output.json"
        save_to_json(data, directory / filename)


if __name__ == "__main__":
    args = results_parser(__doc__).parse_args()
    export(args.result_dir)
