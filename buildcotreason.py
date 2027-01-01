"""Generate teacher reasoning for training and validation without answer keys."""
from buildcot import generate, local_client
from reqa import read_frame, result_path, results_parser


def call_local_ollama(prompt, client, model_name="llama3.3"):
    return generate(client, prompt, model_name)


def build_reasons(directory, client):
    for split in ("train", "val"):
        path = result_path(directory, split)
        df = read_frame(path)
        reasons = []
        for question, explanation in zip(df["Q"], df["topic_explanation"]):
            if not question.strip() or not explanation.strip():
                raise ValueError(f"{path}: missing question or topic explanation")
            prompt = (f"Question: {question}\nTopic explanation: {explanation}\n"
                      "Analyze the question step by step. Be accurate, logical and concise.")
            reasons.append(call_local_ollama(prompt, client))
        # Do not turn API errors into training examples or leave stale sentence vectors.
        stale = [c for c in df if c.startswith(("reason_sentence_", "emb_"))]
        df = df.drop(columns=stale)
        df["reason"] = reasons
        df.to_csv(path, index=False)


if __name__ == "__main__":
    args = results_parser(__doc__).parse_args()
    build_reasons(args.result_dir, local_client())
