"""Generate topic explanations once, using training questions only."""
from reqa import read_frame, result_path, results_parser


def clean_text(text):
    return " ".join(text.split())


def local_client():
    from ollama import Client
    return Client(host="http://127.0.0.1:11434")


def generate(client, prompt, model="llama3.3"):
    response = client.chat(model=model, messages=[{"role": "user", "content": prompt}],
                           options={"temperature": 0.6, "num_predict": 1024})
    content = clean_text(response.message.content)
    if not content:
        raise ValueError("Ollama returned an empty response")
    return content


def get_topic_summary(topic_label, texts, client, batch_size=1000):
    summaries = []
    for i in range(0, len(texts), batch_size):
        questions = "\n".join(texts[i:i + batch_size])
        prompt = (f"Briefly summarize the theme of topic {topic_label}. "
                  "Describe the common topic without answering individual questions.\n"
                  f"Questions:\n{questions}")
        summaries.append(generate(client, prompt))
    return " ".join(summaries)


def build_summaries(directory, client):
    train = read_frame(result_path(directory, "train"))
    summaries = {
        topic: get_topic_summary(topic, group["Q"].tolist(), client)
        for topic, group in train.groupby("topic_label")
    }
    for split in ("train", "val"):
        path = result_path(directory, split)
        df = train if split == "train" else read_frame(path)
        stale = [c for c in df if c == "reason" or c.startswith(("reason_sentence_", "emb_"))]
        df = df.drop(columns=stale)
        # Topics absent from training assignments can still have learned top words.
        df["topic_explanation"] = df["topic_label"].map(summaries).fillna(df["topic_top_words"])
        df.to_csv(path, index=False)


if __name__ == "__main__":
    args = results_parser(__doc__).parse_args()
    build_summaries(args.result_dir, local_client())
