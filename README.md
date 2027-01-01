# ECCoT: Enhancing Effective Cognition via Chain of Thought in Large Language Models(Accepted by CogSci2025)

## Project Overview
This repository contains the implementation of ECCoT (End-to-End Cognitive Chain of Thought Validation Framework), a framework designed to enhance the effective cognition capabilities of large language models (LLMs) by generating reliable thought chains. ECCoT addresses the challenges of reliability and interpretability in LLMs through structured reasoning chains and validation mechanisms.

![ECCoT Framework](src/FrameworkECCoT.png)

## Key Features
- **End-to-End Reasoning Chain Validation**: Evaluates and refines reasoning chains in LLMs to improve interpretability and trustworthiness.
- **Markov Random Field-Embedded Topic Model (MRF-ETM)**: Identifies latent topic distributions in large-scale data for topic-aware chain-of-thought generation.
- **Causal Sentence-BERT (CSBert)**: Enhances causal relationship embedding to ensure the causality of reasoning chains.
- **Structured Ordering Statistics**: Filters ineffective reasoning chains to improve model performance.

## Technical Architecture
The ECCoT framework consists of several key components:
1. **Topic Recognition**: Uses MRF-ETM to identify topics and keywords in input texts.
![MRF-ETM Framework](src/MRF-ETM.png)
2. **Topic Explanation**: Generates explanations based on recognized topics.
3. **Thought Cognition**: Creates reasoning chains based on topic-conditioned information and embedding.
![emb Framework](src/CSBert.png)
4. **Effective Cognition**: Validates and filters effective cognitive processes using a rank framework.
![Rank Framework](src/RankFramework.png)

## Getting Started

Use Python 3.9 or newer. The topic model runs on CPU or CUDA. Teacher generation requires an Ollama server on the local machine with `llama3.3`. The optional sentence encoder uses `bert-base-uncased` by default.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use a stub teacher and a small, randomly initialized BERT. They run offline after installation. The published results below have not been rerun with this branch.

## Usage

### Prepare independent splits

Supply separate train, development and test files. The loader checks for overlapping questions and duplicate IDs within a split. It accepts JSON arrays or JSON Lines, and the original CommonQA text format.

| Dataset | Input fields | Label |
| --- | --- | --- |
| ANLI | `context`, `hypothesis` | `label` |
| SVAMP | `Body`, `Question` | `Answer` |
| CommonQA | `question.stem`, `question.choices` | `answerKey` |
| Preformatted | `Q`, `task` (anli, svamp or commonqa) | `A` |

Use persistent question IDs when available. The loader falls back to split and row number. Train and development rows need labels. Test labels are optional. For SVAMP, provide your actual splits. The loader does not create a test set from the development file.

Start with a fresh results directory. Older topic assignments and explanations may have used held-out answers. Each command accepts `--result-dir` (default `Common_result`).

```bash
python main_en.py --train Common/train.txt --dev Common/dev.txt --test Common/test.txt
python buildcot.py
python buildcotreason.py
python buildjson.py
```

The topic model fits its vocabulary on training questions. Use `--stopwords PATH` to specify a word list or `--word-vectors PATH` to build optional MRF edges from a Numberbatch bzip2 file. The teacher summarizes training questions once per topic and generates reasoning for the train and development splits. Test questions bypass the teacher.

### Student inputs and evaluation

- `train_val_output.json` retains its original filename and contains **training rows only**.
- `val_output.json` and `test_output.json` contain IDs, instructions, questions and blank output fields.
- `val_references.jsonl` and `test_references.jsonl` keep the answer keys separate. Use the development key for validation and the test key only for scoring.

Run student fine-tuning and prediction separately with your own model configuration. Preserve the IDs in a predictions JSONL file with one extracted `answer` per ID. For example, a prediction line can be `{"id":"item-1","answer":"B"}`.

```bash
python evaluate.py Common_result/test_references.jsonl predictions.jsonl
```

The scorer checks that IDs match exactly, then reports counts and exact-match accuracy after trimming whitespace. Use `--numeric` for equivalent decimal answers such as `3` and `3.0`. An unlabeled test set cannot be scored locally.

To evaluate reasoning, supply an independent reference text and a generated text in the `reason` field of the respective files, then pass `--reasoning`. The scorer uses lowercase English alphanumeric tokens, unsmoothed corpus BLEU-4 and the mean per-example F1 for ROUGE-1, ROUGE-2 and ROUGE-L on a 0–100 scale. ROUGE-L uses the longest common subsequence. These are explicit settings for new runs. An answer key alone cannot reproduce Table 3.

### Optional training diagnostics

```bash
python buildsentence.py
python fbert.py
python bert_ft.py
python bert_emb.py
python read_np.py
```

The sentence encoder pairs reasoning with a different question to construct negatives within each split. It uses development loss for early stopping. Only training rows enter the answer-based similarity report `common_train_data_cos.csv`. The report does not automatically filter the student training file.

## Experimental Results

The following tables give the corrections to [Tables 2–5 of the original paper](https://arxiv.org/pdf/2506.19599v1#page=6).

### Table 2 — Accuracy by method (%)

| Method              |      ANLI |     SVAMP |  CommonQA |
| :------------------ | --------: | --------: | --------: |
| Step by Step        |     69.69 |     78.16 |     71.71 |
| Curation            |     67.40 |     76.70 |     79.28 |
| Expansion           |     66.72 |     78.16 |     78.62 |
| Feedback            |     66.11 |     75.73 |     77.63 |
| Self-Knowledge      |     63.36 |     63.59 |     67.76 |
| Vanilla Fine-tuning |     64.58 |     64.08 |     64.58 |
| **ECCoT**           | **72.21** | **92.72** | **86.51** |

### Table 3 — Cognitive process effectiveness

| Dataset  | Method         | BLEU-4 | ROUGE-1 | ROUGE-2 | ROUGE-L |
| :------- | :------------- | -----: | ------: | ------: | ------: |
| ANLI     | Step by Step   |  74.01 |   93.58 |   84.32 |   93.58 |
| ANLI     | Curation       |  73.80 |   93.39 |   84.12 |   93.39 |
| ANLI     | Expansion      |  73.73 |   93.34 |   84.06 |   93.34 |
| ANLI     | Feedback       |  73.68 |   93.29 |   84.01 |   93.29 |
| ANLI     | Self-Knowledge |  73.43 |   93.07 |   83.77 |   93.07 |
| ANLI     | **ECCoT**      |  74.24 |   93.78 |   84.54 |   93.78 |
| SVAMP    | Step by Step   |  79.59 |   92.38 |   83.75 |   92.38 |
| SVAMP    | Curation       |  79.32 |   92.29 |   83.56 |   92.29 |
| SVAMP    | Expansion      |  79.59 |   92.38 |   83.75 |   92.38 |
| SVAMP    | Feedback       |  79.13 |   92.23 |   83.43 |   92.23 |
| SVAMP    | Self-Knowledge |  76.81 |   91.47 |   81.81 |   91.47 |
| SVAMP    | **ECCoT**      |  82.35 |   93.29 |   85.70 |   93.29 |
| CommonQA | Step by Step   |  70.90 |   84.50 |   73.50 |   84.50 |
| CommonQA | Curation       |  71.65 |   85.15 |   74.22 |   85.15 |
| CommonQA | Expansion      |  71.59 |   85.10 |   74.15 |   85.10 |
| CommonQA | Feedback       |  71.49 |   85.01 |   74.06 |   85.01 |
| CommonQA | Self-Knowledge |  70.52 |   84.15 |   73.12 |   84.15 |
| CommonQA | **ECCoT**      |  72.36 |   85.78 |   74.91 |   85.78 |

### Table 4 — Accuracy with individual modules removed (%)

| Removed module |  ANLI | SVAMP | CommonQA |
| :------------- | ----: | ----: | -------: |
| Rank           | 68.55 | 72.82 |    80.70 |
| Topic Model    | 70.23 | 87.38 |    81.80 |
| Causal BERT    | 69.24 | 90.29 |    79.50 |

### Table 5 — Accuracy by student model (%)

| Student model |  ANLI | SVAMP | CommonQA |
| :------------ | ----: | ----: | -------: |
| Llama2-7B     | 72.14 | 89.81 |    85.75 |
| Llama3.1-8B   | 72.21 | 92.72 |    86.51 |
| Llama2-13B    | 76.95 | 94.17 |    89.14 |

## References
For more details about the methodology and experimental setup, please refer to the original paper:
```
ECCoT: A Framework for Enhancing Effective Cognition via Chain of Thought in Large Language Models
Anonymous CogSci submission
```




## Contact
For questions or feedback, please contact 1262214827@qq.com.

---
