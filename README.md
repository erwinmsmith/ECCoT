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

### Prerequisites
- Python 3.7+
- PyTorch
- Transformers
- Sentence-BERT
- NumPy
- Matplotlib

### Installation
1. Clone the repository:
```bash
git clone https://github.com/yourusername/ECCoT.git
cd ECCoT
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

### Dataset Preparation
The framework is evaluated on three benchmark datasets:
- ANLI (Adversarial Natural Language Inference)
- SVAMP (Simple Variations on Arithmetic Math Word Problems)
- CommonQA (Commonsense Question Answering)

Place the datasets in the `data/` directory.

## Usage

### Running the Framework
Execute the following scripts in order:

1. Data processing:
```bash
python dataprocess.py
```

2. Main training:
```bash
python main_en.py
```

3. Reasoning quality assessment:
```bash
python reqa.py
```

4. Build chain of thought:
```bash
python buildcot.py
```

5. Build reasoning chains:
```bash
python buildcotreason.py
```

6. Build sentences:
```bash
python buildsentence.py
```

7. Fine-tune BERT:
```bash
python fbert.py
```

8. BERT fine-tuning:
```bash
python bert_ft.py
```

9. BERT embedding:
```bash
python bert_emb.py
```

10. Read numpy files:
```bash
python read_np.py
```

11. Build JSON files:
```bash
python buildjson.py
```

12. LLaMA factory fine-tuning:
```bash
python llamafactory.py
```

## Experimental Results

The following tables give the authors’ corrections to [Tables 2–5 of the original paper](https://arxiv.org/pdf/2506.19599v1#page=6).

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
