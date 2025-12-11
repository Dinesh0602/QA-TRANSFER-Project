# QA-Transformer-Project

Question Answering with Transformer models on the SQuAD v1.1 dataset.

This project explores **extractive QA** using Hugging Face models, with:

- Benchmark evaluation on **SQuAD v1.1**
- Comparison of **BERT-large** vs **DistilBERT (distilled SQuAD)**
- A **fine-tuned DistilBERT** model trained on a small SQuAD subset
- A tiny **custom QA test set**
- A simple **Gradio web UI** for interactive question answering

---

## 1. Task Overview

**Task:** Extractive Question Answering (QA)  
**Dataset:** [SQuAD v1.1](https://rajpurkar.github.io/SQuAD-explorer/)

Given a `context` paragraph and a `question`, the model predicts an answer **span** from the the context.  
This project:

1. Evaluates multiple QA models on SQuAD.
2. Tests them on a small custom QA dataset.
3. Fine-tunes DistilBERT and compares performance **before vs after training**.
4. Exposes a Gradio UI to interact with the models.

---

## 2. Project Structure

```text
QA-Transformer-Project/
├── app.py                       # Gradio UI for interactive QA
├── custom_eval.py               # Experiment 2: custom mini test set
├── dataset_eval.py              # Experiment 1: SQuAD dev evaluation
├── train_distilbert_squad.py    # Experiment 3: fine-tune DistilBERT on SQuAD
├── requirements.txt             # Python dependencies
└── (created at runtime)
    └── distilbert-squad-small/  # fine-tuned DistilBERT model (saved here)
```

---

## 3. Setup

### 3.1 Create and activate a virtual environment

```bash
cd QA-Transformer-Project

python -m venv .venv
source .venv/bin/activate        # on macOS/Linux
# .venv\Scripts\activate       # on Windows
```

### 3.2 Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Dependencies include:

- `transformers`
- `datasets`
- `evaluate`
- `accelerate`
- `torch`
- `gradio`
- plus utility libs (`tqdm`, etc.)

---

## 4. Scripts & How to Run

### 4.1 Experiment 3 – Fine-tune DistilBERT on SQuAD (before/after)

Fine-tune a QA head on `distilbert-base-uncased` using a **2,000-example** SQuAD train subset and evaluate on **200** dev examples.

```bash
python train_distilbert_squad.py
```

This script:

- Loads SQuAD v1.1.
- Preprocesses inputs and answer spans.
- Trains DistilBERT for **2 epochs**.
- Saves the fine-tuned model + tokenizer to:

  ```text
  ./distilbert-squad-small/
  ```

- Evaluates:

  - **Baseline**: randomly initialized QA head (untrained)
  - **Fine-tuned**: the model just trained

**Output (on 200 SQuAD dev examples):**

- Baseline DistilBERT (untrained QA head):  
  - EM = **0.0**  
  - F1 = **2.36**
- Fine-tuned DistilBERT (`./distilbert-squad-small`):  
  - EM = **47.0**  
  - F1 = **51.95**

---

### 4.2 Experiment 1 – Dataset-level comparison on SQuAD dev

Evaluate **BERT-large (SQuAD)** and **DistilBERT (distilled SQuAD)** on the first **1,000** validation examples.

```bash
# BERT-large SQuAD
python dataset_eval.py --model_key bert-large-squad --max_examples 1000

# DistilBERT (distilled SQuAD)
python dataset_eval.py --model_key distilbert-squad --max_examples 1000
```

The script uses:

- `datasets.load_dataset("squad")`
- `transformers.pipeline("question-answering")`
- `evaluate.load("squad")` (EM/F1)

**Results on 1,000 SQuAD dev examples:**

| Model                          | EM (%) | F1 (%) |
|--------------------------------|--------|--------|
| BERT-large (SQuAD)             | 92.20  | 95.26  |
| DistilBERT (distilled SQuAD)   | 82.40  | 87.26  |

---

### 4.3 Experiment 2 – Custom mini test set

A tiny custom QA dataset (3 examples) is defined in `custom_eval.py` as:

- `ex1`: Who introduced transformers? → **“Vaswani et al.”**  
- `ex2`: How much faster is DistilBERT than BERT? → **“60%”**  
- `ex3`: How many questions does SQuAD contain? → **“over 100,000”**

Run:

```bash
python custom_eval.py
```

This will:

- Evaluate both:
  - `bert-large-squad`
  - `distilbert-squad`
- Print:
  - Context, question, gold answer
  - Predicted answer + score
  - Aggregate EM/F1 over the 3 examples

**Results on custom mini test set:**

- BERT-large (SQuAD): EM = **100.0**, F1 = **100.0**
- DistilBERT (distilled SQuAD): EM = **100.0**, F1 = **100.0**

Both models exactly match the gold answers on these simple examples.

---

### 4.4 Gradio Web UI

The Gradio app allows interactive QA with multiple models.

```bash
python app.py
```

You’ll see a local URL such as:

```text
http://127.0.0.1:7860
```

The UI lets you:

- Paste a **context paragraph**
- Enter a **question**
- Choose a model:

  - `BERT-large (SQuAD)`
  - `DistilBERT (distilled SQuAD)`
  - `My fine-tuned DistilBERT` (from `./distilbert-squad-small`)

- View the predicted answer and confidence score.

This demonstrates how the models behave qualitatively on arbitrary text.

---

## 5. Summary of Results

**1. Off-the-shelf SQuAD models (1,000 dev examples):**

- BERT-large (SQuAD): **92.20 EM / 95.26 F1**
- DistilBERT (distilled SQuAD): **82.40 EM / 87.26 F1**

> BERT-large is more accurate but heavier; DistilBERT is smaller and faster with slightly lower performance.

**2. Custom mini test set (3 handcrafted QA pairs):**

- Both BERT-large and DistilBERT achieve **100% EM / 100% F1**

> On simple factual questions with short contexts, both models perform perfectly.

**3. Fine-tuning DistilBERT on a small SQuAD subset (2,000 train / 200 dev):**

- Untrained DistilBERT QA head: **0.0 EM / 2.36 F1**
- Fine-tuned DistilBERT: **47.0 EM / 51.95 F1**

> Fine-tuning dramatically improves performance, even though it still does not match the fully SQuAD-finetuned HF checkpoints.

---

## 6. Notes & Extensions

Possible extensions/future work:

- Evaluate the fine-tuned DistilBERT on the **full** dev set (10k examples).
- Compare against additional models (e.g., RoBERTa, DeBERTa QA).
- Use more training data (full SQuAD) and tune hyperparameters.
- Add support for **multi-model ensemble** in the Gradio app.

---

## 7. Acknowledgements

- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Hugging Face Datasets](https://github.com/huggingface/datasets)
- [SQuAD v1.1 Dataset](https://rajpurkar.github.io/SQuAD-explorer/)
- Gradio for the quick web UI.
