import argparse
from tqdm import tqdm

from datasets import load_dataset
from transformers import pipeline
import evaluate


MODEL_MAP = {
    "bert-large-squad": "google-bert/bert-large-uncased-whole-word-masking-finetuned-squad",
    "distilbert-squad": "distilbert/distilbert-base-uncased-distilled-squad",
}


def evaluate_model(model_key: str, max_examples: int = 1000):
    model_name = MODEL_MAP[model_key]
    print(f"Evaluating {model_key} -> {model_name}")

    qa_pipe = pipeline("question-answering", model=model_name, tokenizer=model_name)

    squad = load_dataset("squad")
    dev = squad["validation"]

    if max_examples is not None:
        dev = dev.select(range(min(max_examples, len(dev))))

    metric = evaluate.load("squad")

    predictions = []
    references = []

    for ex in tqdm(dev, desc="Running QA"):
        context = ex["context"]
        question = ex["question"]
        qid = ex["id"]

        out = qa_pipe(question=question, context=context)

        predictions.append(
            {
                "id": qid,
                "prediction_text": out["answer"],
            }
        )
        references.append(
            {
                "id": qid,
                "answers": ex["answers"],
            }
        )

    scores = metric.compute(predictions=predictions, references=references)
    print(f"Results for {model_key}:")
    for k, v in scores.items():
        print(f"  {k}: {v:.2f}")

    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_key", type=str, choices=list(MODEL_MAP.keys()), required=True)
    parser.add_argument("--max_examples", type=int, default=1000)
    args = parser.parse_args()

    evaluate_model(args.model_key, args.max_examples)


if __name__ == "__main__":
    main()
