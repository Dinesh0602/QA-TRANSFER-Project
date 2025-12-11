from transformers import pipeline
import evaluate

from dataset_eval import MODEL_MAP  # reuse mapping from previous file


custom_examples = [
    {
        "id": "ex1",
        "context": (
            "Transformers were introduced by Vaswani et al. in 2017. "
            "They rely entirely on self-attention mechanisms."
        ),
        "question": "Who introduced transformers?",
        "answers": {"text": ["Vaswani et al."], "answer_start": [29]},
    },
    {
        "id": "ex2",
        "context": (
            "DistilBERT is a smaller, faster version of BERT developed by Hugging Face. "
            "It is 40% smaller and 60% faster while retaining over 95% of BERT's performance."
        ),
        "question": "How much faster is DistilBERT than BERT?",
        "answers": {"text": ["60%"], "answer_start": [102]},
    },
    {
        "id": "ex3",
        "context": (
            "The Stanford Question Answering Dataset, or SQuAD, is a reading comprehension dataset. "
            "It contains over 100,000 questions posed by crowdworkers on Wikipedia articles."
        ),
        "question": "How many questions does SQuAD contain?",
        "answers": {"text": ["over 100,000"], "answer_start": [104]},
    },
]


def run_custom_eval(model_key: str):
    model_name = MODEL_MAP[model_key]
    qa_pipe = pipeline("question-answering", model=model_name, tokenizer=model_name)
    metric = evaluate.load("squad")

    predictions = []
    references = []

    print(f"\n=== {model_key} ({model_name}) ===")
    for ex in custom_examples:
        out = qa_pipe(question=ex["question"], context=ex["context"])

        print("\nID:", ex["id"])
        print("Question:", ex["question"])
        print("Context:", ex["context"])
        print("Gold answer:", ex["answers"]["text"][0])
        print(f"Predicted: {out['answer']} (score={out['score']:.3f})")

        predictions.append({"id": ex["id"], "prediction_text": out["answer"]})
        references.append({"id": ex["id"], "answers": ex["answers"]})

    scores = metric.compute(predictions=predictions, references=references)
    print("\nAggregate scores on custom set:")
    print(scores)


if __name__ == "__main__":
    for key in ["bert-large-squad", "distilbert-squad"]:
        run_custom_eval(key)
