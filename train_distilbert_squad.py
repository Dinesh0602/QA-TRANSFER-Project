# train_distilbert_squad.py

import numpy as np
from dataclasses import dataclass

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    default_data_collator,
)
import evaluate


MODEL_CHECKPOINT = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 384


def load_small_squad(train_size=2000, eval_size=500):
    raw = load_dataset("squad")
    train = raw["train"].select(range(train_size))
    eval_ds = raw["validation"].select(range(eval_size))
    return train, eval_ds


def prepare_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT, use_fast=True)
    return tokenizer


def preprocess_train_examples(examples, tokenizer):
    questions = [q.strip() for q in examples["question"]]

    tokenized = tokenizer(
    questions,
    examples["context"],
    truncation="only_second",
    max_length=MAX_LENGTH,
    padding="max_length",          
    return_offsets_mapping=True,
)


    start_positions = []
    end_positions = []

    for i, offsets in enumerate(tokenized["offset_mapping"]):
        answer = examples["answers"][i]
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])

        sequence_ids = tokenized.sequence_ids(i)

        # Find context span in the tokenized sequence
        context_start = 0
        while sequence_ids[context_start] != 1:
            context_start += 1
        context_end = len(sequence_ids) - 1
        while sequence_ids[context_end] != 1:
            context_end -= 1

        # If the answer is not fully inside the context span, default to CLS token (0)
        if not (offsets[context_start][0] <= start_char and offsets[context_end][1] >= end_char):
            start_positions.append(0)
            end_positions.append(0)
            continue

        # Move start_token until we pass start_char, then step back
        start_token = context_start
        while start_token <= context_end and offsets[start_token][0] <= start_char:
            start_token += 1
        start_token -= 1

        # Move end_token until we go before end_char, then step forward
        end_token = context_end
        while end_token >= context_start and offsets[end_token][1] >= end_char:
            end_token -= 1
        end_token += 1

        start_positions.append(start_token)
        end_positions.append(end_token)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    tokenized.pop("offset_mapping")

    return tokenized


@dataclass
class QAConfig:
    learning_rate: float = 3e-5
    batch_size: int = 8
    num_epochs: int = 2


def main():
    train_ds, eval_ds = load_small_squad()
    tokenizer = prepare_tokenizer()

    train_processed = train_ds.map(
        lambda ex: preprocess_train_examples(ex, tokenizer),
        batched=True,
        remove_columns=train_ds.column_names,
    )
    eval_processed = eval_ds.map(
        lambda ex: preprocess_train_examples(ex, tokenizer),
        batched=True,
        remove_columns=eval_ds.column_names,
    )

    model = AutoModelForQuestionAnswering.from_pretrained(MODEL_CHECKPOINT)

    cfg = QAConfig()
    # IMPORTANT: no evaluation_strategy / save_strategy here
    args = TrainingArguments(
        output_dir="./distilbert-squad-small",
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        num_train_epochs=cfg.num_epochs,
        weight_decay=0.01,
        logging_steps=50,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_processed,
        eval_dataset=eval_processed,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
    )

    print("Training DistilBERT QA head on small SQuAD subset...")
    trainer.train()

    print("Saving model and tokenizer...")
    trainer.save_model("./distilbert-squad-small")
    tokenizer.save_pretrained("./distilbert-squad-small")

    # --- Before/after evaluation ---
    print("\nEvaluating before/after fine-tuning with SQuAD metric...")
    squad_metric = evaluate.load("squad")

    from transformers import pipeline

    # Baseline: model with freshly initialized QA head
    base_model_pipe = pipeline(
        "question-answering",
        model=AutoModelForQuestionAnswering.from_pretrained(MODEL_CHECKPOINT),
        tokenizer=tokenizer,
    )

    # Fine-tuned model we just saved
    tuned_pipe = pipeline(
        "question-answering",
        model="./distilbert-squad-small",
        tokenizer=tokenizer,
    )

    eval_subset = eval_ds.select(range(200))
    predictions_base = []
    predictions_tuned = []
    references = []

    for ex in eval_subset:
        context = ex["context"]
        question = ex["question"]
        qid = ex["id"]

        out_base = base_model_pipe(question=question, context=context)
        out_tuned = tuned_pipe(question=question, context=context)

        references.append({"id": qid, "answers": ex["answers"]})
        predictions_base.append({"id": qid, "prediction_text": out_base["answer"]})
        predictions_tuned.append({"id": qid, "prediction_text": out_tuned["answer"]})

    base_scores = squad_metric.compute(predictions=predictions_base, references=references)
    tuned_scores = squad_metric.compute(predictions=predictions_tuned, references=references)

    print("\nBaseline (untrained QA head) scores:", base_scores)
    print("Fine-tuned DistilBERT scores:", tuned_scores)


if __name__ == "__main__":
    main()
