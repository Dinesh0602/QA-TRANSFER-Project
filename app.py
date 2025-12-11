import gradio as gr
from transformers import pipeline

MODEL_CHOICES = {
    "BERT-large (SQuAD)": "google-bert/bert-large-uncased-whole-word-masking-finetuned-squad",
    "DistilBERT (distilled SQuAD)": "distilbert/distilbert-base-uncased-distilled-squad",
    # Replace this path with your own fine-tuned model directory if you ran training:
    "My fine-tuned DistilBERT": "./distilbert-squad-small",
}

# Lazy-load pipelines so the UI starts quickly
_pipes = {}


def get_pipe(model_label: str):
    if model_label not in _pipes:
        model_id = MODEL_CHOICES[model_label]
        _pipes[model_label] = pipeline("question-answering", model=model_id, tokenizer=model_id)
    return _pipes[model_label]


def answer_question(question, context, model_label):
    if not question or not context:
        return "Please provide both a question and a context."

    qa = get_pipe(model_label)
    out = qa(question=question, context=context)

    return (
        f"**Answer:** {out['answer']}\n\n"
        f"**Confidence:** {out['score']:.3f}\n\n"
        f"**Start / end token indices:** {out.get('start')}, {out.get('end')}"
    )


def build_ui():
    with gr.Blocks(title="Extractive Question Answering") as demo:
        gr.Markdown(
            "# 🧠 Extractive Question Answering\n"
            "Paste a context paragraph, ask a question, and compare different transformer models."
        )

        with gr.Row():
            with gr.Column(scale=2):
                context = gr.Textbox(
                    label="Context",
                    lines=12,
                    placeholder="Paste a paragraph here...",
                )
            with gr.Column(scale=1):
                question = gr.Textbox(
                    label="Question",
                    placeholder="What do you want to know?",
                )
                model_label = gr.Radio(
                    choices=list(MODEL_CHOICES.keys()),
                    value="DistilBERT (distilled SQuAD)",
                    label="Model",
                )
                submit = gr.Button("Get answer")

        output = gr.Markdown(label="Model prediction")

        submit.click(
            fn=answer_question,
            inputs=[question, context, model_label],
            outputs=output,
        )

        return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch()
