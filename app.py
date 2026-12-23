"""Text Summarizer — Streamlit app using a T5 transformer.

Paste long text/dialogue and get a concise summary. The model loads
lazily and is cached, so the page renders instantly and the first
summarization triggers the one-time model download.
"""

import re

import streamlit as st

MODEL_NAME = "t5-small"  # public checkpoint; local fine-tuned weights can replace this


def clean_data(text: str) -> str:
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    return text.strip().lower()


@st.cache_resource(show_spinner="Loading summarization model (first run only)...")
def load_model():
    import torch
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
    model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def summarize_dialogue(dialogue: str, max_length: int = 150) -> str:
    import torch

    tokenizer, model, device = load_model()
    text = "summarize: " + clean_data(dialogue)
    inputs = tokenizer(
        text,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
        )
    return tokenizer.decode(targets[0], skip_special_tokens=True)


def main() -> None:
    st.set_page_config(page_title="Text Summarizer", page_icon="📝")
    st.title("📝 Text Summarizer")
    st.subheader("using Hugging Face Transformer (T5)")
    st.write("Write or paste your content below for quick summarization.")

    dialogue = st.text_area(
        "Enter your content here...",
        height=200,
        placeholder="Paste a long paragraph, article, or dialogue...",
    )
    max_length = st.slider("Summary length (max tokens)", 40, 250, 150)

    if st.button("Summarize", type="primary"):
        if not dialogue.strip():
            st.warning("Please enter some text first.")
            return
        with st.spinner("Processing..."):
            try:
                summary = summarize_dialogue(dialogue, max_length=max_length)
            except Exception as exc:  # never crash the page on model errors
                st.error(f"Summarization failed: {exc.__class__.__name__}: {exc}")
                return
        st.subheader("Content Summary")
        st.success(summary)
        st.caption(
            f"Original: {len(dialogue.split())} words → "
            f"Summary: {len(summary.split())} words"
        )


if __name__ == "__main__":
    main()
