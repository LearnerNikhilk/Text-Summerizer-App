# Text Summarizer App

A text summarization web app built with a T5 transformer (Hugging Face)
and deployed on Streamlit Cloud.

**Live app:** https://text-summerizer-app-12.streamlit.app/

## What it does
Paste long text or dialogue and get a concise abstractive summary.
Input is cleaned (HTML tags, extra whitespace, line breaks removed),
tokenized to 512 tokens, and summarized with beam search
(`num_beams=4`, configurable summary length).

## Tech stack
- Python, Streamlit (UI + deployment)
- Hugging Face Transformers — T5 (`t5-small`)
- PyTorch
- FastAPI version also included (`fastapi_app.py` + `index.html`)

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure
- `app.py` — Streamlit app (deployed)
- `fastapi_app.py` — FastAPI backend version with `/summarize/` endpoint
- `index.html` — frontend for the FastAPI version
- `requirements.txt` — dependencies for Streamlit Cloud

## Author
Nikhil Kushwaha — B.Tech CSE (Data Science), LNCT Excellence, Bhopal
- GitHub: https://github.com/LearnerNikhilk
- LinkedIn: https://www.linkedin.com/in/nikhil-kushwaha-192bb7283/
- Portfolio: https://learnernikhilk.github.io/
