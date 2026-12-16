# OCTO Mobile Sentiment Analysis

<p align="center">
  <b>Indonesian Financial App Review Classification using IndoBERT</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-IndoBERT-orange" />
  <img src="https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit" />
  <img src="https://img.shields.io/badge/Model-Hugging%20Face-yellow?logo=huggingface" />
</p>

<p align="center">
  <a href="https://huggingface.co/danzaiidann/octo-sentiment-model">Model on Hugging Face</a>
  ·
  <a href="https://github.com/akmalzaidan-boop/octo-sentiment-analysis">GitHub Repository</a>
</p>

---

## Overview

**OCTO Mobile Sentiment Analysis** is a Natural Language Processing (NLP) project designed to classify user reviews of the OCTO Mobile banking application into two sentiment categories: **Positive** and **Negative**.

This project uses **IndoBERT**, a pretrained Indonesian language model, which is fine-tuned on a labeled review dataset to understand the context and sentiment of Indonesian text.

The trained model is integrated into a Streamlit web application, allowing users to enter a review and receive a sentiment prediction along with its confidence score.

## Features

- **Sentiment Classification** — Classifies text into positive or negative sentiment.
- **Indonesian Language Processing** — Uses IndoBERT, pretrained for Indonesian text.
- **Confidence Score** — Displays the model's predicted probability for the selected class.
- **Interactive Web Interface** — Provides a simple interface built with Streamlit.
- **Pretrained Model Integration** — Loads the fine-tuned model directly from Hugging Face.

## Model Information

| Component | Description |
|---|---|
| Base Model | `indobenchmark/indobert-base-p1` |
| Architecture | IndoBERT / BERT |
| Task | Binary Sentiment Classification |
| Classes | Negative (0), Positive (1) |
| Maximum Sequence Length | 128 tokens |
| Training Epochs | 3 |
| Learning Rate | 2e-5 |
| Batch Size | 16 |
| Optimizer | AdamW |

**Fine-tuned model:** [danzaiidann/octo-sentiment-model](https://huggingface.co/danzaiidann/octo-sentiment-model)

## Model Performance

The model was evaluated using a separate test dataset that was not used during training or validation.

### Evaluation Metrics

| Metric | Score |
|---|---:|
| Accuracy | **94.85%** |
| Precision (Weighted) | **94.84%** |
| Recall (Weighted) | **94.85%** |
| F1-Score (Weighted) | **94.84%** |
| Test Loss | 0.1626 |

### Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 93.28% | 96.66% | 94.94% |
| Positive | 96.53% | 93.03% | 94.75% |

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 2,776 | 96 |
| Positive | 200 | 2,671 |

The model achieved an accuracy of **94.85%** on the test dataset, indicating strong classification performance on the evaluated data.

## Project Architecture

```text
User Input
    |
    v
Streamlit Web Interface
    |
    v
Text Tokenization
(IndoBERT Tokenizer)
    |
    v
Fine-tuned IndoBERT Model
    |
    v
Softmax Probability
    |
    v
Sentiment Prediction
    |
    v
Positive / Negative + Confidence Score
```

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Model training environment |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Pretrained model and tokenizer |
| IndoBERT | Indonesian language understanding |
| Pandas | Dataset processing |
| Scikit-learn | Dataset splitting and evaluation |
| Streamlit | Web application |
| GitHub | Source code management |
| Hugging Face Hub | Model hosting |

## Project Structure

```text
octo-sentiment-analysis/
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation & Local Usage

### 1. Clone
