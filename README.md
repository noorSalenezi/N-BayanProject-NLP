# Bayan: Bilingual Citizen-Feedback Intelligence

Final project for **Natural Language Processing with Transformers**, SDAIA Academy.
https://github.com/SDAIAAcademy

**By:** Noor Alenezi

## Project Overview

Bayan turns unstructured citizen messages in Arabic and English into structured cases. For each message it masks personal information, predicts the topic and sentiment, extracts named entities, and retrieves similar past cases. The notebook also demonstrates extractive question answering on a short service document.

## Problem Description

Government entities receive feedback in Modern Standard Arabic, several Arabic dialects, and English. The messages are unstructured, may contain personal information, and are slow and inconsistent to sort by hand.

- **Input:** a free-text message in Arabic or English
- **Output:** JSON with the masked text, topic, sentiment, entities, and similar cases

## Dataset

The course-provided Bayan feedback dataset (`bayan_feedback.csv`). **It is not included in this repository** because it contains citizen messages.

| Stage | Rows |
|---|---|
| Loaded (1 malformed row skipped) | 17,523 |
| After cleaning and de-duplication | 11,649 |
| Train / validation / test | 8,257 / 1,687 / 1,705 |

- Rows with a missing text, topic, or sentiment were removed.
- Identical texts with conflicting labels were removed. One copy of every other repeated text was kept.
- The split is grouped by `citizen_id`, so messages from one citizen never appear in more than one split.

## Models Used

| Component | Model |
|---|---|
| Baseline classifiers | TF-IDF + LinearSVC |
| Topic and sentiment classifiers | `bert-base-multilingual-cased`, fine-tuned (2 epochs, batch size 8, learning rate 2e-5) |
| Dialect-aware topic classifier | Same model, with Gulf training examples duplicated |
| Named entity recognition | `Davlan/xlm-roberta-base-ner-hrl` (pretrained) |
| Embeddings | `paraphrase-multilingual-MiniLM-L12-v2` |
| Re-ranking | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Question answering | `deepset/xlm-roberta-base-squad2` (pretrained) |

## Workflow

```text
Citizen message
  -> Preprocessing and PII masking
  -> Topic classification, sentiment analysis, NER
  -> Semantic search (FAISS, top 20)
  -> Cross-encoder re-ranking (top 5)
  -> Structured JSON response
```

Preprocessing normalizes Unicode and Arabic digits, removes tatweel and extra spaces, and masks emails, Saudi mobile numbers, and national IDs. The same function is used for training, search, and inference.

## Results and Evaluation

Held-out test set (1,705 messages):

| Task | Model | Accuracy | Macro-F1 |
|---|---|---|---|
| Topic | TF-IDF + SVM | 0.783 | 0.782 |
| Topic | **BERT** | **0.883** | **0.882** |
| Sentiment | TF-IDF + SVM | 0.876 | 0.874 |
| Sentiment | **BERT** | **0.903** | **0.900** |

BERT per-class results on the test set:

| Topic | Precision | Recall | F1 | Messages |
|---|---|---|---|---|
| account_access | 0.850 | 0.830 | 0.840 | 171 |
| appointments | 0.936 | 0.874 | 0.904 | 302 |
| billing | 0.801 | 0.929 | 0.860 | 238 |
| digital_services | 0.866 | 0.833 | 0.849 | 186 |
| outage | 0.931 | 0.885 | 0.907 | 182 |
| permits | 0.955 | 0.857 | 0.904 | 224 |
| transport | 0.858 | 0.931 | 0.893 | 188 |
| waste | 0.879 | 0.916 | 0.897 | 214 |
| **Macro average** | **0.884** | **0.882** | **0.882** | 1,705 |

| Sentiment | Precision | Recall | F1 | Messages |
|---|---|---|---|---|
| negative | 0.904 | 0.931 | 0.917 | 752 |
| neutral | 0.908 | 0.863 | 0.885 | 517 |
| positive | 0.893 | 0.901 | 0.897 | 436 |
| **Macro average** | **0.902** | **0.898** | **0.900** | 1,705 |

Gulf dialect slice, topic task (421 messages):

| Model | Macro-F1 |
|---|---|
| BERT | 0.884 |
| Dialect-aware BERT | 0.890 |

- BERT improved topic Macro-F1 by 10.0 points and sentiment Macro-F1 by 2.6 points.
- BERT misclassified 199 of 1,705 topics. The main pattern is over-predicting `billing`: four of the five most common confusions (42 errors) were messages wrongly assigned to it, and it has the lowest precision (0.801).
- The dialect-aware model gained 0.6 points on Gulf messages. The gain is too small to be conclusive without further testing.
- **Search:** for one sample query, 3 of the top 5 results were relevant both before and after re-ranking.
- **NER:** in one sample sentence, the model found the person and locations but tagged "الرياض" as a location instead of recognising "أمانة الرياض" as an organization.
- **QA:** the model answered the answerable question and abstained on the unanswerable one.

## Technologies Used

Python, Google Colab (GPU), PyTorch, Hugging Face Transformers and Datasets, Sentence-Transformers, FAISS, scikit-learn, pandas, Matplotlib.

## How to Run the Notebook

1. Open the notebook in Google Colab and select a GPU runtime.
2. Run the setup cells. If Colab asks to restart the session, accept and continue from the imports cell.
3. Upload `bayan_feedback.csv` to `/content`, or edit `DATA_DIR` to point to your Drive folder.
4. Run the remaining cells in order. The cell before NER fixes a `sentencepiece`/`protobuf` version mismatch and must be run.

## Limitations

- NER, search, and QA were checked on individual examples, not on labelled evaluation sets.
- PII masking covers common formats only. It does not mask names or addresses and does not guarantee complete coverage.
- Results come from one random seed, without confidence intervals.
- The QA service document is a fictional example written for the demo.

## Future Improvements

- Review and add training examples that separate `billing` from appointments, permits, digital services, and account access.
- Fine-tune NER on Saudi government entities.
- Compare with an Arabic-focused model such as MARBERT on dialect messages.
- Build a labelled query set to measure Recall@10 and MRR@10.
- Repeat training with several seeds and report confidence intervals.
- Deploy the service as an API with a batch endpoint.
