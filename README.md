# Fake review detection in English and Arabic

Paste a product review, get back **Real** or **Fake** with a confidence score. English reviews go to a fine-tuned DistilBERT, Arabic reviews to a fine-tuned CamelBERT.

**Live demo:** https://fake-review-detector-eajs.onrender.com
(free hosting, so the first request after a quiet spell can take a minute while the models load)

This is the deployed part of my final-year dissertation at the University of Leeds, *Detecting fake e-commerce reviews in English and Arabic using classical and transformer models*, which was graded First Class.

## Results

Trained and tested on about 42.1k labelled reviews across the two languages. Scores are macro-F1 on the held-out test sets.

| | English | Arabic |
|---|---|---|
| Best classical baseline (TF-IDF + Linear SVM), accuracy | 92.09% | 83.21% |
| Best transformer, macro-F1 | **0.9813** (DistilBERT) | **0.8582** (CamelBERT) |

The dissertation also compares Logistic Regression, Random Forest, BERT and AraBERT. Arabic was the harder task for every model, as the gap between the two columns shows.

## How it works

1. `detect_language` counts characters in the Arabic Unicode blocks. If more than 15% of the text is Arabic, it is routed to the Arabic model.
2. The matching tokenizer and model run on CPU (max 256 tokens for English, 128 for Arabic).
3. Softmax over the two logits gives the label and its confidence.

Both models are pulled from Hugging Face once at startup and kept in memory:

- [raed-7/fake-review-distilbert-en](https://huggingface.co/raed-7/fake-review-distilbert-en)
- [raed-7/fake-review-camelbert-ar](https://huggingface.co/raed-7/fake-review-camelbert-ar)

```
app/
  main.py        FastAPI app, routes, model loading on startup
  predictor.py   language routing and inference
  schemas.py     request and response models
  static/        single-page frontend
render.yaml      Render deployment config
```

## API

`POST /predict`

```json
{ "text": "Best product ever!!! Amazing quality, fast shipping, 5 stars!!!" }
```

returns

```json
{
  "label": "Fake",
  "confidence": 99.9,
  "model_used": "DistilBERT (distilbert-base-uncased)",
  "language": "english",
  "processing_time_ms": 1247.0
}
```

Empty text or text over 5,000 characters gets a 422.

`GET /health` returns `{"status": "ok", "models_loaded": true}`.

## Run it locally

Python 3.10.

```bash
git clone https://github.com/Raed-7/App-Fake-Review-Detection.git
cd App-Fake-Review-Detection
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Then open http://127.0.0.1:8000. The first start downloads both models (a few hundred MB each).

## Limits

- The language check is a character ratio, so heavily mixed English/Arabic text can go to the wrong model.
- The models learned from the patterns in the training data. A well-written fake review that looks like a real one will get through.
- Only the two transformer models are deployed. The classical baselines stayed in the research code.

Raed Alshammari · [LinkedIn](https://www.linkedin.com/in/raed-alshammari-44b78325a)
