# IMDb movie review sentiment analysis

Can a recurrent network classify a review as positive or negative from its first 200 tokens? This project trains a bidirectional LSTM on IMDb reviews and examines how its performance changes over ten epochs.

The repository contains a single training notebook, `Movie_Review_Sentiment_Analysis.ipynb`. The trained model, fitted tokenizer and application server are separate from this checkout.

## Data and model

The notebook uses KaggleHub dataset `thedevastator/imdb-large-movie-review-dataset-binary-sentiment`. It reads 25,000 labeled training reviews and 25,000 labeled test reviews. It also previews `unsupervised.csv` without using those rows for supervised training.

```mermaid
flowchart TD
  A[Lowercase review text] --> B[Tokenizer fitted on training reviews]
  B --> C[Post-pad or truncate to 200 tokens]
  C --> D[64-dimensional word embeddings]
  D --> E[Bidirectional LSTM with 64 units per direction]
  E --> F[Dropout 0.5]
  F --> G[Single sigmoid output]
```

The tokenizer uses a 10,000-word limit. Keras trains the network with Adam, binary cross-entropy and batches of 64. The prediction helper assigns the positive label when the output exceeds 0.5. The returned number is the positive-class score, even when the predicted label is negative.

## What the recorded run shows

| Measure | Saved output |
| --- | ---: |
| Highest validation accuracy, epoch 2 | 85.01% |
| Training accuracy, epoch 10 | 98.27% |
| Validation accuracy, epoch 10 | 72.73% |
| Final printed evaluation accuracy | 72.73% |

The notebook passes the test split as validation data at every epoch and evaluates the final weights on that same split. The final figure is **not an independent held-out test estimate**. The run also shows a gap between training and validation accuracy. It does not restore the best epoch.

## Reproduce the workflow

Use a private Google Colab runtime. The notebook relies on `google.colab.files` for uploads and downloads. The versions below are unpinned because the original runtime was not recorded.

1. Open a private copy of the notebook and clear saved outputs. Use a fresh runtime and your own Kaggle access. Never reuse credentials from saved output or publish authentication cells with their outputs.
2. Install any missing libraries in a Colab cell.

```python
%pip install kagglehub pandas numpy matplotlib seaborn tensorflow
```

3. Run the imports and dataset download. If authentication is required, configure it privately. Skip the upload cell if Kaggle access already works. Never commit `kaggle.json`.
4. Skip the exploratory cell that lists a fixed `/root/.cache/kagglehub/.../versions/2` path if it does not exist. The CSV-loading cell uses the path returned by KaggleHub.
5. Run preprocessing and check that both padded arrays have shape `(25000, 200)`. Run model creation, training and evaluation in order. New runs may differ.
6. Test `predict_sentiment` with one favorable and one unfavorable review. Inspect the score and threshold together. The export cells create `sentiment_model.h5` and `tokenizer.pickle` in the runtime. Keep the matching pair together.

## Hosted application

The separate [Hugging Face Space](https://huggingface.co/spaces/Vishal5346/movie-review-sentiment) has a Gradio interface. Its [inference code](https://huggingface.co/spaces/Vishal5346/movie-review-sentiment/blob/main/app.py) uses a Transformers sentiment pipeline. It does not load this notebook’s LSTM or tokenizer. The Space may be asleep, and its predictions cannot validate the scores above.

## Next experiment

Reserve validation data from the training set, checkpoint the best weights and evaluate once on the untouched test set. Compare against a TF-IDF baseline and report precision, recall, F1 and a confusion matrix. The saved run makes the case for tracking generalization across epochs before choosing a model for deployment.
