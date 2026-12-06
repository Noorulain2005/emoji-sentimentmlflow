# Sentiment Analysis of Emoji-Fused Reviews (ML + BERT) with MLflow

Re-implementation of Khan, Majumdar & Mondal, *Sentiment analysis of emoji fused reviews using machine learning and BERT*, Scientific Reports 15:7538 (2025) (`paper.pdf`), on the Twitter US Airline Sentiment dataset (14,640 tweets). All experiments are tracked with MLflow.

Course assignment: MAI608/AIC530 - Advanced Programming for AI.

## Files
| File | Purpose |
|---|---|
| `emoji_sentiment_mlflow.ipynb` | Full pipeline: preprocessing, emoji variants, SVM / LR / RF / MNB (TF-IDF and Word2Vec), BERT, MLflow logging, model registry, comparison with the paper |
| `mlflow.db` | MLflow tracking database (all runs, metrics, parameters, registered models) |
| `MLflow_results_summary.png` / `.pdf` | Table of all runs and registered models, generated from `mlflow.db` |
| `requirements.txt` | Python packages |
| `paper.pdf` | The selected paper |

## How to run
1. `pip install -r requirements.txt`
2. Put `Tweets.csv` (Kaggle: crowdflower/twitter-airline-sentiment) next to the notebook.
3. Run the notebook (Google Colab with a T4 GPU was used for BERT).
4. View the runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db` and open http://127.0.0.1:5000

## Method
| Variant | Emoji handling | Augmentation |
|---|---|---|
| I | removed | none |
| I_aug (extra ablation) | removed | yes |
| II | replaced by tag words (built-in emoji dictionary) | yes |
| III | replaced by sentiment words (own EMOJIXT-style dictionary) | yes |

- Pre-processing: tokenisation, stop-word removal, lemmatisation, stemming, digit/punctuation removal.
- Features: TF-IDF (5,000 uni+bi-grams) and Word2Vec (300 dimensions).
- Classifiers: SVM (LinearSVC), Logistic Regression, Random Forest, Multinomial Naive Bayes, and fine-tuned `bert-base-uncased` (max length 80, batch 16, lr 3e-5, Adam).
- Split: 80:20 stratified for classical models, 80:10:10 for BERT. SMOTE (random oversampling for BERT) is applied to the **training split only**.
- Metrics: accuracy, precision, recall and F1 per class and macro-averaged, all logged in MLflow.
- Model registry: `airline-sentiment-best` (best overall) and `airline-sentiment-best-ml` (best classical model).

## Results: accuracy (%), paper vs ours
Ours is the best of TF-IDF / Word2Vec for each classifier.

| Classifier | Variant I (paper / ours) | Variant II (paper / ours) | Variant III (paper / ours) |
|---|---|---|---|
| SVM | 72 / 76.67 | 74 / 75.34 | 74 / 75.00 |
| LR | 73 / 78.11 | 75 / 76.95 | 75 / 76.84 |
| RF | 73 / 75.17 | 85 / 75.51 | 85 / 75.68 |
| MNB | 67 / 73.43 | 81 / 75.34 | 80 / 75.20 |
| BERT | 85 / not run | 91 / not run | 92 / 83.06 |

Leakage check (RF, TF-IDF, Variant III): **75.68%** when SMOTE is applied to the training split only, **87.67%** when SMOTE is applied before the train/test split.

## Observations
- Classical models reached about 75-78% accuracy on every variant. Removing emojis (Variant I) was as good as or better than replacing them (II, III) for SVM, LR and MNB.
- We did not reproduce the large gains reported in the paper (RF 73% to 85%, MNB 67% to 81%).
- The extra I_aug runs (emojis removed, augmentation on) score about the same as the others (for example LR-TF-IDF 75.99% against 78.11% for Variant I), so augmentation alone did not raise accuracy under a clean split.
- Only about 5% of the tweets contain an emoji, so emoji handling alone is unlikely to explain a 10-point gain.
- Applying SMOTE before the train/test split raised RF accuracy from 75.68% to 87.67%, close to the paper's 85%. This suggests the paper's higher scores may come from synthetic samples leaking into the test set. We cannot confirm how the authors split their data, so this is a hypothesis.
- BERT (Variant III) reached 83.06% against 92% in the paper. Training accuracy reached about 98% while validation loss rose, which shows overfitting.

## Differences from the paper and limitations
- The paper's EMOJIXT dictionary is not public, so Variant III uses our own dictionary of about 90 emojis.
- For BERT, random oversampling replaced SMOTE (SMOTE needs numeric vectors, not raw text).
- BERT was trained for 3 epochs instead of 10, and the best validation epoch was used for the test evaluation.
- BERT for Variants I and II was not run in the time available, so those cells are empty.
- Single random seed; the paper does not give hyper-parameters for the classical models, so ours are defaults.
- `mlflow.db` also contains duplicate and failed runs from earlier attempts. `MLflow_results_summary` keeps the latest finished run for each name.
