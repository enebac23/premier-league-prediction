# Premier League Match Prediction

Can the result of an English Premier League match (home win / draw / away win) be predicted from the recent form of the two teams? This project goes through the full data-science workflow with 11 seasons of data: cleaning, exploration, hypothesis tests, feature engineering without data leakage, and an honest evaluation of three machine-learning models against a baseline.

**Short answer:** yes, a little. All three models beat the baseline "always predict a home win" by about 5 percentage points (statistically significant), but none of them ever predicts a draw, and the three models perform almost identically.

## Key results

| Model | Validation accuracy (CV) | Test accuracy | Gain over baseline |
|-------|:---:|:---:|:---:|
| Baseline (always predict a home win) | 45.1% | 41.7% | – |
| k-Nearest Neighbors (k = 201) | 51.4% | 47.3% | +5.5 points |
| Random Forest (max depth 3) | 51.3% | 46.8% | +5.0 points |
| SVM (RBF kernel, C = 0.5) | 51.1% | 46.6% | +4.9 points |

- **Test set:** the last two seasons (2024/25 and 2025/26), 757 matches the models never saw. The accuracy has an uncertainty of about ±3.6 points.
- **The improvement is real:** a paired test against the baseline gives p = 0.002 (kNN), 0.004 (Random Forest) and 0.006 (SVM).
- **The home advantage is real too:** home teams score on average 0.28 more goals per match (95% CI [0.22, 0.33], p < 0.001). In 9 of 11 seasons the effect is significant individually. The exceptions are 2020/21 (mostly played without fans, mean difference 0.01) and 2024/25.

![Confusion matrices on the test set](images/confusion_matrices.png)

**What the models actually do:** they predict a home win unless the away team is clearly in better form. Home-win recall is about 79%, away-win recall about 42%, and draw recall is 0%. Accuracy alone hides this, which is why the confusion matrix and per-class recall matter.

![Learning curve](images/learning_curve.png)

The learning curve is flat from about 700 training matches on: more matches with the same features would not help. Better features would.

## Method

| Step | Notebook | What happens |
|------|----------|--------------|
| 1 | [`01_data_cleaning_and_eda.ipynb`](notebooks/01_data_cleaning_and_eda.ipynb) | Load 11 seasons (4,180 matches) from football-data.co.uk, clean and check the data, explore results and goals, test the home advantage (t-test, binomial test, per season) |
| 2 | [`02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb) | Build form features from past matches only: for each team the average points, goals scored, goals conceded and goal difference over the previous 5 matches, plus rest days. Home, away and difference features (15 in total) |
| 3 | [`03_models.ipynb`](notebooks/03_models.ipynb) | Time-based split, cross-validation, kNN / SVM / Random Forest, confusion matrices, paired test against the baseline, learning curve |

### Decisions that make the evaluation honest

- **No data leakage.** Every form feature uses `shift(1)`, so a match only sees matches played before it. Shots, corners and cards of the match itself are not used, because they are only known afterwards. I checked this with an independent recalculation of one feature from the raw data for random matches: all of them matched exactly.
- **Split by time, not randomly.** Training on 2015/16–2023/24, testing on 2024/25–2025/26. A random split would let the model train on later matches than the ones it predicts.
- **A baseline computed on the same data.** "Always predict a home win" reaches 41.7% on the test set. Every model is compared with the baseline of its own period.
- **Hyperparameters chosen only inside the training set,** with time-aware cross-validation (`TimeSeriesSplit`). The test set was used once, at the end. The scaler is part of a pipeline, so it is fitted only on the training part of each fold.
- **More than accuracy:** confusion matrix, precision and recall per class, and a paired significance test against the baseline.

![Feature importance](images/feature_importance.png)

The most useful features are the differences between home and away form, especially goal difference and points. Rest days carry almost no signal.

## Limitations

- The test set has only 757 matches, so accuracies are uncertain by about ±3.6 points. The differences between the three models (at most 0.7 points) are far inside this noise.
- No model predicts draws. About a quarter of all matches are draws, and they happen about equally often for every kind of match-up.
- Only the last 5 matches are used, and the strength of the opponents is ignored. 4 points against a top team count the same as 4 points against a weak team.
- No information about injuries, transfers, line-ups or bookmaker odds.
- The last two seasons have a lower home-win share (41.7%) than the training seasons (about 45%), so the test is slightly harder than the validation.
- 47% accuracy is a modest improvement. This is not a tool for betting.

## Ideas for improvement

- Elo-style team ratings that take the opponent's strength into account
- Separate home and away form, other window lengths
- Bookmaker odds (known before kick-off) as a feature or as a benchmark
- Predict probabilities instead of classes (evaluate with log loss) and use thresholds or class weights to get draw predictions
- Gradient boosting models

## Repository structure

```
premier-league-prediction/
├── notebooks/
│   ├── 01_data_cleaning_and_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_models.ipynb
├── data/
│   ├── matches_clean.csv     # cleaned matches, output of notebook 01
│   └── features.csv          # features and target, output of notebook 02
├── images/
├── requirements.txt
└── README.md
```

## How to run

The notebooks were written in Google Colab, but they run in any Jupyter environment.

1. **Notebook 01** downloads the raw data directly from football-data.co.uk (internet connection needed) and creates `matches_clean.csv`.
2. **Notebook 02** reads `matches_clean.csv` (upload it to your session or read it from this repository) and creates `features.csv`.
3. **Notebook 03** reads `features.csv` from this repository on GitHub.

Both CSV files are included, so you can start with any notebook. For a local setup:

```bash
pip install -r requirements.txt
jupyter notebook
```

## Data

Match results and statistics from [football-data.co.uk](https://www.football-data.co.uk/englandm.php). Please check the terms of the website before reusing the data.

## Tech stack

Python, pandas, NumPy, SciPy (hypothesis tests), scikit-learn (pipelines, cross-validation, models, metrics), Matplotlib.

## Author

Built as a personal project to practice the complete data-science workflow: from raw data to an honest evaluation of the results.
