# Wine Quality Prediction

## Project overview

This project explores wine chemistry data and trains machine learning classifiers to predict a wine quality score. It includes data inspection and cleaning, visual analysis, model comparison, hyperparameter tuning, and a small interactive prediction example in a Jupyter Notebook.

The goal is to demonstrate a complete classification workflow. The predictions are for learning and analysis; they should not be treated as a replacement for professional wine assessment.

## Dataset

The project uses `WineQT.csv`. It contains 1,143 rows and 13 columns: 11 chemical measurements, the `quality` target, and an `Id` column.

The target is `quality`, with scores from 3 through 8. `Id` is only a row identifier and is removed before training. The notebook removes 125 duplicate records after excluding `Id`, leaving 1,018 records and 11 input features. No missing values were found.

| Feature | Description |
| --- | --- |
| `fixed acidity` | Fixed acidity level |
| `volatile acidity` | Volatile acidity level |
| `citric acid` | Citric acid content |
| `residual sugar` | Sugar remaining after fermentation |
| `chlorides` | Chloride concentration |
| `free sulfur dioxide` | Free sulfur dioxide level |
| `total sulfur dioxide` | Total sulfur dioxide level |
| `density` | Wine density |
| `pH` | Acidity level |
| `sulphates` | Sulphate concentration |
| `alcohol` | Alcohol percentage |
| `quality` | Wine quality score to predict |
| `Id` | Row identifier; excluded from model inputs |

## Workflow

The notebook follows these steps:

1. Loads and inspects the CSV, including data types, unique values, summary statistics, missing values, and duplicates.
2. Removes `Id` and duplicate rows, then reviews feature ranges and possible outliers.
3. Explores quality score counts, feature distributions, feature relationships, and correlations.
4. Separates the chemical measurements (`X`) from the target (`y`) and creates a stratified 80/20 train-test split with `random_state=42`.
5. Scales the training features with `StandardScaler` for Logistic Regression, SVM, and KNN. The scaler is fit on training data and then applied to test data. Random Forest uses unscaled features.
6. Trains and compares Logistic Regression, Random Forest, Support Vector Machine (SVM), and K-Nearest Neighbors (KNN).
7. Evaluates the models with accuracy, macro precision, macro recall, macro F1, and a confusion matrix. Macro averages give each quality class equal weight.
8. Examines Random Forest feature importance and tunes Logistic Regression with five-fold `GridSearchCV` using macro F1.
9. Accepts 11 comma-separated chemical measurements and displays a predicted score, a category, and the model's estimated probability for that score.

## Model results

The baseline results below use the corrected preprocessing in the notebook: scaled models are trained and evaluated using consistently scaled features, and the scaler is fit only on training data.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.598 | 0.362 | 0.292 | 0.304 |
| Random Forest | 0.574 | 0.284 | 0.286 | 0.284 |
| SVM | 0.603 | 0.295 | 0.287 | 0.287 |
| KNN | 0.559 | 0.277 | 0.279 | 0.278 |

Logistic Regression had the best baseline macro F1, while SVM had the highest baseline accuracy. Since the quality classes are imbalanced, the notebook selects by macro F1 to account equally for rare and common scores.

GridSearchCV selected Logistic Regression with `C=5`. Its best cross-validation macro F1 was about **0.316**; on the held-out test set it reached **0.593 accuracy** and **0.309 macro F1**. This is a small improvement over the baseline macro F1 of about 0.304. An additional `C=2` experiment scored about 0.309 macro F1 on the test set.

## Findings

- Alcohol had the highest Random Forest feature importance (about 0.154) and the strongest positive correlation with quality (about 0.49).
- Volatile acidity had the strongest negative correlation with quality (about -0.41).
- Scores 5 and 6 were common and were often confused with each other. The test set contained few examples of scores 3 and 8, and the selected model did not correctly predict those two classes in that split.
- Scaling improved the macro F1 of Logistic Regression, SVM, and KNN in this experiment. Random Forest generally does not depend on feature scaling.

## Run the project

### Requirements

- Python 3
- Jupyter Notebook
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn

### Install and launch

Open a terminal in the project directory, install the packages, and start Jupyter:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook
```

Open `wineQualityPrediction.ipynb` and run the cells from top to bottom. Keep `WineQT.csv` in the same directory as the notebook so the relative file path works.

When the interactive prediction cell asks for values, enter 11 comma-separated numbers in this order:

```text
fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol
```

Example input from a row in the dataset:

```text
7.4, 0.7, 0.0, 1.9, 0.076, 11, 34, 0.9978, 3.51, 0.56, 9.4
```

The notebook maps predicted scores to categories as follows: **3–4 Poor**, **5 Average**, **6 Good**, and **7–8 Excellent**. The probability shown is the model's estimate for its predicted class, not a guarantee that the prediction is correct.

## Project files

| File | Purpose |
| --- | --- |
| `wineQualityPrediction.ipynb` | Data analysis, model training, evaluation, tuning, and interactive prediction |
| `WineQT.csv` | Wine measurements and quality labels |
| `Wine Quality Prediction System.docx` | Original project instructions |
| `README.md` | Project guide |

## Limitations

The dataset has only 1,018 unique records after duplicate removal, and quality scores are unevenly represented. The test set comes from the same dataset source, so the reported metrics may not reflect performance on wines from other sources. Quality scores can also be subjective, and predicted probabilities may not be calibrated confidence values.
