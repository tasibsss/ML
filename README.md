# Machine Learning Classification Project

A machine learning workflow in Python, from data preprocessing to model evaluation. It predicts a participant's recorded gender from health and fitness data and compares three classifiers.

## Dataset

[FitLife: Health & Fitness Tracking Dataset](https://www.kaggle.com/datasets/jijagallery/fitlife-health-and-fitness-tracking-dataset) from Kaggle (`health_fitness_dataset.csv`).

- 687,701 rows and 22 columns, covering about 3,000 participants with many rows each
- Target: `gender`, with 338,856 F, 334,023 M and 14,822 Other rows
- Missing values: 490,275 rows have no `health_condition`

The dataset is not included in this repository.

## Steps

1. Load and explore the data
2. Fill missing `health_condition` values with the most common value
3. Encode categorical columns with `LabelEncoder`
4. Scale features with `StandardScaler`
5. Split the rows once, 70% for training and 30% for testing
6. Train and test Gaussian Naive Bayes, Decision Tree and K-Nearest Neighbors (k=5)
7. Compare the models with accuracy, precision, recall, F1 and confusion matrices

## Results

Scores on the 206,311 test rows, from the saved notebook output:

| Model | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Macro F1 |
|---|---|---|---|---|---|
| Gaussian Naive Bayes | 0.81 | 0.79 | 0.81 | 0.80 | 0.54 |
| K-Nearest Neighbors (k=5) | 0.89 | 0.89 | 0.89 | 0.89 | 0.78 |
| Decision Tree | not reported, see below | | | | |

Both models are weak on the small `Other` class. Naive Bayes never predicts it correctly, and KNN finds 38% of it.

## Limitations

- **Likely data leakage.** The data was split by row, so rows from the same participant can be in both training and test sets, and `participant_id` was used as a feature. The Decision Tree's score was perfect, which most likely means it recognised participants, so it is not reported as a result. The other scores are probably too high for new people.
- **No cross-validation.** All results come from a single 70/30 split.
- **Preprocessing before splitting.** The scaler and encoders were fitted on the full dataset.
- **Precision and recall chart.** The Naive Bayes values in the notebook's comparison chart (0.48 and 0.49) were computed against a different split. The table above uses its own classification report.

## Next steps

Split by participant, remove `participant_id`, and evaluate with grouped cross-validation.

## Tech stack

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Jupyter

## How to run

1. Download the dataset from Kaggle.
2. Open `Copy_of_CSE422_PROJECT.ipynb` in Google Colab or Jupyter.
3. Update the file path in the `read_csv` cell, then run the cells in order.

## Author

Muhammad Tasib Ahasan, CS graduate, BRAC University
[LinkedIn](https://www.linkedin.com/in/muhammad-tasib-ahasan-0b1b1121b) · [Kaggle](https://www.kaggle.com/muhammadtasibahasan)
