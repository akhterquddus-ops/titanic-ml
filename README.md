# Titanic - Machine Learning from Disaster

My first Kaggle competition, worked end to end in a local Jupyter notebook:
data exploration -> baseline -> feature engineering -> cross-validated models -> submission.

Competition: https://www.kaggle.com/competitions/titanic

## Results

| Submission | CV accuracy | Kaggle score |
|---|---|---|
| Baseline: all women survive | 0.787 | 0.76555 |
| Random forest (title, family, cabin features) | 0.832 | 0.77751 |

## What I learned

- **Sex is the strongest signal**, then class: 3rd-class women (50%) out-survived 1st-class men (37%).
- **Title from the name** ("Master" = boys, 57% survival vs 16% for "Mr") captures "children first", which sex alone misses.
- **Missing ages filled by title median**, using train statistics only (no test leakage).
- **Cabin missingness is itself a feature** (`HasCabin`).
- **CV is optimistic vs the leaderboard**: the forest dropped ~5.5 points on unseen data vs ~2 for the simple baseline - a sign of mild overfitting.

## Project layout

```
titanic.ipynb             # the full workflow
submission_baseline.csv   # sex-only baseline predictions
submission_rf.csv         # random forest predictions
environment.yml           # conda environment
titanic-data/             # Kaggle data (not committed - download it yourself)
```

## Run it

```
conda env create -f environment.yml
conda activate titanic
# download train.csv / test.csv from the competition Data tab into titanic-data/
jupyter lab
```
