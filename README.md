# Titanic - Machine Learning from Disaster

My first Kaggle competition, worked end to end in a local Jupyter notebook:
data exploration -> baseline -> feature engineering -> cross-validated models -> submission.

Competition: https://www.kaggle.com/competitions/titanic

## Results

| Submission | CV accuracy | Kaggle score |
|---|---|---|
| Baseline: all women survive | 0.787 | 0.76555 |
| Random forest, max_depth=6 (title, family, cabin features) | 0.832 | 0.77751 |
| Random forest, max_depth=5 (chosen from train-vs-CV depth curve) | 0.834 | 0.78229 |
| Random forest, max_depth=5 + **GroupSurvival** feature | 0.848 | **0.80143** |
| Logistic regression + GroupSurvival (smallest train-CV gap) | 0.846 | 0.78229 |

## What I learned

- **Sex is the strongest signal**, then class: 3rd-class women (50%) out-survived 1st-class men (37%).
- **Title from the name** ("Master" = boys, 57% survival vs 16% for "Mr") captures "children first", which sex alone misses.
- **Missing ages filled by title median**, using train statistics only (no test leakage).
- **Cabin missingness is itself a feature** (`HasCabin`).
- **CV is optimistic vs the leaderboard**: the forest dropped ~5.5 points on unseen data vs ~2 for the simple baseline - a sign of mild overfitting.
- **Depth curve**: train accuracy keeps rising with tree depth (0.80 -> 0.91) while CV flattens at ~0.83 from depth 4. Picking depth 5 (gap 0.012 vs 0.034) gained +2 passengers on Kaggle. When CV scores tie, prefer the simpler model.
- **GroupSurvival** (did another member of my family/ticket group survive? own label excluded): 73% survival when yes vs 21% when no. Tuning had plateaued; this new *information* added +8 passengers on Kaggle and crossed 0.80. Better features beat more tuning.
- **Model comparison**: RF, logreg, gradient boosting and a soft-voting ensemble all hit ~0.85 CV - the features are the ceiling, not the algorithm. Logreg had the smallest gap (0.006) but scored 8 passengers *worse* than the forest: the forest captures interactions (e.g. 3rd class AND female) a linear model can't. A small gap is a tiebreaker, not a guarantee.
- **Error analysis** (out-of-fold predictions): 135 errors, mostly missed survivors. Fixable segments are those with a hidden subgroup crossing 50% - e.g. 3rd-class women: Southampton 38% vs Cherbourg/Queenstown 65-73%, family size 5+ 0%.
- **Negative result**: explicit interaction features for those subgroups (`F3_S`, `LargeFamily`) made CV *worse* (0.848 -> 0.844) and errors in the target segment rose (36 -> 38). The pattern was already largely carried by `GroupSurvival` and `Fare` (a shared family ticket), and the subgroups were small. Not submitted - CV said no.

## Project layout

```
titanic.ipynb             # the full workflow
submission_baseline.csv   # sex-only baseline predictions
submission_rf.csv         # random forest (depth 6) predictions
submission_rf_depth5.csv  # random forest (depth 5) predictions
submission_rf_group.csv   # depth 5 + group survival (best: 0.80143)
submission_logreg.csv     # logistic regression + group survival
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

## About the author

**Muhammad Akhtar Quddus** · Energy & utilities technology professional (18+ years in CIS, AMI and smart metering) building on-premise Generative AI and ML solutions through AsaanDigital Applications.

- 🧑‍💻 More projects: [github.com/akhterquddus-ops](https://github.com/akhterquddus-ops)
- 📊 Kaggle: [kaggle.com/muhammadakhtarquddus](https://www.kaggle.com/muhammadakhtarquddus)
- 💼 [LinkedIn](https://linkedin.com/in/akhterquddus) · Freelance: [Upwork](https://www.upwork.com/freelancers/~0181df082417b33563) · [Fiverr](https://www.fiverr.com/akhterquddusit)
- ✉️ [akhter.quddus@gmail.com](mailto:akhter.quddus@gmail.com)
