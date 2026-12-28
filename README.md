# GROUP42_CENG313 — CSIRO Image2Biomass Prediction

CENG313 Introduction to Data Science course project, based on the Kaggle competition
[CSIRO - Image2Biomass Prediction](https://www.kaggle.com/competitions/csiro-biomass).

**Group ID:** 42

**Current Kaggle score (late submission, Ridge on combined features with log target):** public 0.45657 · private 0.39486

## Team

| Name | Student ID | GitHub |
|------|-----------|--------|
| Yavuzhan Kılıç | 23118080021 | [@yavuzhan-kilic](https://github.com/yavuzhan-kilic) |
| Efe Arda Dakes | 23118080071 | [@Efe-Arda-Dakes](https://github.com/Efe-Arda-Dakes) |

## Competition and dataset

- **Task:** predict five dry biomass weights (grams) from a top-view pasture image:
  `Dry_Green_g`, `Dry_Dead_g`, `Dry_Clover_g`, `GDM_g` (green + clover) and `Dry_Total_g` (GDM + dead).
- **Metric:** globally weighted R² computed over all (image, target) pairs together, in grams with no log
  transform (weights: total 0.5, GDM 0.2, others 0.1).
- **Training data:** 357 images. `train.csv` has 1,785 rows, one per image and target pair, with
  metadata for each image (sampling date, state, species, NDVI, average height).
- **Test data:** images only. The test table has `sample_id`, `image_path` and `target_name`;
  the metadata columns are not available at test time.

## Approach

### Assignment 1 — EDA and baselines

Notebook: [`assignment1_eda_baseline.ipynb`](assignment1_eda_baseline.ipynb)

The notebook follows the required sections: problem definition, data overview, EDA, preprocessing,
baseline models, Kaggle submission and conclusions.

- **Tidy data:** the long table is reshaped to one row per image and one column per target.
- **Data quality (trust):** no duplicates, no missing or negative targets, no missing or unreadable
  images. One image (`ID2014192906`) has a total that is 0.3088 g lower than the sum of its parts;
  it is reported and kept.
- **EDA:** distributions and skew, zero values (clover is 0 g in 135 images), extreme images,
  correlations between targets and with metadata, representation over states, species and dates.
- **Preprocessing:** no rows removed and nothing imputed (zeros are real measurements); each image is
  reduced to its mean RGB values, which are standardised inside the Ridge pipeline on the training folds
  only; negative predictions are clipped to 0.
- **Validation:** a random 80/20 split compared with 5-fold cross-validation grouped by sampling date.
- **Baselines:** (1) training mean, (2) mean RGB values + Ridge regression.
- **Kaggle:** late submission of RGB + Ridge, public 0.31822 and private 0.25833 (see the submission history).

Main findings:

- The targets are right-skewed and clover is zero in 37.8% of the images.
- Green, GDM and total biomass are strongly correlated (0.83 to 0.90).
- Average height is the most informative metadata column, but metadata is not available at test time.
- Mean colour is a weak predictor: RGB + Ridge is only slightly better than the training mean,
  and its score varies a lot between folds.
- The Kaggle private score (0.2583) is close to the grouped cross-validation score (0.2620), while the
  random split over-estimated it (0.2865). For this baseline, grouped cross-validation was the better estimate.

### Assignment 2 — Proposed solution

Notebook: [`assignment2_solution.ipynb`](assignment2_solution.ipynb)

- **Features:** three groups are compared: 12 colour/texture numbers per image (channel means and spreads,
  excess green, shares of dark, green and yellow-brown pixels, edge strength), 2,048 features from a frozen
  ResNet50 trained on ImageNet, and both groups combined.
- **Models:** Ridge, LASSO, kNN, decision tree and random forest on every feature group.
- **Validation:** the same 5 folds as in Assignment 1, grouped by sampling date. Parameters are chosen with a
  second grouped cross-validation inside the training folds, so the validation images never influence them.
- **Log target:** the best linear model is also trained on log1p(grams).
- **Derived totals:** we compare predicting all five targets directly with predicting only green, dead and
  clover and adding them up.
- **Error analysis:** errors per target, by biomass range and by state, and permutation feature importance.
- **Kaggle:** two late submissions, one per member (see the submission history).

Main findings:

- The best model is Ridge on the combined features with a log target: 0.5567 ± 0.0596 in grouped
  cross-validation, compared with 0.2620 ± 0.1138 for RGB + Ridge. The MAE for total biomass falls from
  20.76 g to 14.67 g.
- The features matter more than the model: the ten best models all use the CNN features.
- The random forest (0.4721) does not beat the linear models, and an unpruned decision tree only memorises
  the training images.
- Adding up predicted components is clearly worse for the log Ridge (0.4012), so all five targets are
  predicted directly.
- Heavy pastures are predicted too low. The 21 images above 100 g cause 44.2% of the squared error for total
  biomass, and the 75 images from NSW cause 50.6%.
- The gain is real on Kaggle's hidden test images, but smaller than in cross-validation. The private score rises
  from 0.25833 (RGB + Ridge) to 0.33327 (colour/texture) and 0.39486 (best model).
- Our cross-validation puts the three submitted models in the same order as Kaggle, but it is too optimistic:
  the best model scores 0.5567 in cross-validation and 0.39486 on the private test set.

## Results

| Assignment | Model | Grouped CV R² (mean ± std) | Kaggle public | Kaggle private |
|---|-------|----------------------------|---------------|----------------|
| 1 | Training mean | 0.2283 ± 0.0382 | – | – |
| 1 | RGB + Ridge | 0.2620 ± 0.1138 | 0.31822 | 0.25833 |
| 2 | Decision tree, combined features | 0.2833 ± 0.0855 | – | – |
| 2 | Ridge, colour/texture | 0.4230 ± 0.0593 | 0.33523 | 0.33327 |
| 2 | Random forest, combined features | 0.4721 ± 0.0824 | – | – |
| 2 | kNN, CNN features | 0.4733 ± 0.0885 | – | – |
| 2 | LASSO, combined features | 0.5035 ± 0.0863 | – | – |
| 2 | Ridge, combined features | 0.5320 ± 0.0703 | – | – |
| 2 | **Ridge, combined features, log target** | **0.5567 ± 0.0596** | **0.45657** | **0.39486** |

All models use the same five folds. The table shows the best version of each model type and the submitted
models; section 6 of the Assignment 2 notebook lists all of them. In Assignment 1 we also tried a random
80/20 split, which gave 0.2096 for the training mean and 0.2865 for RGB + Ridge.

The best private score on the final leaderboard is 0.67899.

## Repository structure

```
GROUP42_CENG313/
├── README.md                        # group, members, competition, how to run, scores
├── requirements.txt                 # Python packages used
├── .gitignore                       # excludes data/, outputs/, model weights and submission.csv
├── assignment1_eda_baseline.ipynb   # Assignment 1: EDA and baselines
├── assignment2_solution.ipynb       # Assignment 2: features, models and error analysis
├── src/
│   ├── __init__.py                  # empty file, makes src importable
│   ├── data.py                      # loading, reshaping, label checks, image and CNN features
│   ├── models.py                    # validation splits, baselines, cross-validation, tuning
│   └── utils.py                     # Kaggle weighted R², error table, plots, submission file
├── data/                            # local copy of the Kaggle data (not committed)
└── submissions/                     # Kaggle score screenshots
```

## Getting the data

1. Join the competition on Kaggle and accept its rules:
   <https://www.kaggle.com/competitions/csiro-biomass/rules>
2. The Colab notebooks download the data themselves with the Kaggle API (see "How to run").
   To download it manually instead, install the Kaggle CLI, add your API token and run:
   ```
   kaggle competitions download -c csiro-biomass
   ```
   Then extract `csiro-biomass.zip` into the `data/` folder. The data is not committed to this repository.

## How to run

1. Open a notebook in Colab:
   - Assignment 1: <https://colab.research.google.com/github/ceng313-2026/GROUP42_CENG313/blob/main/assignment1_eda_baseline.ipynb>
   - Assignment 2: <https://colab.research.google.com/github/ceng313-2026/GROUP42_CENG313/blob/main/assignment2_solution.ipynb>
     (choose the T4 GPU runtime; it makes the CNN features faster, but a CPU also works)
2. Accept the competition rules on Kaggle. Add your Kaggle API token to Colab's **Secrets** panel
   as `KAGGLE_API_TOKEN` and enable notebook access.
3. Run all cells. The notebook clones this repository, downloads the data and imports the code
   in `src/`. The Assignment 2 notebook also downloads the public ImageNet weights of ResNet50.

To run locally, install `requirements.txt`, extract the competition data into `data/` and start
Jupyter with `CSIRO_DATA_DIR=data`.

To repeat a Kaggle submission, create a Kaggle notebook with the internet turned off and add the competition
data and a zip of this repository as inputs. The best model also needs the ResNet50 weights file
(`resnet50-0676ba61.pth`). The steps all use functions from `src/`: build the features
(`color_texture_features`, `image_embeddings`), fit on all 357 images with `tune_estimator`, and write the file
with `make_submission` and `save_submission`.

## Progress log

| Date | Member | Work |
|------|--------|------|
| 2026-11-10 | Yavuzhan Kılıç | Repository structure, data helpers and baselines |
| 2026-11-11 | Efe Arda Dakes | Ran the notebook and reviewed the EDA findings |
| 2026-11-12 | Efe Arda Dakes | Added submission helpers (src/utils.py) and made the first Kaggle late submission (RGB + Ridge) |
| 2026-11-13 | Efe Arda Dakes | Restructured the notebook into the seven required sections: added problem definition, data overview summary, preprocessing and Kaggle submission sections |
| 2026-12-24 | Efe Arda Dakes | Added ResNet50 image features and the generic model function; compared Ridge, LASSO, kNN and the log target |
| 2026-12-24 | Yavuzhan Kılıç | Created the Assignment 2 notebook; added grouped parameter tuning and the colour/texture features |
| 2026-12-25 | Yavuzhan Kılıç | Added the error table per target; evaluated tree models and derived totals |
| 2026-12-26 | Efe Arda Dakes | Added prediction and residual plots; compared all models and analysed the residuals |
| 2026-12-26 | Yavuzhan Kılıç | Made the colour/texture Kaggle submission; analysed errors by state and feature importance |
| 2026-12-26 | Efe Arda Dakes | Made the Kaggle submission of the best model; wrote the conclusions and ran the full notebook |
| 2026-12-26 | Yavuzhan Kılıç | Documented the Assignment 2 solution and results in the README |
| 2026-12-27 | Efe Arda Dakes | Moved the linear and kNN model helpers from the notebook to src/models.py |
| 2026-12-28 | Yavuzhan Kılıç | Moved the tree, derived-total and importance helpers to src/models.py and ran the full notebook again |

## Kaggle submission history

The competition closed on 28 January 2026, so we use late submissions. They receive public and private
scores but do not appear on the leaderboard.
Submissions were run in private Kaggle notebooks that import our `src/` code.

| Date | Kaggle notebook | Model | Public | Private | Screenshot |
|------|-----------------|-------|--------|---------|------------|
| 2026-11-12 | group42-assignment1-baseline (version 2) | RGB + Ridge | 0.31822 | 0.25833 | [link](submissions/assignment1_late_submission.png) |
| 2026-12-26 | group42-assignment2-color-texture (version 1) | Ridge, colour/texture | 0.33523 | 0.33327 | [link](submissions/assignment2_color_texture.png) |
| 2026-12-26 | group42-assignment2-combined-log1p (version 1) | Ridge, combined features, log target | 0.45657 | 0.39486 | [link](submissions/assignment2_combined_log1p.png) |

## Use of AI tools

We used Claude (Anthropic) as an assistant in this project: to plan the work, to draft and check code and
text, and to explain the methods to us. We ran the notebooks and made the Kaggle submissions ourselves,
and the final decisions are ours. No code was copied from public Kaggle notebooks.
