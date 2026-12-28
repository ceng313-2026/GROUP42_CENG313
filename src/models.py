"""Validation splits, baseline models and cross-validation."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from .utils import kaggle_r2

# GDM and total biomass are sums of these three targets.
COMPONENTS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]


def split_images(images: pd.DataFrame, validation_ratio: float = 0.2, seed: int = 42):
    """Randomly split the image table into a training and a validation part."""
    order = np.random.default_rng(seed).permutation(len(images))
    validation_size = int(round(len(images) * validation_ratio))
    validation = images.iloc[np.sort(order[:validation_size])]
    train = images.iloc[np.sort(order[validation_size:])]
    return train, validation


def group_folds(groups: pd.Series, n_splits: int = 5) -> pd.Series:
    """Assign a fold number to every image so that a group never spans two folds.

    Images taken on the same day look alike; keeping them in one fold stops the
    model from being validated on near-copies of its training images.
    """
    folds = pd.Series(-1, index=groups.index, name="fold")
    splitter = GroupKFold(n_splits=n_splits)
    for fold, (_, validation_rows) in enumerate(splitter.split(groups, groups=groups)):
        folds.iloc[validation_rows] = fold
    return folds


def mean_predictions(train: pd.DataFrame, index) -> pd.DataFrame:
    """Baseline 1: predict the training mean of each target for every image."""
    values = np.tile(train.mean().to_numpy(), (len(index), 1))
    return pd.DataFrame(values, index=index, columns=train.columns)


def rgb_ridge_predictions(rgb: pd.DataFrame, train: pd.DataFrame, index, alpha: float = 1.0):
    """Baseline 2: Ridge regression from the mean RGB values to the five targets.

    Scaling and coefficients are fitted on the training images only.
    Negative predictions are clipped to zero because a weight cannot be negative.
    """
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(rgb.loc[train.index], train)
    values = model.predict(rgb.loc[index]).clip(min=0)
    return pd.DataFrame(values, index=index, columns=train.columns)


def cross_validate(images: pd.DataFrame, folds: pd.Series, models: dict):
    """Evaluate each model on every fold.

    `models` maps a name to a function (train_table, validation_index) -> predictions.
    Returns (scores, predictions): the weighted R² per fold and model, and each
    model's out-of-fold predictions for all images.
    """
    scores = pd.DataFrame(index=sorted(folds.unique()), columns=list(models), dtype=float)
    scores.index.name = "Fold"
    predictions = {name: pd.DataFrame(index=images.index, columns=images.columns, dtype=float)
                   for name in models}

    for fold in scores.index:
        train = images[folds != fold]
        validation = images[folds == fold]
        for name, predict in models.items():
            predicted = predict(train, validation.index)
            predictions[name].loc[validation.index] = predicted
            scores.loc[fold, name] = kaggle_r2(validation, predicted)
    return scores, predictions



def add_totals(components: pd.DataFrame) -> pd.DataFrame:
    """Compute GDM and total biomass from the green, dead and clover columns."""
    full = components.copy()
    full["GDM_g"] = full["Dry_Green_g"] + full["Dry_Clover_g"]
    full["Dry_Total_g"] = full["GDM_g"] + full["Dry_Dead_g"]
    return full


def weighted_r2_score(estimator, X: pd.DataFrame, y: pd.DataFrame) -> float:
    """Score a fitted estimator with the competition metric (used by GridSearchCV).

    If the estimator predicts only the three components, the totals are added first.
    """
    values = np.clip(estimator.predict(X), 0, None)
    predicted = pd.DataFrame(values, index=y.index, columns=y.columns)
    if "Dry_Total_g" not in y.columns:
        y, predicted = add_totals(y), add_totals(predicted)
    return kaggle_r2(y, predicted)


def tune_estimator(estimator, grid: dict, X: pd.DataFrame, y: pd.DataFrame,
                   groups: pd.Series, n_splits: int = 5) -> GridSearchCV:
    """Choose hyperparameters with a cross-validation inside the training images.

    Images of one group (sampling date) stay in the same inner fold.
    The returned search is already refitted on all of X with the best parameters.
    """
    search = GridSearchCV(estimator, grid, scoring=weighted_r2_score,
                          cv=GroupKFold(n_splits=n_splits))
    return search.fit(X, y, groups=groups.loc[X.index])




def feature_predictions(features: pd.DataFrame, estimator, train: pd.DataFrame, index,
                        grid: dict = None, groups: pd.Series = None,
                        log_target: bool = False) -> pd.DataFrame:
    """Fit any scikit-learn regressor on a feature table and predict the images in `index`.

    With `grid`, the hyperparameters are chosen by `tune_estimator` on the training
    images only; `groups` (sampling dates) is then required.
    With `log_target`, the model learns log1p(grams) and its predictions are
    converted back to grams with expm1.
    Negative predictions are clipped to zero because a weight cannot be negative.
    """
    model = clone(estimator)  # leave the caller's estimator unfitted
    if log_target:
        model = TransformedTargetRegressor(model, func=np.log1p, inverse_func=np.expm1)
        if grid is not None:
            # The original model now sits inside the wrapper, so its parameters move too.
            grid = {f"regressor__{name}": values for name, values in grid.items()}

    X = features.loc[train.index]
    if grid is None:
        model.fit(X, train)
    else:
        if groups is None:
            raise ValueError("`groups` is required when a parameter grid is given.")
        model = tune_estimator(model, grid, X, train, groups)

    values = np.clip(model.predict(features.loc[index]), 0, None)
    return pd.DataFrame(values, index=index, columns=train.columns)


def scale_and_reduce(features: pd.DataFrame):
    """Standardise all columns and reduce the CNN columns, if there are any, to 50 components."""
    cnn_columns = [column for column in features if column.startswith("cnn_")]
    if not cnn_columns:
        return StandardScaler()
    reduce_cnn = make_pipeline(StandardScaler(), PCA(n_components=50, random_state=42))
    return ColumnTransformer([("cnn", reduce_cnn, cnn_columns)], remainder=StandardScaler())


def predictor(features: pd.DataFrame, estimator, grid: dict, groups: pd.Series,
              log_target: bool = False):
    """Wrap a model as the function (train, index) -> predictions that cross_validate needs."""
    def predict(train, index):
        return feature_predictions(features, estimator, train, index, grid=grid,
                                   groups=groups, log_target=log_target)
    return predict


def linear_and_knn_models(features: pd.DataFrame) -> dict:
    """Return {model name: (pipeline, parameter grid)} for one feature table."""
    return {
        "Ridge": (make_pipeline(StandardScaler(), Ridge()),
                  {"ridge__alpha": [1, 10, 100, 1000, 10000, 100000]}),
        "LASSO": (make_pipeline(StandardScaler(), Lasso(max_iter=10000)),
                  {"lasso__alpha": [0.3, 1, 3, 10]}),
        "kNN": (make_pipeline(scale_and_reduce(features), KNeighborsRegressor()),
                {"kneighborsregressor__n_neighbors": [3, 5, 10, 20, 40]}),
    }


def tree_models(features: pd.DataFrame) -> dict:
    """Return {model name: (pipeline, parameter grid)} for one feature table."""
    return {
        "Decision Tree": (
            make_pipeline(scale_and_reduce(features), DecisionTreeRegressor(random_state=42)),
            {"decisiontreeregressor__max_depth": [2, 3, 4, 6],
             "decisiontreeregressor__min_samples_leaf": [5, 10, 20]}),
        "Random Forest": (
            make_pipeline(scale_and_reduce(features),
                          RandomForestRegressor(n_estimators=200, max_features=1 / 3,
                                                random_state=42, n_jobs=-1)),
            {"randomforestregressor__max_depth": [5, 10, None],
             "randomforestregressor__min_samples_leaf": [2, 5]}),
    }


def component_predictor(features: pd.DataFrame, estimator, grid: dict, groups: pd.Series,
                        log_target: bool = False):
    """Like `predictor`, but predict green, dead and clover only and add up GDM and total."""
    def predict(train, index):
        components = feature_predictions(features, estimator, train[COMPONENTS], index,
                                         grid=grid, groups=groups, log_target=log_target)
        return add_totals(components)[train.columns]
    return predict


def permutation_importance_cv(images: pd.DataFrame, folds: pd.Series, features: pd.DataFrame,
                              estimator, grid: dict, groups: pd.Series, column_groups: dict,
                              repeats: int = 20) -> pd.DataFrame:
    """How much does the validation R² drop when the values of some columns are shuffled?

    `column_groups` maps a name to a list of columns that are shuffled together.
    The model is fitted once per outer fold and is not refitted after shuffling.
    Returns one row per fold and one column per name (higher = more important).
    """
    rng = np.random.default_rng(42)
    drops = pd.DataFrame(index=sorted(folds.unique()), columns=list(column_groups), dtype=float)
    for fold in drops.index:
        train, validation = images[folds != fold], images[folds == fold]
        model = tune_estimator(estimator, grid, features.loc[train.index], train, groups)
        X = features.loc[validation.index]
        normal_score = weighted_r2_score(model, X, validation)
        for name, columns in column_groups.items():
            shuffled_scores = []
            for _ in range(repeats):
                shuffled = X.copy()
                shuffled[columns] = X[columns].to_numpy()[rng.permutation(len(X))]
                shuffled_scores.append(weighted_r2_score(model, shuffled, validation))
            drops.loc[fold, name] = normal_score - np.mean(shuffled_scores)
    return drops
