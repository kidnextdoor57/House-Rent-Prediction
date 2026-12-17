# House Rent Prediction

A regression project that predicts the rent of houses, apartments, and flats across major Indian cities. The model is a **CatBoost regressor** wrapped in a scikit-learn pipeline, with the target (rent) log-transformed to handle its heavily skewed distribution. Because expensive listings are rare and hard to predict, training also gives those listings extra weight. The repo includes an API for serving predictions and an MLflow script for tracking experiments.

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Requirements](#requirements)
- [Possible Improvements](#possible-improvements)
- [Acknowledgements](#acknowledgements)

## Overview

| | |
|---|---|
| **Task** | Regression: predict the `Rent` of a rental listing |
| **Model** | `CatBoostRegressor` inside a scikit-learn `Pipeline` |
| **Target transform** | `log1p` for training, `expm1` to convert predictions back to rupees |
| **Sample weights** | High-rent ("rare") training listings are weighted x4.54 so the model pays more attention to them |
| **Evaluation** | Test-set MAE and predicted vs. actual rent on a held-out test set (949 listings), plus a comparison of MAE, RMSE and bias across sample-weight settings |
| **Notebook** | `notebooks/house_rent_prediction.ipynb` |
| **Extras** | Prediction API (`api/rent_api.py`) and MLflow experiment tracking (`mlflow/rent_mlflow.py`) |

Rent prices vary enormously between cities and property types, and most listings sit at the low end with a long tail of expensive properties. Training on the log of the rent makes the target more evenly distributed, which usually helps tree-based models learn the pattern more reliably.

## Dataset

**Source:** [House Rent Prediction Dataset on Kaggle](https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset) by Sourav Banerjee

The dataset contains about 4,700 rental listings (houses, apartments, and flats) across six Indian cities: Bangalore, Chennai, Delhi, Hyderabad, Kolkata, and Mumbai. It has 12 columns:

| Column | Description |
|---|---|
| `Posted On` | Date the listing was posted |
| `BHK` | Number of bedrooms, hall, and kitchen |
| `Rent` | Rent of the property in Indian rupees (**target**) |
| `Size` | Size of the property in square feet |
| `Floor` | Floor the property is on and total floors in the building (e.g. `Ground out of 2`, `1 out of 3`) |
| `Area Type` | How the size is measured (`Super Area`, `Carpet Area`, or `Built Area`) |
| `Area Locality` | Locality of the property |
| `City` | City where the property is located |
| `Furnishing Status` | `Furnished`, `Semi-Furnished`, or `Unfurnished` |
| `Tenant Preferred` | Type of tenant preferred (`Bachelors`, `Family`, or `Bachelors/Family`) |
| `Bathroom` | Number of bathrooms |
| `Point of Contact` | Whom to contact about the listing (e.g. `Contact Owner`, `Contact Agent`) |

`House_Rent_Dataset.csv` is in the `data/` folder of this repo. If you need a fresh copy, download it from the Kaggle link above. Please check the dataset's page on Kaggle for its license and attribution terms.

## Approach

1. **Load the data** with pandas and split it into training and testing sets (949 listings are held out for testing).
2. **Preprocess the features** with a scikit-learn preprocessing step (`preprocessed`) that is included as the first stage of the pipeline, so exactly the same transformations are applied to the training and test data.
3. **Train a CatBoost regressor** (`random_state=43`) as the final stage of the pipeline.
4. **Transform the target.** The whole pipeline is wrapped in a `TransformedTargetRegressor`, which fits the model on `log1p(rent)` and automatically converts predictions back to rupees with `expm1`.
5. **Weight the expensive listings.** Rents above a cutoff (`cut`) form a rare, high-rent tail that the model under-predicts, while the rest of the data is the "body". During training, the rare listings get a larger sample weight. Three settings were compared (x1.00, x4.54 and x20.57) and the final model uses x4.54.

   ```python
   cat_model = CatBoostRegressor(random_state=43, verbose=0)

   piper = TransformedTargetRegressor(
       regressor=Pipeline(steps=[('prep', preprocessed),
                                 ('model', cat_model)]),
       func=np.log1p,
       inverse_func=np.expm1
   )

   piper.fit(x_train, y_train,
             model__sample_weight=np.where(y_train > cut, 4.54, 1.0))
   predicts = piper.predict(x_test)
   mae = mean_absolute_error(y_test, predicts)
   ```

6. **Evaluate** by reporting the mean absolute error on the test set and comparing predicted and actual rent in a results table and a scatter plot. The weighting experiment reports MAE, RMSE and bias separately for all, body and rare listings.

## Results

### Sample predictions

A comparison of actual and predicted rent (in rupees) on the first few test listings:

| Actual | Predicted | Error (predicted − actual) |
|---:|---:|---:|
| 4,000 | 10,562 | 6,562 |
| 7,500 | 7,597 | 97 |
| 13,000 | 11,604 | −1,396 |
| 20,000 | 13,472 | −6,528 |
| 7,000 | 7,064 | 64 |

### Evaluation metrics

Final model (CatBoost, rare listings weighted x4.54), evaluated on the held-out test set:

| Metric | Value |
|---|---|
| MAE | 14,324.62 |
| RMSE | _add value_ |
| R² | _add value_ |

### Weighting the expensive listings

Listings with a rent above the cutoff `cut` are "rare" (the high-rent tail) and everything else is the "body". The table compares three weights for the rare listings. Bias is the average of predicted − actual rent, so a negative value means under-prediction. These figures come from the notebook's weighting experiment, so they differ slightly from the final test-set MAE above.

| Rare weight | Listings | MAE | RMSE | Bias |
|---|---|---:|---:|---:|
| x1.00 | all | 13,861 | 113,929 | −5,694 |
| x1.00 | body | 7,422 | 14,369 | 31 |
| x1.00 | rare | 146,440 | 525,354 | −123,577 |
| **x4.54 (used)** | all | 14,277 | 113,853 | −3,763 |
| **x4.54 (used)** | body | 8,362 | 17,341 | 1,363 |
| **x4.54 (used)** | rare | 136,082 | 523,144 | −109,316 |
| x20.57 | all | 15,455 | 113,969 | −1,996 |
| x20.57 | body | 9,718 | 21,405 | 2,857 |
| x20.57 | rare | 133,583 | 520,588 | −101,927 |

What the table shows:

- **Upweighting helps the expensive listings.** Rare-listing MAE falls from 146,440 to 136,082 (x4.54) and 133,583 (x20.57), and the under-prediction bias shrinks from −123,577 to −101,927.
- **It costs accuracy on typical listings.** Body MAE rises from 7,422 to 8,362 (x4.54) and 9,718 (x20.57), and overall MAE rises from 13,861 to 15,455.
- **x4.54 sits between the two extremes.** It gives most of the improvement on rare listings without the larger loss on the body of the data.
- **Rare listings are still far off.** Their MAE stays above 130,000 at every weight, and overall RMSE barely moves (about 114,000) because it is dominated by a few extreme rents.

### Predicted vs. actual rent

![Predicted vs Actual Rent](images/predicted_vs_actual.png)

What the plot shows:

- For typical rents (roughly under 50,000), predictions sit close to the red "Perfect Prediction" line, which is where most of the listings are.
- As actual rent increases, the points spread out more and the model tends to **under-predict** expensive properties. High-end listings are rare in the data, so the model has fewer examples to learn from. Giving those listings a larger sample weight (see above) reduces the under-prediction but does not remove it.
- The axes are limited to the 99th percentile of actual rent so that a few extreme outliers don't squash the rest of the plot.

## Project Structure

```
House-Rent-Prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── api/
│   └── rent_api.py                    # API for serving predictions
├── artifacts/
│   └── models/
│       └── ames_pipeline.pkl          # saved trained pipeline
├── catboost_info/                     # CatBoost training logs (auto-generated)
├── data/
│   └── House_Rent_Dataset.csv         # dataset (from Kaggle)
├── mlflow/
│   └── rent_mlflow.py                 # MLflow experiment tracking
├── notebooks/
│   └── house_rent_prediction.ipynb    # main notebook
├── src/                               # reusable source code
└── images/
    └── predicted_vs_actual.png        # plot used in this README
```

| Folder / file | What it holds |
|---|---|
| `api/` | `rent_api.py`, an API for serving rent predictions |
| `artifacts/models/` | The saved, trained pipeline (`.pkl`). Load it with the same scikit-learn and CatBoost versions it was saved with, and only from sources you trust |
| `catboost_info/` | Files CatBoost writes while training (loss curves, logs). Safe to delete; they are regenerated on each run |
| `data/` | The rent dataset |
| `mlflow/` | `rent_mlflow.py`, a script for tracking model runs with MLflow |
| `notebooks/` | The analysis notebook: preprocessing, sample-weight experiment, final model and evaluation |
| `src/` | Reusable source code, kept out of the notebook |
| `images/` | Figures used in this README |

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/kidnextdoor57/House-Rent-Prediction.git
   cd House-Rent-Prediction
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. The dataset is already in `data/House_Rent_Dataset.csv`. If you need a fresh copy, download it from [Kaggle](https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset) and place it in the `data/` folder.
4. Launch Jupyter and run all cells from top to bottom:

   ```bash
   jupyter notebook notebooks/house_rent_prediction.ipynb
   ```

### Track runs with MLflow

`mlflow/rent_mlflow.py` logs model runs with MLflow. Run it from the project root, then open the MLflow UI to compare runs:

```bash
python mlflow/rent_mlflow.py
mlflow ui
```

### Run the prediction API

`api/rent_api.py` serves predictions from the saved pipeline in `artifacts/models/`. _Add the command used to start it (for example the `uvicorn` or `flask run` command) and an example request._

## Requirements

- Python 3.9+
- pandas
- numpy
- scikit-learn
- catboost
- matplotlib
- jupyter
- mlflow
- _API dependencies: add the web framework used in `api/rent_api.py`_

Install everything with:

```bash
pip install pandas numpy scikit-learn catboost matplotlib jupyter mlflow
```

## Possible Improvements

- Report RMSE and R² for the final test set alongside the MAE, and add cross-validation for a more reliable estimate.
- Tune CatBoost hyperparameters (depth, learning rate, iterations, regularization).
- Pass categorical columns such as `City`, `Area Locality`, and `Furnishing Status` directly to CatBoost through `cat_features` instead of encoding them manually.
- Engineer extra features, such as the floor number and building height extracted from the `Floor` column, or rent per square foot by city.
- High-rent listings are still under-predicted even with sample weights. Try tuning the cutoff and weight further, using a loss function that is more robust to outliers, or modelling each city separately.
- Compare against other models such as LightGBM, XGBoost, and Random Forest.
- Inspect feature importance to see what drives rent the most.
- Handle unseen categories more carefully. The notebook warns that some categories in the test data were not seen during training, and the encoder sets them to all zeros.

## Acknowledgements

- Dataset: [House Rent Prediction Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/house-rent-prediction-dataset) by Sourav Banerjee on Kaggle.
- Model built with [CatBoost](https://catboost.ai/) and [scikit-learn](https://scikit-learn.org/).
