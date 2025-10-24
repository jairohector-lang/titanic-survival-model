# Titanic Survival Prediction Project

## 1. Goal
Build a machine learning model that predicts whether a Titanic passenger survived (1) or not (0), using passenger information such as age, sex, ticket class, and fare paid.

## 2. Dataset
- Source: titanic.csv (provided)
- Rows: 891
- Columns: 12
- Target variable: `Survived` (0 = did not survive, 1 = survived)

Main columns used as predictors:
- Pclass (ticket class: 1st, 2nd, 3rd)
- Sex
- Age
- SibSp (# siblings/spouses aboard)
- Parch (# parents/children aboard)
- Fare (ticket price)
- Embarked (port of embarkation: C, Q, S)

Columns like Name, Ticket, and Cabin were not used in this first version of the model because they are either text-heavy or too incomplete.

## 3. Exploratory Data Analysis (EDA)
I checked basic survival patterns and created visualizations (see `survival_counts.png`, `survival_by_sex.png`, `survival_by_class.png`, `age_distribution.png`).

Key insights:
- Women had a much higher survival rate than men.
- 1st class passengers had a higher survival rate than 2nd and 3rd class passengers.
- Younger passengers and passengers who paid higher fares tended to survive more often.

I also looked at missing values. `Age` had missing values (~20%). `Cabin` was missing a lot (~77%), so we dropped it from the model.

## 4. Modeling Approach
### 4.1 Train/Test Split
The data was split into:
- 80% training data
- 20% testing data
using `train_test_split` with `stratify=y` to keep the same survival ratio in both sets.

### 4.2 Preprocessing
Machine learning models need numeric features and no missing values, so I built a preprocessing pipeline using scikit-learn:

- For numeric features (`Age`, `SibSp`, `Parch`, `Fare`, `Pclass`):
  - Fill missing values with the median
  - Standardize (scale) values

- For categorical features (`Sex`, `Embarked`):
  - Fill missing with the most frequent value
  - Convert categories to one-hot encoded columns (0/1 dummy variables)

This was done using:
- `SimpleImputer`
- `StandardScaler`
- `OneHotEncoder`
- `ColumnTransformer`

### 4.3 Model
I trained a `LogisticRegression` model with `max_iter=1000`. Logistic Regression is a common classification model that works well for yes/no predictions and is easy to interpret.

I wrapped preprocessing + model together in a scikit-learn `Pipeline`, so the same steps will always apply consistently to new data.

## 5. Results
The model was evaluated on the held-out 20% test set that the model did not see during training.

**Accuracy:** 0.8045

This means the model correctly predicts survival about 80.45% of the time on unseen passengers.

Below is the classification report from scikit-learn, which includes precision, recall, and f1-score. These metrics tell us how well the model identifies survivors vs non-survivors:

```
              precision    recall  f1-score   support

           0       0.81      0.89      0.85       110
           1       0.79      0.67      0.72        69

    accuracy                           0.80       179
   macro avg       0.80      0.78      0.79       179
weighted avg       0.80      0.80      0.80       179

```

## 6. Key Findings
- Gender (Sex) is one of the strongest predictors of survival. Females had a much higher chance to survive.
- Passenger class (Pclass) also matters. 1st class passengers were more likely to survive than 3rd class passengers.
- Higher Fare (which is related to socioeconomic status / cabin location) is associated with higher survival.
- Age also plays a role: children and younger passengers had better chances than many adults.

## 7. Next Steps / Possible Improvements
If we wanted to improve the model further, we could:
1. Feature engineering:
   - Create `FamilySize = SibSp + Parch + 1`
   - Create `IsAlone = 1 if FamilySize == 1 else 0`
2. Try more powerful models like Random Forest or Gradient Boosting and compare their accuracy.
3. Hyperparameter tuning (GridSearchCV / cross-validation).
4. Handle outliers in Fare and Age more carefully.

## 8. Files in this project
- `titanic.csv` - the dataset
- `titanic_model.py` - Python script with the full code (load data, explore, train model, evaluate)
- `README.md` - this report
- `survival_counts.png` - bar chart of survivors vs non-survivors
- `survival_by_sex.png` - bar chart of survival rate by gender
- `survival_by_class.png` - bar chart of survival rate by passenger class
- `age_distribution.png` - histogram of passenger ages

## 9. Summary
We built a reproducible machine learning pipeline to predict survival on the Titanic using basic passenger information. The final Logistic Regression model reached about 80.45% accuracy on unseen data. Survival was strongly related to gender and passenger class, which matches historical accounts of the Titanic evacuation policy ("women and children first").
