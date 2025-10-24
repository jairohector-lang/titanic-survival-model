import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def main():
    # 1. Load dataset
    df = pd.read_csv("titanic.csv")

    # 2. Basic EDA
    print("First 5 rows:")
    print(df.head(), "\n")

    print("Missing values (%):")
    print(df.isna().mean() * 100, "\n")

    # Survival distribution
    survival_counts = df["Survived"].value_counts()
    print("Survival counts:")
    print(survival_counts, "\n")

    # Survival rate by Sex
    survival_rate_by_sex = df.groupby("Sex")["Survived"].mean()
    print("Survival rate by sex:")
    print(survival_rate_by_sex, "\n")

    # Survival rate by Pclass
    survival_rate_by_class = df.groupby("Pclass")["Survived"].mean()
    print("Survival rate by class:")
    print(survival_rate_by_class, "\n")

    # 3. Visualizations
    # (Optional: save plots if running locally)
    survival_counts.plot(kind='bar')
    plt.title('Count of Survival (0 = Died, 1 = Survived)')
    plt.xlabel('Survived')
    plt.ylabel('Passenger Count')
    plt.tight_layout()
    plt.savefig('survival_counts.png')
    plt.clf()

    survival_rate_by_sex.plot(kind='bar')
    plt.title('Survival Rate by Sex')
    plt.ylabel('Survival Rate')
    plt.tight_layout()
    plt.savefig('survival_by_sex.png')
    plt.clf()

    survival_rate_by_class.plot(kind='bar')
    plt.title('Survival Rate by Ticket Class')
    plt.xlabel('Pclass (1 = richest, 3 = poorest)')
    plt.ylabel('Survival Rate')
    plt.tight_layout()
    plt.savefig('survival_by_class.png')
    plt.clf()

    df["Age"].hist(bins=30)
    plt.title('Age Distribution')
    plt.xlabel('Age')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig('age_distribution.png')
    plt.clf()

    # 4. Modeling pipeline
    y = df["Survived"]
    features_to_use = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    X = df[features_to_use]

    numeric_features = ["Age", "SibSp", "Parch", "Fare", "Pclass"]
    categorical_features = ["Sex", "Embarked"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # model pipeline
    model = Pipeline(steps=[
        ("preprocess", preprocess),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    # train
    model.fit(X_train, y_train)

    # evaluate
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("Accuracy:", acc)
    print("\nClassification Report:\n", report)

if __name__ == "__main__":
    main()
