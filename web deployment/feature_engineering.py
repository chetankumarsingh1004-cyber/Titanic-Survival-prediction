import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def feature_engineering(df):

    df = df.copy()

    df["Title"] = df["Name"].str.extract(r",\s*([^.]*)\.")

    df["TicketPrefix"] = (
        df["Ticket"]
        .str.replace(r"\d", "", regex=True)
        .str.replace(r"[\s./]+", "", regex=True)
    )

    df["TicketNumber"] = pd.to_numeric(
        df["Ticket"].str.extract(r"(\d+)$")[0],
        errors="coerce"
    )

    df["TicketGroupSize"] = df.groupby("Ticket")["Ticket"].transform("count")

    df["cabin_notation"] = df["Cabin"].str[0]

    # Remove columns you don't want to use
    X = df.drop(
        ["Survived", "PassengerId", "Name", "Ticket", "Cabin"],
        axis=1,
        errors="ignore"
    )
    return X


class FeatureEngineering(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return feature_engineering(X)
