from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer

def preprocess(df):

    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

    features = ["Pclass", "Sex", "Age", "Fare", "FamilySize", "IsAlone"]

    X = df[features].copy()
    y = df["Survived"]

    X["Sex"] = LabelEncoder().fit_transform(X["Sex"])

    X["Age"] = SimpleImputer(strategy="median").fit_transform(X[["Age"]])

    X["Fare"] = X["Fare"].fillna(X["Fare"].median())

    return X, y