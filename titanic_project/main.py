from titanic_pkg.loader import load_data
from titanic_pkg.preprocess import preprocess
from titanic_pkg.model import train_model

df = load_data()

X, y = preprocess(df)

train_model(X, y)