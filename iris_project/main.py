from iris_pkg.dataset import load_data
from iris_pkg.model import train_model

X, y, names = load_data()

train_model(X, y, names)