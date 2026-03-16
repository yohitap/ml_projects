from housing_pkg.dataset import load_dataset
from housing_pkg.model import train_models

X, y = load_dataset()

train_models(X, y)