from sklearn.datasets import load_iris

def load_data():
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    names = iris.target_names
    return X, y, names