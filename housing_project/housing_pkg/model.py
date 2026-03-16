from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

def train_models(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(X_train_s, y_train)

    pred_lr = lr.predict(X_test_s)

    print("Linear Regression")
    print("R2:", r2_score(y_test, pred_lr))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, pred_lr)))
    print("MAE:", mean_absolute_error(y_test, pred_lr))

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    pred_rf = rf.predict(X_test)

    print("\nRandom Forest")
    print("R2:", r2_score(y_test, pred_rf))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, pred_rf)))
    print("MAE:", mean_absolute_error(y_test, pred_rf))