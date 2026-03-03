from math import sqrt

import numpy as np
import xgboost as xgb
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import matplotlib.pyplot as plt

from data.load_tt_data import load_train_data, load_test_data
from load_data import load_data
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import gaussian_filter

# Load dataset
X_train, y_train = load_train_data()
X_train = X_train.reshape(18, 17*900)
X_test, y_test = load_test_data()
X_test = X_test.reshape(1, 17*900)

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)


# Convert dataset to DMatrix format
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# Define hyperparameters
params = {
    'objective': 'reg:squarederror',
    'max_depth': 50,
    'learning_rate': 0.8,
    'n_estimators': 500,
    'verbosity': 0
}

# Train the XGBoost model
bst = xgb.train(params, dtrain)

y_pred_test = bst.predict(dtest)

# Evaluate model
# mse_train = mean_squared_error(y_train, y_pred_train)
y_pred_test = gaussian_filter(y_pred_test, sigma=2)

Error = y_test - y_pred_test
plt.plot(y_test.T, color='blue', label='pred')
plt.plot(y_pred_test.T, linestyle='--', color='r', label='true')
plt.grid()
plt.legend()
plt.savefig("C:\\Users\Sr_Bin\Desktop\\result\my_data\\article\image\\final\XGBoost\\29SoH.png")

plt.figure()
plt.plot(Error.T, linestyle=':', color='r', label='true')
plt.grid()
plt.legend()
plt.savefig("C:\\Users\Sr_Bin\Desktop\\result\my_data\\article\image\\final\XGBoost\\29Error.png")

mse = sqrt(mean_squared_error(y_test, y_pred_test))
mae = mean_absolute_error(y_test, y_pred_test)
abs_err = max(np.abs(y_test - y_pred_test).reshape(900))
mape = mean_absolute_percentage_error(y_test, y_pred_test)

print("Final RMSE:", mse)
print("Final MAE:", mae)
print("Final abs:", abs_err)
print("Final MAPE:", mape)

plt.show()
