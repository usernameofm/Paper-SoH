import torch
import numpy as np
from math import sqrt
import xgboost as xgb
import matplotlib.pyplot as plt
from scipy.stats import stats
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score
from load_data import load_data, MyDataset
from sklearn.model_selection import train_test_split
from data.load_tt_data import load_train_data, load_test_data, load_train_ind_data, load_test_ind_data
from torch.utils.data import Dataset, DataLoader

X_train, y_train = load_train_ind_data()
X_train = X_train.reshape(18, 13 * 900)
X_test, y_test = load_test_ind_data()
X_test = X_test.reshape(1, 13 * 900)

test_set = MyDataset("D:\PycharmProjects\My_project\data\MIT_data\\10\\test_data",
                     "D:\PycharmProjects\My_project\data\MIT_data\\10\\test_label")
test_loader = torch.utils.data.DataLoader(
    dataset=test_set,
    batch_size=1,
    shuffle=True,
)

params = {
    'objective': 'reg:squarederror',
    'max_depth': 50,
    'learning_rate': 0.8,
    'n_estimators': 500,
    'verbosity': 0
}
# 17 2 6
best_tree_regressor = DecisionTreeRegressor(max_depth=17, min_samples_split=2, min_samples_leaf=6, random_state=42)
DTx = DecisionTreeRegressor()
rf_regressor = RandomForestRegressor(n_estimators=100, max_depth=18, random_state=42)
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)
model = torch.load("CNNLSTM_model_0065.pth")

best_tree_regressor.fit(X_train, y_train)
DTx.fit(X_train, y_train)
rf_regressor.fit(X_train, y_train)
bst = xgb.train(params, dtrain)
for idx, dataset in enumerate(test_loader):
    data, label = dataset
    print(idx, data.shape, label.shape)
    data = data.reshape(1, 1, 900, 17)
    DL_result = model(data)
    DL_result = DL_result.detach().numpy()
    label = label.detach().numpy().T

DT_result = best_tree_regressor.predict(X_test)
DTx_result = DTx.predict(X_test)
RF_result = rf_regressor.predict(X_test)
xgb_result = bst.predict(dtest)

DT_Error = (y_test - DT_result) / 1.1
DTx_Error = (y_test - DTx_result) / 1.1
RF_Error = (y_test - RF_result) / 1.1
xgb_Error = (y_test - xgb_result) / 1.1
DL_Error = (y_test - DL_result) / 1.1

DT_mse = sqrt(mean_squared_error(y_test, DT_result))
DT_mae = mean_absolute_error(y_test, DT_result)
DT_abs_err = max(np.abs(y_test - DT_result).reshape(900))
DT_mape = mean_absolute_percentage_error(y_test, DT_result)

DTx_mse = sqrt(mean_squared_error(y_test, DTx_result))
DTx_mae = mean_absolute_error(y_test, DTx_result)
DTx_abs_err = max(np.abs(y_test - DTx_result).reshape(900))
DTx_mape = mean_absolute_percentage_error(y_test, DTx_result)

RF_mse = sqrt(mean_squared_error(y_test, RF_result))
RF_mae = mean_absolute_error(y_test, RF_result)
RF_abs_err = max(np.abs(y_test - RF_result).reshape(900))
RF_mape = mean_absolute_percentage_error(y_test, RF_result)

xgb_mse = sqrt(mean_squared_error(y_test, xgb_result))
xgb_mae = mean_absolute_error(y_test, xgb_result)
xgb_abs_err = max(np.abs(y_test - xgb_result).reshape(900))
xgb_mape = mean_absolute_percentage_error(y_test, xgb_result)

DL_mse = sqrt(mean_squared_error(y_test, DL_result))
DL_mae = mean_absolute_error(y_test, DL_result)
DL_abs_err = max(np.abs(y_test - DL_result).reshape(900))
DL_mape = mean_absolute_percentage_error(y_test, DL_result)

print("    WDT->DT     DTx->WPA-DT     RF->RF     xgb->CNN     DL->LSTM")
print("RMSE:", DT_mse, DTx_mse, RF_mse, xgb_mse, DL_mse)
print("MAE:", DT_mae, DTx_mae, RF_mae, xgb_mae, DL_mae)
print("MAPE:", DT_mape, DTx_mape, RF_mape, xgb_mape, DL_mape)
print("Max:", DT_abs_err, DTx_abs_err, RF_abs_err, xgb_abs_err, DL_abs_err)

plt.plot(y_test.T, linestyle='--', color='black', label='True_SoH', linewidth=2.0)
plt.plot(DT_result.T, color='b', label='DT->WPA-DT', linewidth=2.0)
plt.plot(DTx_result.T, color='green', label='DTx->DT', linewidth=2.0)
plt.plot(RF_result.T, color='chartreuse', label='RF->RF', linewidth=2.0)
plt.plot(xgb_result.T, color='gold', label='xgb->CNN', linewidth=2.0)
plt.plot(DL_result.T, color='purple', label='CNNLSTM->LSTM', linewidth=2.0)
plt.xlabel('cycle')
plt.ylabel('SoH')
plt.legend()
plt.grid()

'''
# plt.savefig("C:\\Users\Sr_Bin\Desktop\\result\my_data\\article\image\\final\\MIT\\comparsion\\34SoH.png")
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\DT_result.txt", DT_result.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\DTx_result.txt", DTx_result.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\RF_result.txt", RF_result.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\\xgb_result.txt", xgb_result.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\DL_result.txt", DL_result.T, fmt='%.6f')
'''

plt.figure()
plt.plot(DT_Error.T, color='b', label='DT_Error')
plt.plot(DTx_Error.T, color='green', label='DTx_Error')
plt.plot(RF_Error.T, color='chartreuse', label='RF_Error')
plt.plot(xgb_Error.T, color='gold', label='xgb_Error')
plt.plot(DL_Error.T, color='purple', label='DL_Error')
plt.xlabel('cycle')
plt.ylabel('SoHError')
plt.legend()
plt.grid()

'''
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\DT_Error.txt", DT_Error.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\DTx_Error.txt", DTx_Error.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\RF_Error.txt", RF_Error.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\\xgb_Error.txt", xgb_Error.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\DL_Error.txt", DL_Error.T, fmt='%.6f')
'''
plt.show()
