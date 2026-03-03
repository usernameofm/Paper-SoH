import numpy as np
import torch
import torch.nn as nn
from load_data import MyDataset
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

# Best: CNNLSTM_model.pth
# Second: CNNLSTM_model_002.pth
# thrid: CNNLSTM_model_0065.pth
model = torch.load("CNNLSTM_model.pth")

# model.eval()
test_set = MyDataset("D:\PycharmProjects\My_project\data\MIT_data\\19\\test_data", "D:\PycharmProjects\My_project\data\MIT_data\\19\\test_label")
test_loader = torch.utils.data.DataLoader(
    dataset=test_set,
    batch_size=1,
    shuffle=True,
)

for idx, dataset in enumerate(test_loader):
    data, label = dataset
    print(idx, data.shape, label.shape)
    data = data.reshape(1, 1, 900, 17)
    result = model(data)

    result = result.detach().numpy().T
    label = label.detach().numpy().T
    # result = gaussian_filter(result, sigma=20)

Error = label - result
plt.plot(result,  color='blue', label='predict')
plt.plot(label, linestyle='--', color='r', label='True_SoH')
plt.xlabel('cycle')
plt.ylabel('SoH')
plt.legend()
plt.grid()

plt.figure()
plt.plot(Error, linestyle=':', color='r', label='true')
plt.grid()
plt.legend()

mse = np.sqrt(mean_squared_error(label, result))
mae = mean_absolute_error(label, result)
abs_err = max(np.abs(label-result).reshape(900))
mape = mean_absolute_percentage_error(label, result)

print("Final MSE:", mse)
print("Final MAE:", mae)
print("Final abs:", abs_err)
print("Final MAPE:", mape)
plt.show()

