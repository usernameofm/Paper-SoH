import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from CNNLSTM import CNNLSTMRegressor
from CNN import CNNnet
from load_data import MyDataset
from torch.utils.data import Dataset, DataLoader


loss_list = []
input_size = 1024
hidden_size = 512
num_layers = 32
output_size = 900

train_set = MyDataset("D:\PycharmProjects\My_project\data\MIT_data\\10\Input_data", "D:\PycharmProjects\My_project\data\MIT_data\\10\Input_label")


# 创建模型实例
model = CNNLSTMRegressor(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, output_size=output_size)
# model2 = CNNnet()

criterion = nn.MSELoss(reduction='mean')
# lr = 0.002
optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
# loss_func = nn.BCELoss(reduction='mean')
# optimizer = torch.optim.Adam(model.parameters(), lr=0.006, weight_decay=0.00001)
# print(cell)

train_loader = torch.utils.data.DataLoader(
    dataset=train_set,
    batch_size=1,
    shuffle=True,
)


def train_net():
    for epoch in range(3):
        for idx, dataset in enumerate(train_loader):
            data, label = dataset
            # print(idx, data.shape, label.shape)
            data = data.reshape(1, 1, 900, 17)
            optimizer.zero_grad()
            result = model(data)
            loss = criterion(result, label)
            loss_list.append(loss.item())
            # 反向传播和优化
            print("epoch: ", epoch)
            print("loss: ", loss.item())
            print("*******************", "\n")
            loss.backward()
            optimizer.step()


train_net()
plt.figure()
plt.plot(loss_list)
plt.show()
# torch.save(model, '.\\CNNLSTM_model_test.pth')

# model = CNNRegressor()
# a = torch.randn(1, 1, 900, 17)
# b = model(a)
# 打印模型结构
# print(b.shape)

