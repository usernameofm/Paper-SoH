import os
import numpy as np
import torch
from natsort import ns, natsorted
from sklearn.model_selection import train_test_split
from torchvision import transforms, datasets
from torch.utils.data import Dataset, DataLoader


def load_data():
    path_data = "D:\PycharmProjects\My_project\data\MIT_data\\10\Input_data"
    path_label = "D:\PycharmProjects\My_project\data\MIT_data\\10\Input_label"
    data_list = os.listdir(path_data)
    label_list = os.listdir(path_label)
    data_list = natsorted(data_list, alg=ns.PATH)
    label_list = natsorted(label_list, alg=ns.PATH)
    All_data = []
    for cell_dir in data_list:
        cell_data_path = os.path.join(path_data, cell_dir)
        cell_data_name = os.listdir(cell_data_path)
        OneCell = []
        # print(cell_data_name)
        for cell in cell_data_name:
            cell_data = os.path.join(cell_data_path, cell)
            OneCell.append(np.loadtxt(cell_data))
        All_data.append(np.array(OneCell))
    # print(np.array(All_data).shape)

    OneCell = []
    # print(label_list)
    for label in label_list:
        x = os.path.join(path_label, label)
        # print(x)
        # print(np.loadtxt(x).shape)
        OneCell.append(np.loadtxt(x))
    # print(np.array(OneCell).shape)

    return np.array(All_data), np.array(OneCell)


class MyDataset(Dataset):
    def __init__(self, data_path, label_path):
        self.data_path = data_path
        self.label_path = label_path
        self.All_Data = os.listdir(self.data_path)
        self.All_label = os.listdir(self.label_path)

        self.All_Data = natsorted(self.All_Data, alg=ns.PATH)
        self.All_label = natsorted(self.All_label, alg=ns.PATH)

    def __len__(self):
        return len(self.All_label)

    def __getitem__(self, index):
        cell_data_path = os.path.join(self.data_path, self.All_Data[index])
        cell_data_name = os.listdir(cell_data_path)
        one_data = []
        for cell in cell_data_name:
            cell_data = os.path.join(cell_data_path, cell)
            one_data.append(np.loadtxt(cell_data))
        one_data = np.array(one_data)
        one_data = np.reshape(one_data, (900, 17))

        x = os.path.join(self.label_path, self.All_label[index])
        one_label = np.loadtxt(x)

        one_data = torch.tensor(one_data, dtype=torch.float32)
        one_label = torch.tensor(one_label, dtype=torch.float32)

        return one_data, one_label

    '''
    def __getitem__(self, index):
        All_data = []
        for cell_dir in self.All_Data:
            cell_data_path = os.path.join(self.data_path, cell_dir)
            cell_data_name = os.listdir(cell_data_path)
            OneCell = []
            for cell in cell_data_name:
                cell_data = os.path.join(cell_data_path, cell)
                OneCell.append(np.loadtxt(cell_data))
            All_data.append(np.array(OneCell))
        # print(np.array(All_data).shape)

        All_label = []
        for label in self.All_label:
            x = os.path.join(self.label_path, label)
            All_label.append(np.loadtxt(x))

        All_data, All_label = np.array(All_data), np.array(All_label)

        All_data = torch.tensor(All_data, dtype=torch.float32)
        All_label = torch.tensor(All_label, dtype=torch.float32)
        # print(All_data.shape, All_label.shape)
        # All_data = All_data.reshape(19, 900, 17)
        # All_data = All_data.reshape(19, 900)
        return All_data, All_label
    '''

'''
transform = transforms.Compose([
    transforms.ToTensor(),
])

train_set = MyDataset("D:\PycharmProjects\My_project\data\MIT_data\\10\Input_data", "D:\PycharmProjects\My_project\data\MIT_data\\10\Input_label")

# train_set = datasets.MNIST(root='data/', train=True, transform=transform, download=True)

train_loader = torch.utils.data.DataLoader(
    dataset=train_set,
    batch_size=1,
    shuffle=True,
)

for epoch in range(5):
    for idx, dataset in enumerate(train_loader):
        data, label = dataset
        print(idx, data.shape, label.shape)
'''
