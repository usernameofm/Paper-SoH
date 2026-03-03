import os
import numpy as np
from matplotlib import pyplot as plt
from natsort import ns, natsorted
from sklearn.preprocessing import MinMaxScaler


def load_train_ind_data():
    path_data = "D:\PycharmProjects\My_project\data\MIT_data_indirect\\17\Input_data"
    path_label = "D:\PycharmProjects\My_project\data\MIT_data_indirect\\17\Input_label"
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
    # print(np.array(All_data).shape)
    All_data = np.nan_to_num(All_data, nan=0)
    return np.array(All_data), np.array(OneCell)


def load_test_ind_data():
    path_data = "D:\PycharmProjects\My_project\data\MIT_data_indirect\\17\\test_data"
    path_label = "D:\PycharmProjects\My_project\data\MIT_data_indirect\\17\\test_label"
    data_list = os.listdir(path_data)
    label_list = os.listdir(path_label)
    # print(data_list, label_list)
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
    # OneCell = np.array(OneCell).reshape(130)
    All_data = np.nan_to_num(All_data, nan=0)
    return np.array(All_data), np.array(OneCell)


def load_train_data(path_data, path_label):
    # path_data = "D:\PycharmProjects\My_project\data\MIT_data\\10\Input_data"
    # path_label = "D:\PycharmProjects\My_project\data\MIT_data\\10\Input_label"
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
    # print(np.array(All_data).shape)
    All_data = np.nan_to_num(All_data, nan=0)
    return np.array(All_data), np.array(OneCell)


def load_test_data(path_data, path_label):
    # path_data = "D:\PycharmProjects\My_project\data\MIT_data\\10\\test_data"
    # path_label = "D:\PycharmProjects\My_project\data\MIT_data\\10\\test_label"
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
    # print(np.array(All_data).shape)
    All_data = np.nan_to_num(All_data, nan=0)
    return np.array(All_data), np.array(OneCell)
