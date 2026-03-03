import os.path
import h5py
import random
import pickle
import scipy.io
import numpy as np
import pandas as pd
import matplotlib.image
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter, medfilt, filtfilt, butter
from scipy.ndimage import gaussian_filter

color = ['black', 'b', 'chartreuse', 'gold', 'purple']
# color = ['darkgreen', 'forestgreen', 'limegreen', 'green', 'seagreen', 'mediumseagreen', 'lime', 'springgreen', 'mediumspringgreen', 'mediumaquamarine']
color_list = ['b:', 'g--', 'r-.', 'c:']
# color = ['black', 'grey', 'b', 'royalblue', 'chartreuse', 'green', 'gold', 'goldenrod', 'purple', 'magenta']
fontx = {'family': 'serif', 'weight': 'bold', 'size': 14}
lenge_font = {'family': 'serif', 'weight': 'bold', 'size': 10}

path = "C:\\Users\Sr_Bin\Desktop\img\data"

def LoadQandV(filename):
    f = h5py.File(filename)
    list(f.keys())
    batch = f['batch']
    list(batch.keys())
    j = 0
    cell = [5, 10, 18, 23, 24, 35, 37, 38, 42, 44, 0, 3, 11, 16, 17, 19, 29, 34, 41]
    for o in cell[0:10]:
        print("cell: ", o)
        cycles = f[batch['cycles'][o, 0]]
        Q_max = []
        print(len(cycles['Qd']))

        i = 0
        # plt.figure(figsize=(5, 4))
        for per_cycle in range(len(cycles['Qd'])):
            t2V = []
            t2q = []
            t2I = []
            ts = []

            Qd = np.hstack((f[cycles['Qd'][per_cycle, 0]][()]))
            t = np.hstack((f[cycles['t'][per_cycle, 0]][()]))
            V = np.hstack((f[cycles['V'][per_cycle, 0]][()]))
            I = np.hstack((f[cycles['I'][per_cycle, 0]][()]))

            for point in range(len(Qd)):
                t_max = t[-1]
                t_min = t[0]
                tdev = (t_max - t_min) / len(Qd)
                t_need = t[0] + tdev * point
                idx = (np.abs(t - t_need)).argmin()
                t2q.append(round(Qd[idx], 5))
                t2V.append(round(V[idx], 5))
                t2I.append(round(I[idx], 5))
                ts.append(t[idx])
            # if 50 <= per_cycle <= 80:
            # if per_cycle % 200 == 0:
            # select = [1, 10, 100, 500, 800]
            # color = ['darkgreen', 'forestgreen', 'limegreen', 'green', 'seagreen', 'mediumseagreen', 'lime', 'springgreen', 'mediumspringgreen', 'mediumaquamarine']


            # for select_cycle in range(5):
            # plt.plot(ts, t2V, label=f"{per_cycle}_cycle")
            if (per_cycle == 1) | (per_cycle == 10) | (per_cycle == 100) | (per_cycle == 500) | (per_cycle == 1000):
                name_V = f"voltage_{per_cycle}_cycle.txt"
                name_I = f"current_{per_cycle}_cycle.txt"
                # V_file = os.path.join(path, name_V)
                # I_file = os.path.join(path, name_I)
                # print(V_file)
                # print(I_file)
                # np.savetxt(V_file, t2V, fmt='%.6f')
                # np.savetxt(I_file, t2I, fmt='%.6f')
                plt.plot(ts, t2I, color=color[i], linestyle='-.', marker='^', markevery=10, label=f"{per_cycle}_cycle")
                plt.xlabel("Time/min", fontdict=fontx)
                plt.ylabel("Voltage/V", fontdict=fontx)
                plt.ylabel("Current/I", fontdict=fontx)
                plt.legend(prop=lenge_font)
                plt.grid()
                i += 1
            Q_max.append(max(t2q) / 1.1)
        plt.show()
        # x_cycle = len(cycles['Qd'])
        print("Q: ", len(Q_max))
        print("j: ", j)
        # plt.plot(Q_max, color=color[j], linestyle='-.', marker='^', markevery=50, label=f'{o}_cell')
        # name_SoH = f"SoH_{o}_cycle.txt"
        # SoH_file = os.path.join(path, name_SoH)
        # np.savetxt(SoH_file, Q_max, fmt='%.6f')

        # plt.xlabel("Cycle", fontdict=fontx)
        # plt.ylabel("SoH", fontdict=fontx)
        # plt.legend(prop=lenge_font)
        j += 1
    # plt.grid()
    # plt.show()

LoadQandV('D:\PycharmProjects\My_project\\2019-01-24_batchdata_updated_struct_errorcorrect.mat')

