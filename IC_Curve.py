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


def LoadQandV(filename):

    f = h5py.File(filename)
    list(f.keys())
    batch = f['batch']
    list(batch.keys())
    cell = [0, 3, 11, 16, 17, 19, 29, 34, 41]
    x_label_cycle = np.linspace(0, 900, 900)
    for o in cell:
        cycles = f[batch['cycles'][o, 0]]

        V_integral_list = []

        t_DC240 = []
        t_DC320 = []
        t_DC360 = []
        t_DC300 = []
        V_DC_300to240_slope = []
        V_DC_360to320_slope = []

        t_DC_310to320 = []
        t_DC_325to360 = []
        EVD_DC_310to320 = []
        EVD_DC_325to360 = []

        t_C_280to340 = []
        t_C_350to358 = []
        EVD_C_280to340 = []
        EVD_C_350to358 = []
        for per_cycle in range(900):
            # t2qd = []
            # t2qc = []
            t2V = []
            ts = []

            Qd = np.hstack((f[cycles['Qd'][per_cycle, 0]][()]))
            t = np.hstack((f[cycles['t'][per_cycle, 0]][()]))
            V = np.hstack((f[cycles['V'][per_cycle, 0]][()]))

            for point in range(len(Qd)):
                t_max = t[-1]
                t_min = t[0]
                tdev = (t_max - t_min) / len(Qd)
                t_need = t[0] + tdev * point
                idx = (np.abs(t - t_need)).argmin()
                # t2qd.append(round(Qd[idx], 5))
                # t2qc.append(round(Qc[idx], 5))
                t2V.append(round(V[idx], 5))
                ts.append(t[idx])
            # plt.plot(ts, t2V, label=f'{}')
            t2V = gaussian_filter(t2V, sigma=0.5)
            # 电压导数
            # dV_dt = np.gradient(t2V, ts)
            # dV_dt[np.isnan(dV_dt)] = 0
            # dV_dt_filter = gaussian_filter(dV_dt, sigma=1)
            for point in range(len(t2V)):
                # 割线斜率 先获取两端点对应的时间
                if ts[point] >= 19:
                    if abs(t2V[point] - 3) <= 0.01:
                        t_DC300.append(ts[point])
                    if abs(t2V[point] - 2.4) <= 0.01:
                        t_DC240.append(ts[point])
                    if abs(t2V[point] - 3.2) <= 0.01:
                        t_DC320.append(ts[point])
                    if abs(t2V[point] - 3.6) <= 0.01:
                        t_DC360.append(ts[point])

                # EVD 先获取等电压差的时间段长度
                if 0 <= ts[point] <= 2.5:
                    if 2.8 <= t2V[point] <= 3.4:
                        t_C_280to340.append(ts[point])
                if 11 <= ts[point] <= 18:
                    if 3.5 <= t2V[point] < 3.58:
                        t_C_350to358.append(ts[point])

                if 18 <= ts[point] <= 35:
                    if 3.25 <= t2V[point] < 3.6:
                        t_DC_325to360.append(ts[point])
                    if 3.1 <= t2V[point] < 3.2:
                        t_DC_310to320.append(ts[point])
            # 遍历一个循环的电压点完毕 len(t2V)
            # 计算割线斜率及EVD

            if np.isnan(np.mean(t_DC240)):
                # V_DC_300to240_slope.append((3 - 2.4) / (np.mean(t_DC300) - 38))
                V_DC_300to240_slope.append(-0.26)
            else:
                V_DC_300to240_slope.append((3 - 2.4) / (np.mean(t_DC300) - np.mean(t_DC240)))
            V_DC_360to320_slope.append((3.6 - 3.2) / (np.mean(t_DC360) - np.mean(t_DC320)))

            # EVD
            EVD_C_280to340.append(abs(t_C_280to340[-1] - t_C_280to340[0]))
            EVD_C_350to358.append(abs(t_C_350to358[-1] - t_C_350to358[0]))

            EVD_DC_310to320.append(abs(t_DC_310to320[-1] - t_DC_310to320[0]))
            EVD_DC_325to360.append(abs(t_DC_325to360[-1] - t_DC_325to360[0]))
            # fig, ax1 = plt.subplots()
            # ax1.plot(ts, t2V, label='V', color='r')
            # plt.legend(loc='upper right')
            # ax2 = ax1.twinx()
            # ax2.plot(ts, dV_dt_filter, label='diff', color='b')
            # plt.legend(loc='lower right')
            # plt.grid()
            # plt.show()

            # 电压积分
            # 电压积分求面积
            V_integral = np.trapz(t2V, ts)
            V_integral_list.append(V_integral)
            # 电压曲线
            if per_cycle % 100 == 0:
                plt.plot(ts, t2V, label=f'{per_cycle}_cycle')
                plt.xlabel('time/min')
                plt.ylabel('U/V')
                plt.legend()
                plt.grid()
            if per_cycle % 200 == 0:
                print("*******第", o, "节电池, 共计900次循环,第", per_cycle, "次结束*******\n")
            # print(len(EVD_DC_325to360), len(EVD_DC_310to320), len(EVD_C_350to360), len(EVD_C_320to340))

        # EVD_C_350to360 = gaussian_filter(EVD_C_350to360, sigma=5)
        V_DC_300to240_slope = gaussian_filter(V_DC_300to240_slope, sigma=2)
        V_DC_360to320_slope = gaussian_filter(V_DC_360to320_slope, sigma=3)
        V_integral_list = gaussian_filter(V_integral_list, sigma=3)
        EVD_DC_325to360 = gaussian_filter(EVD_DC_325to360, sigma=3)
        EVD_DC_310to320 = gaussian_filter(EVD_DC_310to320, sigma=3)
        EVD_C_280to340 = gaussian_filter(EVD_C_280to340, sigma=3)
        EVD_C_350to358 = gaussian_filter(EVD_C_350to358, sigma=3)

        plt.figure()
        plt.scatter(x_label_cycle, V_DC_300to240_slope, label='slope_DC_300to240')
        plt.scatter(x_label_cycle, V_DC_360to320_slope, label='slope_DC_360to320')
        plt.xlabel('cycle')
        plt.ylabel('value')
        plt.legend()
        plt.grid()
        
        plt.figure()
        plt.scatter(x_label_cycle, V_integral_list, label='V_integral')
        plt.xlabel('cycle')
        plt.ylabel('value')
        plt.legend()
        plt.grid()

        plt.figure()
        plt.scatter(x_label_cycle, EVD_DC_325to360, label='EVD_DC_325to360')
        plt.scatter(x_label_cycle, EVD_DC_310to320, label='EVD_DC_310to320')
        plt.scatter(x_label_cycle, EVD_C_280to340, label='EVD_C_280to340')
        plt.scatter(x_label_cycle, EVD_C_350to358, label='EVD_C_350to358')
        plt.xlabel('cycle')
        plt.ylabel('time/min')
        plt.legend()
        plt.grid()
        # plt.show()


        path = "D:\PycharmProjects\My_project\data\Input_data"
        name1 = f"{o}_cell_V_integral.txt"
        name2 = f"{o}_cell_DC_300to240_slope.txt"
        name3 = f"{o}_cell_DC_360to320_slope.txt"
        name4 = f"{o}_cell_DC_325to360_EVD.txt"
        name5 = f"{o}_cell_DC_310to320_EVD.txt"
        name6 = f"{o}_cell_C_280to340_EVD.txt"
        name7 = f"{o}_cell_C_350to358_EVD.txt"

        list_filename1 = os.path.join(path, name1)
        list_filename2 = os.path.join(path, name2)
        list_filename3 = os.path.join(path, name3)
        list_filename4 = os.path.join(path, name4)
        list_filename5 = os.path.join(path, name5)
        list_filename6 = os.path.join(path, name6)
        list_filename7 = os.path.join(path, name7)
        print(list_filename1)
        print(list_filename2)
        print(list_filename3)
        print(list_filename4)
        print(list_filename5)
        print(list_filename6)
        print(list_filename7)

        np.savetxt(list_filename1, V_integral_list, fmt='%.5f')
        np.savetxt(list_filename2, V_DC_300to240_slope, fmt='%.5f')
        np.savetxt(list_filename3, V_DC_360to320_slope, fmt='%.5f')
        np.savetxt(list_filename4, EVD_DC_325to360, fmt='%.5f')
        np.savetxt(list_filename5, EVD_DC_310to320, fmt='%.5f')
        np.savetxt(list_filename6, EVD_C_280to340, fmt='%.5f')
        np.savetxt(list_filename7, EVD_C_350to358, fmt='%.5f')
        # print("*************电池cell结束*************")


LoadQandV('D:\PycharmProjects\My_project\kneepoint\\2019-01-24_batchdata_updated_struct_errorcorrect.mat')

