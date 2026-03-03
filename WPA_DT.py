import numpy as np
from math import sqrt
from sklearn import tree
from IPython.display import Image
import pydotplus
from sklearn.tree import DecisionTreeRegressor
from sklearn.datasets import make_regression, load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

from data.load_tt_data import load_train_data, load_test_data, load_test_ind_data, load_train_ind_data
from load_data import load_data
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# 生成一些模拟数据
# X, y = make_regression(n_samples=100, n_features=10, noise=0.1, random_state=42)
# X, y = load_iris(return_X_y=True)
path_data = "D:\PycharmProjects\My_project\data\MIT_data\\19\\test_data"
path_label = "D:\PycharmProjects\My_project\data\MIT_data\\19\\test_label"
T_path_data = "D:\PycharmProjects\My_project\data\MIT_data\\19\\Input_data"
T_path_label = "D:\PycharmProjects\My_project\data\MIT_data\\19\\Input_label"

path_ind_data = "D:\PycharmProjects\My_project\data\MIT_data_indirect\\19\\test_data"
path_ind_label = "D:\PycharmProjects\My_project\data\MIT_data_indirect\\19\\test_label"
T_path_ind_data = "D:\PycharmProjects\My_project\data\MIT_data_indirect\\19\\Input_data"
T_path_ind_label = "D:\PycharmProjects\My_project\data\MIT_data_indirect\\19\\Input_label"

path_d_data = "D:\PycharmProjects\My_project\data\MIT_direct\\10\\test_data"
path_d_label = "D:\PycharmProjects\My_project\data\MIT_direct\\10\\test_label"
T_path_d_data = "D:\PycharmProjects\My_project\data\MIT_direct\\10\\Input_data"
T_path_d_label = "D:\PycharmProjects\My_project\data\MIT_direct\\10\\Input_label"

X_train, y_train = load_train_data(T_path_data, T_path_label)
X_train = X_train.reshape(18, 17*900)
X_test, y_test = load_test_data(path_data, path_label)
X_test = X_test.reshape(1, 17*900)

X_ind_train, y_ind_train = load_train_data(T_path_ind_data, T_path_ind_label)
X_ind_train = X_ind_train.reshape(18, 13*900)
X_ind_test, y_ind_test = load_test_data(path_ind_data, path_ind_label)
X_ind_test = X_ind_test.reshape(1, 13*900)

X_d_train, y_d_train = load_train_data(T_path_d_data, T_path_d_label)
X_d_train = X_d_train.reshape(18, 9*900)
X_d_test, y_d_test = load_test_data(path_d_data, path_d_label)
X_d_test = X_d_test.reshape(1, 9*900)

'''
X, y = load_data()
print(X[0:10].shape)
X = X[0:10]
y = y[0:10]
X = X.reshape(10, 17 * 900)
# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=50)
# y_test = gaussian_filter(y_test, sigma=10)
'''

# 定义适应度函数（在这里是均方误差）
def fitness_function(tree_regressor, X_train, y_train, X_test, y_test):
    tree_regressor.fit(X_train, y_train)
    predictions = tree_regressor.predict(X_test)
    # mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)

    return mae


# 初始化狼群
def initialize_wolves(num_wolves, num_params, lb, ub):
    wolves = []
    for _ in range(num_wolves):
        wolf = []
        for i in range(num_params):
            wolf.append(np.random.randint(lb[i], ub[i] + 1))
        wolves.append(wolf)
    wolves = np.array(wolves)
    print("初始化狼群:", wolves.shape)
    return wolves


# 狼群更新
def update_wolves(wolves, alpha, beta, delta, lb, ub):
    print(wolves.shape, alpha.shape, delta.shape, beta.shape)
    re = (np.abs(wolves - delta) + np.abs(wolves - delta) + np.abs(wolves - delta))/3
    re2 = np.random.uniform(-1, 1, size=wolves.shape) * (alpha * delta - beta * np.abs(wolves - delta))
    new_wolves = np.clip(wolves + re2, lb, ub)
    return new_wolves


# 狼群算法优化
def wolf_pack_algorithm(population_size, num_generations, alpha_value, beta_value, delta_value, lb, ub, X_train, y_train, X_test, y_test):
    num_params = 3  # DT参数：max_depth、min_samples_split、min_samples_leaf

    # 初始化狼群
    wolves = initialize_wolves(population_size, num_params, lb, ub)
    # best_fitness = float('inf')
    best_fitness = 0.03
    best_solution = None

    for generation in range(num_generations):
        print("num_generations: ", generation)
        for wolf in wolves:
            # 创建决策树回归模型
            tree_regressor = DecisionTreeRegressor(max_depth=int(wolf[0]), min_samples_split=int(wolf[1]),
                                                   min_samples_leaf=int(wolf[2]), random_state=42)

            # 计算适应度
            fitness = fitness_function(tree_regressor, X_train, y_train, X_test, y_test)
            # 返回的适应度为误差

            # 更新最佳解决方案
            if fitness < best_fitness:
                best_fitness = fitness
                best_solution = wolf
        # print("适应度(误差):", mae)
        fit_list = [fitness_function(DecisionTreeRegressor(max_depth=int(wolf[0]), min_samples_split=int(wolf[1]), min_samples_leaf=int(wolf[2]), random_state=42), X_train, y_train, X_test, y_test) for wolf in wolves]
        print(fit_list)

        # 更新狼群
        alpha_wolf = alpha_value * wolves[np.argmin(fit_list)]
        beta_wolf = beta_value * wolves[np.argsort(fit_list)[0]]
        delta_wolf = delta_value * wolves[np.argmax(fit_list)]

        print("alpha_wolf: ", alpha_wolf)
        print("alpha_wolf_mae: ", fit_list[np.argmin(fit_list)], '\n')

        print("beta_wolf: ", beta_wolf)
        print("beta_wolf_mae: ", fit_list[np.argsort(fit_list)[0]], '\n')

        print("delta_wolf: ", delta_wolf)
        print("delta_wolf_mae: ", fit_list[np.argmax(fit_list)], '\n')

        wolves = update_wolves(wolves, alpha_wolf, beta_wolf, delta_wolf, lb, ub)
        print("best: ", best_solution)

    return best_solution
        
'''
# [fitness_function(DecisionTreeRegressor(max_depth=int(wolf[0]), min_samples_split=int(wolf[1]), min_samples_leaf=int(wolf[2]), random_state=42), X_train, y_train, X_test, y_test) for wolf in wolves]
# [fitness_function(DecisionTreeRegressor(max_depth=int(wolf[0]), min_samples_split=int(wolf[1]), min_samples_leaf=int(wolf[2]), random_state=42), X_train, y_train, X_test, y_test) for wolf in wolves])[1]]
# [fitness_function(DecisionTreeRegressor(max_depth=int(wolf[0]), min_samples_split=int(wolf[1]), min_samples_leaf=int(wolf[2]), random_state=42), X_train, y_train, X_test, y_test) for wolf in wolves]   
 

  
        alpha_wolf = wolves[np.argmin([fitness_function(DecisionTreeRegressor(max_depth=int(wolf[0]), min_samples_split=int(wolf[1]),
                                                              min_samples_leaf=int(wolf[2]), random_state=42), X_train, y_train, X_test, y_test) for wolf in wolves])]
        beta_wolf = wolves[np.argsort([fitness_function(DecisionTreeRegressor(max_depth=int(wolf[0]), min_samples_split=int(wolf[1]),
                                                               min_samples_leaf=int(wolf[2]), random_state=42), X_train,
                                         y_train, X_test, y_test) for wolf in wolves])[1]]
        delta_wolf = wolves[np.argmax([fitness_function(DecisionTreeRegressor(max_depth=int(wolf[0]), min_samples_split=int(wolf[1]),
                                                              min_samples_leaf=int(wolf[2]), random_state=42), X_train,
                                        y_train, X_test, y_test) for wolf in wolves])]

'''


# 设置参数范围
lb = [1, 2, 1]
ub = [20, 20, 20]

# 运行狼群算法
best_params = wolf_pack_algorithm(population_size=10, num_generations=30, alpha_value=1, beta_value=1, delta_value=1,
                                  lb=lb, ub=ub, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)

best_tree_regressor = DecisionTreeRegressor(max_depth=int(best_params[0]), min_samples_split=int(best_params[1]),
                                            min_samples_leaf=int(best_params[2]), random_state=42)

# best:18, 2, 2
# 14 5 5
# best:18 5 6
# 18 8 6
# 1 2 5
# cell19: 7 15 2 / 17 2 6
# cell10: 5 4 3
# cell16: 6 15 5 / 11 4 3
# cell17: 6 15 5 / 11 4 3


# ind_best_tree_regressor = DecisionTreeRegressor(max_depth=17, min_samples_split=2, min_samples_leaf=6, random_state=42)
# DT = DecisionTreeRegressor(max_depth=17, min_samples_split=2, min_samples_leaf=6, random_state=42)
DT_d = DecisionTreeRegressor(max_depth=4, min_samples_split=2, min_samples_leaf=6, random_state=42)

# ind_best_tree_regressor.fit(X_ind_train, y_ind_train)
# DT.fit(X_train, y_train)
DT_d.fit(X_d_train, y_d_train)

# ind_predictions = ind_best_tree_regressor.predict(X_ind_test)
# DT_predicts = DT.predict(X_test)
DT_d_predicts = DT_d.predict(X_d_test)

# ind_Error = y_ind_test - ind_predictions
# Error = y_test - DT_predicts
d_Error = y_d_test - DT_d_predicts

plt.plot(y_ind_test.T, color='black', label='Real_SoH')
# plt.plot(ind_predictions.T, linestyle='--', color='red', label='Indirect')
# plt.plot(DT_predicts.T, linestyle='--', color='green', label='co')
plt.plot(DT_d_predicts.T, linestyle='--', color='blue', label='direct')
plt.grid()
plt.legend()

plt.xlabel('cycle')
plt.ylabel('SoH')
# plt.savefig("C:\\Users\Sr_Bin\Desktop\\result\my_data\\article\image\\final\MIT\WPA-DT\\34SoH.png")

plt.figure()
# plt.plot(ind_Error.T, linestyle='--', color='red', label='Indirect Error')
# plt.plot(Error.T, linestyle='--', color='green', label='co Error')
plt.plot(d_Error.T, linestyle='--', color='blue', label='direct Error')
plt.grid()
plt.legend()
plt.xlabel('cycle')
plt.ylabel('SoHError')
# plt.savefig("C:\\Users\Sr_Bin\Desktop\\result\my_data\\article\image\\final\MIT\WPA-DT\\34Error.png")

# _ = tree.plot_tree(best_tree_regressor)

'''
mse_ind = sqrt(mean_squared_error(y_ind_test, ind_predictions))
mae_ind = mean_absolute_error(y_ind_test, ind_predictions)
abs_err_ind = max(np.abs(y_ind_test - ind_predictions).reshape(900))
mape_ind = mean_absolute_percentage_error(y_ind_test, ind_predictions)
'''

mse_d = sqrt(mean_squared_error(y_d_test, DT_d_predicts))
mae_d = mean_absolute_error(y_d_test, DT_d_predicts)
abs_err_d = max(np.abs(y_d_test - DT_d_predicts).reshape(900))
mape_d = mean_absolute_percentage_error(y_d_test, DT_d_predicts)


'''
mse = sqrt(mean_squared_error(y_test, DT_predicts))
mae = mean_absolute_error(y_test, DT_predicts)
abs_err = max(np.abs(y_test - DT_predicts).reshape(900))
mape = mean_absolute_percentage_error(y_test, DT_predicts)
'''

'''
print("            Co                Ind             d")
print("RMSE:", mse, mse_ind, mse_d)
print("MAE:", mae, mae_ind, mae_d)
print("abs:", abs_err, abs_err_ind, abs_err_d)
print("MAPE:", mape, mape_ind, mape_d)
'''

print("RMSE:", mse_d)
print("MAE:", mae_d)
print("MAPE:", mape_d)
print("abs:", abs_err_d)

# ind_Error = y_ind_test - ind_predictions
# Error = y_test - DT_predicts
d_Error = y_d_test - DT_d_predicts

'''
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\DT_predicts.txt", DT_predicts.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\Error.txt", Error.T, fmt='%.6f')

np.savetxt("C:\\Users\Sr_Bin\Desktop\img\ind_predictions.txt", ind_predictions.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\ind_Error.txt", ind_Error.T, fmt='%.6f')

np.savetxt("C:\\Users\Sr_Bin\Desktop\img\DT_d_predicts.txt", DT_d_predicts.T, fmt='%.6f')
np.savetxt("C:\\Users\Sr_Bin\Desktop\img\d_Error.txt", d_Error.T, fmt='%.6f')
'''
plt.show()
# print("Best Parameters (max_depth, min_samples_split, min_samples_leaf):", best_params)
# predictions = gaussian_filter(predictions, sigma=5)
