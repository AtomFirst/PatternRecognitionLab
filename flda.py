#!/bin/python

import os

import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV


def get_dataset(data_path:str = '../ORL-mini/') -> dict[str, dict[int, np.ndarray]]:
    subject_dirs = sorted([d for d in os.listdir(data_path) 
                           if os.path.isdir(os.path.join(data_path, d))])
    
    dataset = {}

    for subject_dir in subject_dirs:
        cur = {}

        subject_path = os.path.join(data_path, subject_dir)
        pgm_filenames = sorted([int(f.split('.')[0]) for f 
                                in os.listdir(subject_path) 
                                if f.endswith('.pgm')])

        for pgm_filename in  pgm_filenames:
            img = io.imread(subject_path + f'/{pgm_filename}.pgm')
            cur[pgm_filename]=img

        dataset[int(subject_dir[1:])] = cur

    return dataset


def show_dataset(dataset):
    n, m, k = len(dataset), 10, 2.0
    fig, axes = plt.subplots(n, m, figsize=(m/k, n/k))

    for i, k1 in enumerate(dataset):
        for j, k2 in enumerate(dataset[k1]):
            axes[i, j].imshow(dataset[k1][k2], cmap = 'gray')
            axes[i, j].axis('off')

    fig.savefig('fig/orl-images.png')
    plt.close(fig)


def split_train_and_test(dataset):
    k = 8
    train_X, train_y, test_X, test_y = [], [], [], []

    for label, subject in dataset.items():
        for id, img in subject.items():
            if id <= k:
                train_X.append(img)
                train_y.append(label)
            else:
                test_X.append(img)
                test_y.append(label)
    
    train_X = np.stack(train_X)
    train_y = np.array(train_y)
    test_X = np.stack(test_X)
    test_y = np.array(test_y)

    return train_X, train_y, test_X, test_y


# class MultiClassFLDA:
#     def __init__(self):
#         self.W = None  # 投影矩阵
#         self.means = None  # 各类别均值
#         self.overall_mean = None  # 总体均值
#         self.classes = None  # 类别标签
        
#     def fit(self, X, y):
#         """
#         训练多分类FLDA模型
        
#         参数:
#         X: 输入特征矩阵 (n_samples, n_features)
#         y: 标签向量 (n_samples,)
#         """
#         self.classes = np.unique(y)
#         n_classes = len(self.classes)
#         n_features = X.shape[1]
        
#         # 计算总体均值
#         self.overall_mean = np.mean(X, axis=0)
        
#         # 计算类内散度矩阵 Sw 和类间散度矩阵 Sb
#         Sw = np.zeros((n_features, n_features))  # 类内散度矩阵
#         Sb = np.zeros((n_features, n_features))  # 类间散度矩阵
        
#         self.means = {}
        
#         for c in self.classes:
#             # 获取当前类别的样本
#             X_c = X[y == c]
            
#             # 计算当前类别的均值
#             mean_c = np.mean(X_c, axis=0)
#             self.means[c] = mean_c
            
#             # 计算类内散度
#             X_centered = X_c - mean_c
#             Sw += X_centered.T @ X_centered
            
#             # 计算类间散度
#             n_c = len(X_c)
#             mean_diff = (mean_c - self.overall_mean).reshape(-1, 1)
#             Sb += n_c * (mean_diff @ mean_diff.T)
        
#         # 解决Sw可能奇异的问题：添加正则化项
#         Sw += np.eye(n_features) * 1e-8
        
#         print('qwq1')
#         # 计算广义特征值分解：Sb * W = lambda * Sw * W
#         # 等价于求解 Sw^(-1) * Sb 的特征向量
#         # 方法2：使用SVD更稳定的求解
#         U, s, Vt = np.linalg.svd(Sw)
#         Sw_inv = Vt.T @ np.diag(1/s) @ U.T
#         eigenvalues, eigenvectors = np.linalg.eig(Sw_inv @ Sb)
#         print('qwq2')
        
#         # 选择前 (n_classes-1) 个最大特征值对应的特征向量
#         n_components = min(n_classes - 1, n_features)
#         idx = np.argsort(eigenvalues)[::-1][:n_components]
#         self.W = eigenvectors[:, idx].real
        
#         return self
    
#     def transform(self, X):
#         """将数据投影到FLDA空间"""
#         if self.W is None:
#             raise ValueError("请先调用fit方法训练模型")
#         return X @ self.W
    
#     def predict(self, X):
#         """预测样本类别"""
#         if self.W is None:
#             raise ValueError("请先调用fit方法训练模型")
            
#         # 将测试数据投影到FLDA空间
#         X_projected = self.transform(X)
        
#         # 将训练数据的类别中心也投影到FLDA空间
#         projected_means = {}
#         for c, mean in self.means.items():
#             projected_means[c] = mean @ self.W
        
#         # 使用最近邻分类器
#         predictions = []
#         for i in range(len(X)):
#             distances = {}
#             for c, proj_mean in projected_means.items():
#                 # 计算到每个类别中心的欧氏距离
#                 distance = np.linalg.norm(X_projected[i] - proj_mean)
#                 distances[c] = distance
#             # 选择距离最近的类别
#             predicted_class = min(distances, key=distances.get)
#             predictions.append(predicted_class)
        
#         return np.array(predictions)
    
#     def score(self, X, y):
#         """计算模型准确率"""
#         y_pred = self.predict(X)
#         return accuracy_score(y, y_pred)


def main():
    dataset = get_dataset()
    show_dataset(dataset)

    train_X, train_y, test_X, test_y = split_train_and_test(dataset)
    print(f'{train_X.shape=}\n{train_y.shape=}\n{test_X.shape=}\n{test_y.shape=}')

    train_X_shape = train_X.shape
    flattened_train_X = train_X.reshape(train_X_shape[0], -1)

    test_X_shape = test_X.shape
    flattened_test_X = test_X.reshape(test_X_shape[0], -1)


    # debug
    # flda = LinearDiscriminantAnalysis(n_components=1)
    # flda.fit(flattened_train_X, train_y)
    # pred_y = flda.predict(flattened_test_X)
    
    # logits = flda.transform(flattened_test_X).reshape(-1)
    # # print(logits)
    # _, axes = plt.subplots(figsize=(30, 4))
    # axes.scatter(logits, logits*0, c=pred_y)
    # from random import uniform
    # for i, (py, ty) in enumerate(zip(pred_y, test_y)):
    #     axes.annotate(f'{py}{"" if py==ty else f"({ty})"}', 
    #              (logits[i], 0), 
    #              (logits[i], (i%5+1)*0.01),  # 标签位置偏移
    #              arrowprops=dict(arrowstyle='->', color='red', lw=0.5),
    #              fontsize=10)
    # plt.savefig('fig/flda-debug.png')

    # acc = accuracy_score(test_y, pred_y)
    # print(f"debug 一维模型在测试集上的分数：{acc:.4f}")
    # return

    # 网格搜索
    flda = LinearDiscriminantAnalysis()
    n_components = len(np.unique(train_y)) - 1
    n_components_grid = list(range(1, n_components+1))

    flda_grid = GridSearchCV(
        estimator=flda,
        param_grid={'n_components': n_components_grid},
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    flda_grid.fit(flattened_train_X, train_y)

    print("网格搜索完成！")
    print(f"最佳参数: {flda_grid.best_params_}")
    print(f"最佳分数: {flda_grid.best_score_:.4f}")
    
    # 网格搜索可视化
    mean_test_score_grid = np.array(flda_grid.cv_results_['mean_test_score'])
    print(f'{mean_test_score_grid=}')
    fig1, ax1 = plt.subplots(figsize=(10, 8))
    ax1.plot(n_components_grid, mean_test_score_grid)
    ax1.set_title("mean_test_score_grid")
    ax1.set_xlabel("n_components")
    ax1.set_ylabel("mean_test_score")
    fig1.savefig('fig/flda_grid_search.png')
    plt.close(fig1)

    # 使用最优模型进行预测
    best_model = flda_grid.best_estimator_
    pred_y = best_model.predict(flattened_test_X)
    acc = accuracy_score(test_y, pred_y)
    print(f"最佳模型在测试集上的分数：{acc:.4f}")

    # 对比手动实现的模型
    # naive_model = MultiClassFLDA()
    # naive_model.fit(flattened_train_X, train_y)
    # pred_y_naive = naive_model.predict(flattened_test_X)
    # acc_naive = accuracy_score(test_y, pred_y_naive)
    # print(f"手写模型在测试集上的分数：{acc_naive:.4f}")

    # 预测结果可视化
    n, m = 10, 6
    _, axes = plt.subplots(n, m, figsize=(m*2, n*2))

    for i in range(60):
        j, k = divmod(i, m)
        axes[j, k].imshow(test_X[i], cmap = 'gray')
        axes[j, k].axis('off')
        axes[j, k].set_title(f'tg:{test_y[i]}, pred:{pred_y[i]}', color='green' if test_y[i]==pred_y[i] else 'red')

    plt.savefig('fig/flda-orl-predict.png')


if __name__ == '__main__':
    main()