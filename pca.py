#!/bin/python

import os

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from skimage import io
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV


plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']  # 用来正常显示中文标签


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
    _, axes = plt.subplots(n, m, figsize=(m/k, n/k))

    for i, k1 in enumerate(dataset):
        for j, k2 in enumerate(dataset[k1]):
            axes[i, j].imshow(dataset[k1][k2], cmap = 'gray')
            axes[i, j].axis('off')

    plt.savefig('fig/orl-images.png')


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


# def build_pca_knn_pipeline(n_components:int, n_neighbors:int):
#     return Pipeline([
#         ('scaler', StandardScaler()),
#         ('pca', PCA(n_components)),
#         ('knn', KNeighborsClassifier(n_neighbors))
#     ])


def main():
    dataset = get_dataset()
    # show_dataset(dataset)

    train_X, train_y, test_X, test_y = split_train_and_test(dataset)
    # print(train.shape, test.shape)

    train_X_shape = train_X.shape
    flattened_train_X = train_X.reshape(train_X_shape[0], -1)

    test_X_shape = test_X.shape
    flattened_test_X = test_X.reshape(test_X_shape[0], -1)

    # pca测试
    # pca = PCA(33)
    # pca.fit(flattened_train_X)
    # decomposed_train_X = pca.inverse_transform(pca.transform(flattened_train_X)).reshape(train_X_shape)
    # plt.imshow(decomposed_train_X[0], cmap = 'gray')
    # plt.savefig('fig/decomposed_image.png')
    # return 

    # knn测试
    # knn = build_pca_knn_pipeline(10, 1)
    # knn.fit(flattened_train_X, train_y)
    # pred_y = knn.predict(flattened_test_X)
    # acc = accuracy_score(test_y, pred_y)
    # print(acc, test_y, pred_y, sep='\n')
    # return

    # 网格搜索
    n_neighbors, n_components = 8, 240
    n_neighbors_grid = list(range(1, n_neighbors+1))
    n_components_grid = list(range(1, n_components+1))

    param_grid = {
        'knn__n_neighbors': n_neighbors_grid,
        'pca__n_components': n_components_grid,
    }

    knn_grid = GridSearchCV(
        estimator=Pipeline([
            ('scaler', StandardScaler()),
            ('pca', PCA()),
            ('knn', KNeighborsClassifier())
        ]),
        param_grid=param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )

    knn_grid.fit(flattened_train_X, train_y)

    print("网格搜索完成！")
    print(f"最佳参数: {knn_grid.best_params_}")
    print(f"最佳分数: {knn_grid.best_score_:.4f}")
    
    mean_test_score_grid = np.array(knn_grid.cv_results_['mean_test_score']).reshape((n_neighbors, n_components))


    best_model = knn_grid.best_estimator_
    pred_y = best_model.predict(flattened_test_X)
    acc = accuracy_score(test_y, pred_y)
    print(f"最佳模型在测试集上的分数：{acc:.4f}")

    # 网格搜索可视化
    # sns.heatmap(mean_test_score_grid, cmap='crest', xticklabels=n_components_grid, yticklabels=n_neighbors_grid)
    # plt.title("mean_test_score_grid")
    # plt.xlabel("n_components")
    # plt.ylabel("n_neighbors")
    # plt.savefig('fig/pca_knn_grid_search.png')
    # return

    # 预测结果可视化
    n, m = 10, 6
    _, axes = plt.subplots(n, m, figsize=(m*2, n*2))

    for i in range(60):
        j, k = divmod(i, m)
        axes[j, k].imshow(test_X[i], cmap = 'gray')
        axes[j, k].axis('off')
        axes[j, k].set_title(f'tg:{test_y[i]}, pred:{pred_y[i]}', color='green' if test_y[i]==pred_y[i] else 'red')

    plt.savefig('fig/orl-predict.png')


if __name__ == '__main__':
    main()