#!/bin/python

import os

import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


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


# 带归一化的PCA
class MyPCA:
    def __init__(self, n_components):
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca = PCA(n_components = self.n_components)

    def fit(self, X):
        X_scaled = self.scaler.fit_transform(X)
        self.pca.fit(X_scaled)

    def transform(self, X):
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)
    
    def inverse_transform(self, X):
        X_reconstructed = self.pca.inverse_transform(X)
        return self.scaler.inverse_transform(X_reconstructed)


# 带PCA降维
class MyKNN:
    def __init__(self, n_components, n_neighbors):
        self.pca = MyPCA(n_components)
        self.knn = KNeighborsClassifier(n_neighbors)

    def fit(self, X, y):
        flattened_X = X.reshape(X.shape[0], -1)
        self.pca.fit(flattened_X)
        decomposed_X = self.pca.transform(flattened_X)
        self.knn.fit(decomposed_X, y)

    def predict(self, X):
        flattened_X = X.reshape(X.shape[0], -1)
        decomposed_X = self.pca.transform(flattened_X)
        return self.knn.predict(decomposed_X)


def main():
    dataset = get_dataset()
    # show_dataset(dataset)

    train_X, train_y, test_X, test_y = split_train_and_test(dataset)
    # print(train.shape, test.shape)

    train_X_shape = train_X.shape

    # pca测试
    # pca = MyPCA(10)
    # pca.fit(flattened_train)
    # decomposed_train = pca.inverse_transform(pca.transform(flattened_train)).reshape(train_shape)
    # plt.imshow(decomposed_train[0], cmap = 'gray')
    # plt.savefig('fig/decomposed_image.png')

    knn = MyKNN(10, 1)
    knn.fit(train_X, train_y)
    pred_y = knn.predict(test_X)
    acc = accuracy_score(test_y, pred_y)

    print(acc, test_y, pred_y, sep='\n')


if __name__ == '__main__':
    main()