from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from scipy.stats import loguniform

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import seaborn as sns


def random_search_visualize(results_df):
    # 创建子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # 提取RBF核的结果
    rbf_results = results_df[results_df['param_svm__kernel'] == 'rbf']
    # 提取线性核的结果
    linear_results = results_df[results_df['param_svm__kernel'] == 'linear']

    # 绘制RBF核的散点图
    scatter1 = ax1.scatter(
        np.log10(rbf_results['param_svm__C'].astype(float)),
        np.log10(rbf_results['param_svm__gamma'].astype(float)),
        c=rbf_results['mean_test_score'],
        cmap='viridis',
        s=100,
        alpha=0.7
    )
    ax1.set_xlabel('log10(C)')
    ax1.set_ylabel('log10(gamma)')
    ax1.set_title('RBF kernal')
    plt.colorbar(scatter1, ax=ax1, label='acc')

    # 绘制线性核的散点图
    scatter2 = ax2.scatter(
        np.log10(linear_results['param_svm__C'].astype(float)),
        np.log10(linear_results['param_svm__gamma'].astype(float)),
        c=linear_results['mean_test_score'],
        cmap='viridis',
        s=100,
        alpha=0.7
    )
    ax2.set_xlabel('log10(C)')
    ax2.set_ylabel('log10(gamma)')
    ax2.set_title('Linear kernal')
    plt.colorbar(scatter2, ax=ax2, label='acc')

    plt.tight_layout()
    plt.savefig('fig/svm-random-search')


def estimate(y_test, y_pred):
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    # 分类报告
    print("详细分类报告:")
    print(classification_report(y_test, y_pred))
    
    # 混淆矩阵
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Predicted 0', 'Predicted 1'], 
                yticklabels=['Actual 0', 'Actual 1'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('fig/svm-confusion-matrix')


def main():
    # 准备数据集
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42,
        stratify=y
    )

    # 定义模型
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(random_state=42)),
    ])

    # 使用RandomizedSearchCV进行随机搜索
    param_dist = {
        'svm__C': loguniform(1e-4, 1e5),
        'svm__gamma': loguniform(1e-7, 1e2),
        'svm__kernel': ['rbf', 'linear']
    }
    random_search = RandomizedSearchCV(
        pipeline, 
        param_distributions=param_dist,
        n_iter=500,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    random_search.fit(X_train, y_train)

    # 输出最佳参数
    print("最佳参数:", random_search.best_params_)
    print("最佳交叉验证分数:", random_search.best_score_)

    # 可视化
    results_df = pd.DataFrame(random_search.cv_results_)
    random_search_visualize(results_df)

    # 使用最佳模型对测试集进行预测
    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test)

    estimate(y_test, y_pred)


if __name__ == '__main__':
    main()