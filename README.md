# 模式识别实验

> 162320228 黄子源

## 索引
- Python环境的安装与熟悉 [knn.py](knn.py) [lab1.pdf](lab1.pdf)
- 模式特征降维实验 [pca.py](pca.py) [lab2.pdf](lab2.pdf)
- 基于FLDA的人脸识别 [flda.py](flda.py) [lab3.pdf](lab3.pdf)
- 基于SVM的分类实验 [svm.py](svm.py) [lab4.pdf](lab4.pdf)
- 基于卷积神经网络的特征学习实验 [style_transfer.py](style_transfer.py) [lab5.pdf](lab5.pdf)

## 目录结构
- `fig/` 中为实验可视化结果
- `style_transfer_data/` 中为风格迁移的源图像
- `style_transfer_results/` 中为风格迁移的输出图像

## 环境
- 在 `WSL ubuntu22` 上完成实验，除了 `bash` 脚本其他代码应该可以在别的操作系统上运行
- 使用了 `uv` 作为包管理器
- 主要依赖的包有 `numpy`, `sklearn`, `matplotlib`, `torch`