# 模式识别实验

## 索引
- Python环境的安装与熟悉 [knn.py](knn.py) [lab1.md](lab1.md)
- 模式特征降维实验 [pca.py](pca.py) [lab2.md](lab2.md)
- 基于FLDA的人脸识别 [flda.py](flda.py) [lab3.md](lab3.md)
- 基于SVM的分类实验 [svm.py](svm.py) [lab4.md](lab4.md)
- 基于卷积神经网络的特征学习实验 [style_transfer.py](style_transfer.py) [lab5.md](lab5.md)

## 目录结构
- `fig/` 中为实验可视化结果
- `style_transfer_data/` 中为风格迁移的源图像
- `style_transfer_results/` 中为风格迁移的输出图像

## 环境
- 在 `WSL ubuntu22` 上完成实验，除了 `bash` 脚本其他代码应该可以在别的操作系统上运行
- 使用了 `uv` 作为包管理器
- 主要依赖的包有 `numpy`, `sklearn`, `matplotlib`, `torch`