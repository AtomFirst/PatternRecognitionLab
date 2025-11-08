# 基于CNN的风格迁移实验

## 实验目的
- 通过 `CNN` 实现图像的风格迁移

## 实验数据集
- 6张大小各异、不同风格的彩色图像

## 原理及实验方法
- 卷积神经网络的浅层特征图保留了图像的风格特征
- 通过 `Gram` 矩阵描述特征图各通道的关系，作为风格信息
- $G_{i,j}$ 表示第 $i$ 个通道与第 $j$ 个通道的相似度
- 风格损失即 `Gram` 矩阵的均方损失
- 内容损失是浅层特征图的均方损失，与风格的主要差异是保留了空间信息
- 采用 `Vgg19` 网络，通过梯度下降使目标图像的风格损失和内容损失的加权平均最小，达到风格迁移的效果

## 代码
- 原型来自 [torch教程](https://docs.pytorch.org/tutorials/advanced/neural_style_tutorial.html)
- 对原型进行修改使其可以接受不同尺寸的图像输入、允许从命令行接收参数
- 主程序调用格式 `python style_transfer.py <content_img> <style_img> [--output-path] [--num-steps] [--layers]`

## 实验结果分析
### 按默认参数对所有有序图像对进行风格迁移

- 使用 `./style_transfer_batch.sh` 对 `style_transfer_data/` 中的所有图像有序对进行风格迁移并保存在 `style_transfer_results/`

![](fig/style_transfer_grid.png)

- 每行为同一内容图像，每列为同一风格图像
- 大致达到了风格迁移的效果
- 风格图像的颜色信息转移到了目标图像中，如一三列带上了明显的蓝色
- 目标图像可能出现半透明的波纹，可能与卷积对条纹的敏感有关
- 以简单风格融合复杂内容往往效果较好，反之容易因为缺少实际内容出现波纹

### 不同的卷积层用于计算损失对效果的影响 (TODO)

- `Vgg19` 有16个卷积层，原型采用第4层计算内容损失，采用1到5层计算风格损失
- 使用 `./style_transfer_layer_test.sh` 对 [tarjen.jpg(内容)](style_transfer_data/tarjen.jpg) [soyo.jpg(风格)](style_transfer_data/soyo.jpg) 以不同层计算损失进行风格迁移并保存在 `style_transfer_layers/`

![](fig/style_transfer_layers.png)

- 每行为同一内容层，每列为同一风格层
- 从上到下分别为采用第1层,第4层,第7层计算内容损失
- 从左到右分别为采用第1到5层,第5到9层,第9到13层计算内容损失
- 可以发现浅层包含的风格信息较多，而内容信息无论深浅都很好地还原

## 实验总结
- 采用 `CNN` 实现图像的风格迁移
- 观察不同超参数下风格迁移的效果
- 通过主程序和脚本的方式简化了代码逻辑，提高易读性