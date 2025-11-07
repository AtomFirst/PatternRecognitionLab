import matplotlib.pyplot as plt
import os
from PIL import Image
import numpy as np
import math

def create_image_grid(input_dir, output_path):
    """
    将目录中的25张图片排列成5x5的网格
    
    Args:
        input_dir: 输入图片目录
        output_path: 输出图片路径
    """
    # 获取目录中的所有图片文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for file in os.listdir(input_dir):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(input_dir, file))
    
    image_files.sort()

    n = len(image_files)
    m = round(math.sqrt(n))

    if m ** 2 != n:
        print(f"错误：目录中有 {n} 张图片，不是完全平方数")
        return
    
    # 创建5x5的子图
    siz = m * 4
    fig, axes = plt.subplots(m, m, figsize=(siz, siz))
    
    # 如果axes不是二维数组，则重新reshape
    if not hasattr(axes, 'shape') or len(axes.shape) == 1:
        axes = axes.reshape(m, m)
    
    # 读取并显示每张图片
    for i, (ax, img_path) in enumerate(zip(axes.flat, image_files)):
        try:
            # 使用PIL读取图片
            img = Image.open(img_path)
            # 转换为numpy数组
            img_array = np.array(img)
            
            # 显示图片
            ax.imshow(img_array)
            ax.axis('off')  # 关闭坐标轴
            
        except Exception as e:
            print(f"无法读取图片 {img_path}: {e}")
            ax.axis('off')
            ax.text(0.5, 0.5, 'Error', ha='center', va='center', transform=ax.transAxes)
    
    # 调整子图间距
    plt.tight_layout()
    
    # 保存合并后的图片
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"图片已保存到: {output_path}")
    
    # 显示图片（可选）
    plt.show()

# 使用方法
if __name__ == "__main__":
    input_directory = "style_transfer_results"  # 替换为你的图片目录
    output_file = "fig/style_transfer_grid.png"      # 输出文件名
    
    create_image_grid(input_directory, output_file)