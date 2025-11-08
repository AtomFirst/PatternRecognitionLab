import matplotlib.pyplot as plt
import os
from PIL import Image
import numpy as np
import math
import argparse

def create_image_grid(input_dir, output_path, grid=False):
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    image_files = []
    
    for file in os.listdir(input_dir):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(input_dir, file))
    
    image_files.sort()

    n = len(image_files)
    m = round(math.sqrt(n))

    if grid and m ** 2 != n:
        print(f"错误：目录中有 {n} 张图片，不是完全平方数")
        return
    
    k = 4
    if grid:
        nrows, ncols = m, m
    else:
        nrows, ncols = 1, n

    figsize = (ncols * k, nrows * k)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    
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
    parser = argparse.ArgumentParser()
    
    parser.add_argument('input_directory', help='图片目录')
    parser.add_argument('output_file', help='输出文件路径')
    parser.add_argument('--grid', action='store_true', help='网格状输出')

    args = parser.parse_args()

    input_directory = args.input_directory
    output_file = args.output_file
    grid = args.grid
    
    create_image_grid(input_directory, output_file, grid)