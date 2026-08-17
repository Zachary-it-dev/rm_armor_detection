import os
import shutil
import random

# 设置路径
base_dir = "datasets/XJTLU_2023_Detection_ALL"   # 数据集根目录
img_dir = os.path.join(base_dir, "images")       # 原始图片目录
label_dir = os.path.join(base_dir, "labels")     # 原始标注目录

# 创建目标目录
train_img_dir = os.path.join(img_dir, "train")
val_img_dir = os.path.join(img_dir, "val")
train_label_dir = os.path.join(label_dir, "train")
val_label_dir = os.path.join(label_dir, "val")

for d in [train_img_dir, val_img_dir, train_label_dir, val_label_dir]:
    os.makedirs(d, exist_ok=True)

# 支持的图片扩展名
img_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

# 获取所有图片文件（不包含子目录）
images = [f for f in os.listdir(img_dir) 
          if os.path.isfile(os.path.join(img_dir, f)) 
          and os.path.splitext(f)[1].lower() in img_extensions]

if not images:
    print("未在 images 目录下找到图片文件，请检查路径或扩展名！")
    exit(1)

# 打乱顺序
random.seed(42)
random.shuffle(images)

# 划分比例
split_ratio = 0.8
split_idx = int(len(images) * split_ratio)

train_images = images[:split_idx]
val_images = images[split_idx:]

print(f"总图片数: {len(images)}")
print(f"训练集: {len(train_images)} 张")
print(f"验证集: {len(val_images)} 张")

# 移动文件（图片和对应标签）
def move_files(file_list, src_img, dst_img, src_label, dst_label):
    for f in file_list:
        base = os.path.splitext(f)[0]
        # 移动图片
        src_img_path = os.path.join(src_img, f)
        dst_img_path = os.path.join(dst_img, f)
        shutil.move(src_img_path, dst_img_path)
        
        # 移动对应标签
        label_file = base + '.txt'
        src_label_path = os.path.join(src_label, label_file)
        dst_label_path = os.path.join(dst_label, label_file)
        if os.path.exists(src_label_path):
            shutil.move(src_label_path, dst_label_path)
        else:
            print(f"警告: 图片 {f} 没有对应的标注文件 {label_file}")

# 移动训练集
move_files(train_images, img_dir, train_img_dir, label_dir, train_label_dir)
# 移动验证集
move_files(val_images, img_dir, val_img_dir, label_dir, val_label_dir)

print("划分完成！")