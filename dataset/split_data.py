import os, shutil, random
import numpy as np

val_size = 0.1
test_size = 0.2
postfix = 'jpg'
imgpath = '/home/xie/xxs/dataset/smi/images'
txtpath = '/home/xie/xxs/dataset/smi/labels'

# 创建目标文件夹
os.makedirs(os.path.join(imgpath, 'train'), exist_ok=True)
os.makedirs(os.path.join(imgpath, 'val'), exist_ok=True)
os.makedirs(os.path.join(imgpath, 'test'), exist_ok=True)
os.makedirs(os.path.join(txtpath, 'train'), exist_ok=True)
os.makedirs(os.path.join(txtpath, 'val'), exist_ok=True)
os.makedirs(os.path.join(txtpath, 'test'), exist_ok=True)

# 获取所有标签文件
listdir = np.array([i for i in os.listdir(txtpath) if i.endswith('.txt')])
random.shuffle(listdir)
train, val, test = listdir[:int(len(listdir) * (1 - val_size - test_size))], listdir[int(len(listdir) * (1 - val_size - test_size)):int(len(listdir) * (1 - test_size))], listdir[int(len(listdir) * (1 - test_size)):]

print(f'train set size:{len(train)} val set size:{len(val)} test set size:{len(test)}')

# 复制文件到目标文件夹
for i in train:
    shutil.copy(os.path.join(imgpath, f"{i[:-4]}.{postfix}"), os.path.join(imgpath, 'train', f"{i[:-4]}.{postfix}"))
    shutil.copy(os.path.join(txtpath, i), os.path.join(txtpath, 'train', i))

for i in val:
    shutil.copy(os.path.join(imgpath, f"{i[:-4]}.{postfix}"), os.path.join(imgpath, 'val', f"{i[:-4]}.{postfix}"))
    shutil.copy(os.path.join(txtpath, i), os.path.join(txtpath, 'val', i))

for i in test:
    shutil.copy(os.path.join(imgpath, f"{i[:-4]}.{postfix}"), os.path.join(imgpath, 'test', f"{i[:-4]}.{postfix}"))
    shutil.copy(os.path.join(txtpath, i), os.path.join(txtpath, 'test', i))