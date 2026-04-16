import os
import gzip
import numpy as np
import urllib.request
import matplotlib.pyplot as plt

BASE_URL = 'http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/'
FILES = [
    'train-images-idx3-ubyte.gz', 'train-labels-idx1-ubyte.gz',
    't10k-images-idx3-ubyte.gz', 't10k-labels-idx1-ubyte.gz'
]

def download_data(save_dir='data'):
    os.makedirs(save_dir, exist_ok=True)
    for file in FILES:
        file_path = os.path.join(save_dir, file)
        if not os.path.exists(file_path):
            print(f"正在下载 {file}...")
            urllib.request.urlretrieve(BASE_URL + file, file_path)
    print("数据准备完毕！")

def load_data(data_dir='data', kind='train'):
    labels_path = os.path.join(data_dir, f'{kind}-labels-idx1-ubyte.gz')
    images_path = os.path.join(data_dir, f'{kind}-images-idx3-ubyte.gz')
    with gzip.open(labels_path, 'rb') as lbpath:
        labels = np.frombuffer(lbpath.read(), dtype=np.uint8, offset=8)
    with gzip.open(images_path, 'rb') as imgpath:
        images = np.frombuffer(imgpath.read(), dtype=np.uint8, offset=16).reshape(len(labels), 784)
    return images, labels

if __name__ == '__main__':
    download_data()