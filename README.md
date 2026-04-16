# Fashion-MNIST 分类：从零手写多层感知机 

![Python](https://img.shields.io/badge/Python-3.x-blue.svg)
![NumPy](https://img.shields.io/badge/NumPy-Pure-red.svg)
![Accuracy](https://img.shields.io/badge/测试集准确率-85.73%25-brightgreen.svg)

本项目包含了一个完全使用纯 **NumPy** 从零开始构建的 3 层多层感知机 (MLP)。作为计算机视觉课程的实验项目，本实验重点在于深入理解深度学习背后的核心数学原理，而完全不依赖诸如 PyTorch 或 TensorFlow 等现成的自动微分框架。

## 一、 核心特性
- **零框架自动微分**：完全纯手工推导矩阵求导公式并实现了反向传播算法。
- **模块化架构**：采用面向对象的设计思想（`Layer`, `Linear`, `ReLU`, `Sigmoid`, `SoftmaxWithCrossEntropy`），支持轻松组装网络层及自由切换激活函数。
- **稳健的优化策略**：实现了小批量随机梯度下降 (Mini-batch SGD)、指数级学习率衰减 (Learning Rate Decay) 以及 L2 正则化 (Weight Decay)。
- **超参数自动搜索**：内置网格搜索脚本，可自动寻找最优的隐藏层维度、学习率、正则化强度及激活函数组合。
- **深度的评估与可视化**：包含 Loss/Accuracy 曲线跟踪、第一层神经元权重空间模式的可视化，以及带有高可读性文本标签的混淆矩阵生成与错例分析。

##   二、仓库结构
- `dataset_loader.py`: 负责下载与预处理 Fashion-MNIST 数据集。
- `models.py`: 神经网络底层数学组件的核心实现。
- `grid_search.py`: 超参数网格搜索与优化脚本。
- `train.py`: 包含模型保存与学习率衰减的主训练循环。
- `test.py`: 独立测试集评估与混淆矩阵生成。
- `visualization.py`: 生成权重可视化网格与错例分析对比图。

## 三、 环境依赖
仅需标准的 Python 数据科学基础库，无需配置复杂的 GPU 显卡环境。
```bash
pip install numpy matplotlib
```

## 四、 数据集准备

由于 GitHub 的大文件最佳实践，本仓库不包含 Fashion-MNIST 数据集原文件。您可以通过以下两种方式之一来准备数据：

### 方法一：自动下载
直接运行内置的数据加载脚本，它会自动将所需的数据集下载并配置到正确的目录：
```bash
python dataset_loader.py
```

### 方法二：手动下载
如果您所在的环境网络受限，无法通过脚本自动下载，可以通过手动方式配置：
1. 在项目根目录下手动创建一个名为 `data` 的文件夹。
2. 前往 [Fashion-MNIST 官方 GitHub 仓库](https://github.com/zalandoresearch/fashion-mnist/tree/master/data/fashion) 下载以下 4 个标准数据集文件（**请保持 `.gz` 压缩包格式，无需解压**）：
   - `train-images-idx3-ubyte.gz`
   - `train-labels-idx1-ubyte.gz`
   - `t10k-images-idx3-ubyte.gz`
   - `t10k-labels-idx1-ubyte.gz`
3. 将下载好的 4 个文件放入刚才创建的 `data/` 文件夹中。


## 五、 运行指南

如需复现实验结果，请在终端按以下顺序执行脚本：

1.  **超参数网格搜索 (可选)**:
    ```bash
    python grid_search.py
    ```
2.  **训练模型**:
    ```bash
    python train.py
    ```
    *(该脚本将训练模型、绘制学习曲线，并在根目录生成最优权重文件 `best_model_weights.npy`)*
3.  **测试集评估**:
    ```bash
    python test.py
    ```
    *(在 10000 张独立测试集上达到了 **85.73%** 的最终准确率)*
4.  **错例分析与可视化**:
    ```bash
    python visualization.py
    ```

## 六、预训练权重下载
点击下载最优权重 (Google Drive) ：https://drive.google.com/file/d/1p-zuVBFgscW4cJDZROql1LAQ8YGBJwXC/view?usp=sharing

<!-- end list -->

