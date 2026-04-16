import numpy as np
import matplotlib.pyplot as plt
from dataset_loader import load_data
from models import Linear, ReLU

def evaluate_test_set():
    # 1. 加载测试集数据 
    print("正在加载独立测试集数据 (t10k)...")
    X_test, y_test = load_data(kind='t10k')
    X_test = X_test / 255.0

    #  2. 搭建与训练时相同的网络结构
    layer1 = Linear(784, 128)
    activation1 = ReLU()
    layer2 = Linear(128, 10)
    
    #  3. 导入保存的最优权重 
    print("正在加载最优模型权重 (best_model_weights.npy)...")
    try:
        weights = np.load('best_model_weights.npy', allow_pickle=True).item()
        layer1.weights, layer1.bias = weights['layer1_w'], weights['layer1_b']
        layer2.weights, layer2.bias = weights['layer2_w'], weights['layer2_b']
        print("权重加载成功！")
    except FileNotFoundError:
        print(" 找不到权重文件，请确认是否成功运行了 train.py！")
        return

    #  4. 前向传播进行预测 
    print("正在进行测试集评估...")
    h1 = layer1.forward(X_test)
    a1 = activation1.forward(h1)
    logits = layer2.forward(a1)
    predictions = np.argmax(logits, axis=1)

    #  5. 计算最终准确率
    accuracy = np.sum(predictions == y_test) / len(y_test) * 100
    print(f"\n🎉 测试集最终准确率: {accuracy:.2f}%\n")

    #  6. 计算混淆矩阵 
    num_classes = 10
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for true_label, pred_label in zip(y_test, predictions):
        cm[true_label][pred_label] += 1
    class_names = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 
                   'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot']

    #  7. 可视化混淆矩阵 
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix on Test Set')
    plt.colorbar()
    
    tick_marks = np.arange(num_classes)
    plt.xticks(tick_marks, class_names, rotation=45, ha='right')
    plt.yticks(tick_marks, class_names)
    
    # 填充矩阵格子里的数字
    thresh = cm.max() / 2.
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('True Label', fontweight='bold')
    plt.xlabel('Predicted Label', fontweight='bold')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    np.random.seed(42) 
    evaluate_test_set()