import numpy as np
import time
from dataset_loader import load_data
from models import Linear, ReLU, Sigmoid, SoftmaxWithCrossEntropy

def run_experiment(hidden_dim, learning_rate, l2_lambda, activation_type, X_train, y_train_one_hot, y_train_labels, X_val, y_val_one_hot, y_val_labels):
    num_classes = 10
    batch_size = 64
    epochs = 5
    lr_decay = 0.9

    layer1 = Linear(784, hidden_dim)

    if activation_type == 'relu':
        activation1 = ReLU()
    elif activation_type == 'sigmoid':
        activation1 = Sigmoid()
    else:
        raise ValueError("不支持的激活函数！")
        
    layer2 = Linear(hidden_dim, num_classes)
    loss_layer = SoftmaxWithCrossEntropy()

    num_train_samples = X_train.shape[0]
    best_val_acc = 0.0

    for epoch in range(epochs):
        permutation = np.random.permutation(num_train_samples)
        X_train_shuffled = X_train[permutation]
        y_train_shuffled = y_train_one_hot[permutation]
        
        for i in range(0, num_train_samples, batch_size):
            X_batch = X_train_shuffled[i:i+batch_size]
            y_batch_one_hot = y_train_shuffled[i:i+batch_size]

            h1 = layer1.forward(X_batch)
            a1 = activation1.forward(h1)
            logits = layer2.forward(a1)
            loss_layer.forward(logits, y_batch_one_hot)

            grad_loss = loss_layer.backward()
            grad_a1 = layer2.backward(grad_loss, learning_rate, l2_lambda)
            grad_h1 = activation1.backward(grad_a1, learning_rate) 
            _ = layer1.backward(grad_h1, learning_rate, l2_lambda)

        h1_val = layer1.forward(X_val)
        a1_val = activation1.forward(h1_val)
        logits_val = layer2.forward(a1_val)
        loss_layer.forward(logits_val, y_val_one_hot)
        
        predictions_val = np.argmax(loss_layer.prob, axis=1)
        val_acc = np.sum(predictions_val == y_val_labels) / X_val.shape[0] * 100
        
        if val_acc > best_val_acc: best_val_acc = val_acc
        learning_rate *= lr_decay

    return best_val_acc

def grid_search():
    print("正在加载数据用于网格搜索...")
    X_full, y_full = load_data(kind='train')
    X_full = X_full / 255.0
    X_train, y_train_labels = X_full[:50000], y_full[:50000]
    X_val, y_val_labels = X_full[50000:], y_full[50000:]
    y_train_one_hot = np.eye(10)[y_train_labels]
    y_val_one_hot = np.eye(10)[y_val_labels]

    hidden_dims = [64, 128]
    learning_rates = [0.1, 0.05]
    l2_lambdas = [0.0, 1e-4] 
    activations = ['relu', 'sigmoid'] 
    results = []
    
    total_experiments = len(hidden_dims) * len(learning_rates) * len(l2_lambdas) * len(activations)
    current_exp = 1
    
    print(f"\n 开始全面的网格搜索 (共 {total_experiments} 组，预计耗时3-4分钟) ...")
    print("-" * 75)
    
    for hd in hidden_dims:
        for lr in learning_rates:
            for l2 in l2_lambdas:
                for act in activations:
                    print(f"[{current_exp}/{total_experiments}] 隐藏层: {hd}, LR: {lr}, L2: {l2}, 激活: {act.upper()} ...")
                    start_time = time.time()
                    
                    acc = run_experiment(hd, lr, l2, act, X_train, y_train_one_hot, y_train_labels, X_val, y_val_one_hot, y_val_labels)
                    
                    end_time = time.time()
                    print(f"   Val Acc: {acc:.2f}% (耗时: {end_time - start_time:.1f}s)")
                    
                    results.append({'hidden_dim': hd, 'lr': lr, 'l2': l2, 'activation': act.upper(), 'accuracy': acc})
                    current_exp += 1

    results.sort(key=lambda x: x['accuracy'], reverse=True)
    print("\n" + "="*75)
    print("  超参数网格搜索结果总结 (按准确率降序排列) ")
    print("="*75)
    for res in results:
        print(f"隐藏层: {res['hidden_dim']:<5} | LR: {res['lr']:<5} | L2: {res['l2']:<6} | 激活: {res['activation']:<7} | Val Acc: {res['accuracy']:.2f}%")
    print("="*75)

if __name__ == '__main__':
    np.random.seed(42)
    grid_search()