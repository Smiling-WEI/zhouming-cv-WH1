import numpy as np
import time
import matplotlib.pyplot as plt
from dataset_loader import load_data
from models import Linear, ReLU, Sigmoid, SoftmaxWithCrossEntropy

def train():
    X_full, y_full = load_data(kind='train')
    X_full = X_full / 255.0
    
    X_train, y_train_labels = X_full[:50000], y_full[:50000]
    X_val, y_val_labels = X_full[50000:], y_full[50000:]
    
    num_classes = 10
    num_train_samples = X_train.shape[0]
    num_val_samples = X_val.shape[0]
    y_train_one_hot = np.eye(num_classes)[y_train_labels]
    y_val_one_hot = np.eye(num_classes)[y_val_labels]

    hidden_dim = 128
    activation_type = 'relu' 
    layer1 = Linear(input_size=784, output_size=hidden_dim)
    if activation_type == 'relu':
        activation1 = ReLU()
    elif activation_type == 'sigmoid':
        activation1 = Sigmoid()
    else:
        raise ValueError("不支持的激活函数！")
    layer2 = Linear(input_size=hidden_dim, output_size=num_classes)
    loss_layer = SoftmaxWithCrossEntropy()

    learning_rate = 0.05 
    lr_decay = 0.9      
    batch_size = 64
    epochs = 15 
    l2_lambda = 1e-4 # 正则化强度
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0 

    print("开始训练...")
    for epoch in range(epochs):
        permutation = np.random.permutation(num_train_samples)
        X_train_shuffled = X_train[permutation]
        y_train_shuffled = y_train_one_hot[permutation]
        y_labels_shuffled = y_train_labels[permutation]

        train_loss, correct_train = 0.0, 0
        start_time = time.time()

        for i in range(0, num_train_samples, batch_size):
            X_batch = X_train_shuffled[i:i+batch_size]
            y_batch_one_hot = y_train_shuffled[i:i+batch_size]
            y_batch_labels = y_labels_shuffled[i:i+batch_size]

            h1 = layer1.forward(X_batch)
            a1 = activation1.forward(h1)
            logits = layer2.forward(a1)
            loss = loss_layer.forward(logits, y_batch_one_hot)
            train_loss += loss * X_batch.shape[0]
            
            predictions = np.argmax(loss_layer.prob, axis=1)
            correct_train += np.sum(predictions == y_batch_labels)

            grad_loss = loss_layer.backward()
            # 补丁：显式传入 l2_lambda
            grad_a1 = layer2.backward(grad_loss, learning_rate, l2_lambda)
            grad_h1 = activation1.backward(grad_a1, learning_rate)
            _ = layer1.backward(grad_h1, learning_rate, l2_lambda)

        h1_val = layer1.forward(X_val)
        a1_val = activation1.forward(h1_val)
        logits_val = layer2.forward(a1_val)
        val_loss = loss_layer.forward(logits_val, y_val_one_hot)
        
        predictions_val = np.argmax(loss_layer.prob, axis=1)
        correct_val = np.sum(predictions_val == y_val_labels)

        avg_train_loss = train_loss / num_train_samples
        train_acc = correct_train / num_train_samples * 100
        avg_val_loss = val_loss 
        val_acc = correct_val / num_val_samples * 100
        
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1:02d}/{epochs} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            np.save('best_model_weights.npy', {
                'layer1_w': layer1.weights, 'layer1_b': layer1.bias,
                'layer2_w': layer2.weights, 'layer2_b': layer2.bias
            })
            
        learning_rate *= lr_decay

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', marker='o')
    plt.plot(history['val_loss'], label='Validation Loss', marker='x')
    plt.title('Loss Curve'); plt.legend(); plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Accuracy', marker='o')
    plt.plot(history['val_acc'], label='Validation Accuracy', marker='x')
    plt.title('Accuracy Curve'); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    np.random.seed(42) # 固定随机种子
    train()