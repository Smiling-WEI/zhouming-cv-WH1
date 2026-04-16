import numpy as np
import matplotlib.pyplot as plt
from dataset_loader import load_data
from models import Linear, ReLU

label_names = {0: 'T-shirt', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat', 
               5: 'Sandal', 6: 'Shirt', 7: 'Sneaker', 8: 'Bag', 9: 'Boot'}

def visualize_weights():
    weights = np.load('best_model_weights.npy', allow_pickle=True).item()
    W1 = weights['layer1_w'] 
    fig, axes = plt.subplots(8, 16, figsize=(16, 8))
    fig.suptitle('Visualization of 1st Layer Weights', fontsize=16)
    for i, ax in enumerate(axes.flat):
        if i < 128:
            weight_img = W1[:, i].reshape(28, 28)
            ax.imshow(weight_img, cmap='RdBu_r')
        ax.axis('off')
    plt.tight_layout()
    plt.show()

def error_analysis():
    X_test, y_test = load_data(kind='t10k')
    X_test_norm = X_test / 255.0

    layer1 = Linear(784, 128)
    activation1 = ReLU()
    layer2 = Linear(128, 10)

    weights = np.load('best_model_weights.npy', allow_pickle=True).item()
    layer1.weights, layer1.bias = weights['layer1_w'], weights['layer1_b']
    layer2.weights, layer2.bias = weights['layer2_w'], weights['layer2_b']

    h1 = layer1.forward(X_test_norm)
    a1 = activation1.forward(h1)
    logits = layer2.forward(a1)
    predictions = np.argmax(logits, axis=1)

    errors = np.where(predictions != y_test)[0]
    shirt_errors = [i for i in errors if y_test[i] == 6]
    selected_errors = shirt_errors[:10] if len(shirt_errors) >= 10 else np.random.choice(errors, 10, replace=False)

    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    fig.suptitle('Error Analysis', fontsize=16)
    for i, ax in enumerate(axes.flat):
        idx = selected_errors[i]
        img = X_test[idx].reshape(28, 28)
        ax.imshow(img, cmap='gray')
        ax.set_title(f"True: {label_names[y_test[idx]]}\nPred: {label_names[predictions[idx]]}", color='red', fontsize=12)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    np.random.seed(42) # 固定随机种子
    visualize_weights()
    error_analysis()