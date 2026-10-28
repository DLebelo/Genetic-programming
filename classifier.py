"""A neural network written from scratch in NumPy

   A 784 -> 30 -> 10 fully-connected network that classifies MNIST handwritten
   digits. Trained with mini-batch stochastic gradient descent and backpropagation, 
   implemented by hand: ReLU hidden layer, softmax output, cross-entropy cost.
   Reaches ~96% test accuracy."""


import os
import numpy as np
import argparse
from mnist_loader import load_mnist

# Fixed seed for the noise baseline, separate from --seed 
# Every trained net is scored on the same 1000 noise images 
# The number is reproducible.
NOISE_SEED = 0

def relu(z):
    return np.maximum(0, z)

def relu_prime(z):
    return (z > 0 ).astype(float)

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def backprop(x, W1, b1, W2, b2, y):
    z1 = W1 @ x + b1
    a1 = relu(z1)
    z2 = W2 @ a1 + b2
    a2 = softmax(z2)            
    delta2 = (a2 - y)
    delta1 = (W2.T @ delta2) * relu_prime(z1)
    return np.outer(delta1, x), delta1, np.outer(delta2, a1), delta2

def update_mini_batch(batch, W1, b1, W2, b2, eta):
    gW1 = np.zeros_like(W1); gb1 = np.zeros_like(b1)
    gW2 = np.zeros_like(W2); gb2 = np.zeros_like(b2)
    for x, y in batch:
        dW1, db1, dW2, db2 = backprop(x, W1, b1, W2, b2, y)
        gW1 += dW1; gb1 += db1; gW2 += dW2; gb2 += db2
    m = len(batch)
    W1 -= (eta / m) * gW1; b1 -= (eta / m) * gb1
    W2 -= (eta / m) * gW2; b2 -= (eta / m) * gb2
    return W1, b1, W2, b2

def evaluate(test_data, W1, b1, W2, b2):
    def predict(x):
        a1 = relu(W1 @ x + b1)
        a2 = softmax(W2 @ a1 + b2)  
        return int(np.argmax(a2))
    return sum(int(predict(x) == label) for x, label in test_data)

def SGD(training_data, test_data, epochs, mini_batch_size, eta,  n_hidden=30, seed=1):
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((n_hidden, 784)) / np.sqrt(784); b1 = rng.standard_normal(n_hidden)
    W2 = rng.standard_normal((10, n_hidden)) / np.sqrt(n_hidden); b2 = rng.standard_normal(10)

    n = len(training_data)
    for e in range(epochs):
        rng.shuffle(training_data)

        for k in range(0, n, mini_batch_size):
            batch = training_data[k:k + mini_batch_size]
            W1, b1, W2, b2 = update_mini_batch(batch, W1, b1, W2, b2, eta)

        correct = evaluate(test_data, W1, b1, W2, b2)

        print(f"Epoch {e + 1:2d}: {correct} / {len(test_data)}"
        f"  ({100 * correct / len(test_data):.2f}%)")

    return W1, b1, W2, b2

def predict_proba(params, images):
    """params: (W1, b1, W2, b2).  images: numpy array (N, 784) or (N, 28, 28), values in [0, 1].
    Returns a numpy array (N, 10): row i = the 10 probabilities for image i, summing to 1."""

    X = images.reshape(len(images), 784)  
    a1 = relu(X @ params[0].T + params[1])
    Z = (a1 @ params[2].T) + params[3]
    m = Z.max(axis=1, keepdims=True)
    E = np.exp(Z - m)
    total_per_row = E.sum(axis=1, keepdims=True)
    probs = E / total_per_row
    
    return probs

def load_net(path):
    d = np.load(path)
    return d["W1"], d["b1"], d["W2"], d["b2"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    training_data, test_data = load_mnist()
    W1, b1, W2, b2 = SGD(training_data, test_data, epochs=30, mini_batch_size=10, eta=0.1, seed=args.seed)
    
    path = os.path.join(os.path.dirname(__file__), "models", f"net_seed{args.seed}.npz")
    
    # Save the trained weights so the visualizer can load them without retraining.
    np.savez(path, W1=W1, b1=b1, W2=W2, b2=b2)
    print(f"saved weights: {path}")

    loaded_params = load_net(path)
    probs = predict_proba(params=loaded_params, images=np.stack([x for x, label in test_data]))
    predictions = probs.argmax(axis=1)
    labels = np.array([label for x, label in test_data])
    correct = predictions == labels
    accuracy = correct.mean()


    noise = np.random.default_rng(NOISE_SEED).random((1000, 784))
    noise_probs = predict_proba(params=loaded_params, images=noise)
    noise_confidence = noise_probs.max(axis=1)
    average_confidence = noise_confidence.mean()
    # See what number noise is biased on
    noise_classes = np.bincount(noise_probs.argmax(axis=1), minlength=10)

    print(f"Test accuracy: {accuracy * 100:.2f}%\nNoise baseline : {average_confidence * 100:.2f}%")
    
    print(f"Noise lands in classes 0-9: {noise_classes.tolist()}")




        
