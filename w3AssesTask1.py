import numpy as np
import matplotlib.pyplot as plt
import torch

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))

def softmax(x):
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)

def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)

def cross_entropy(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )

print("Softmax:", np.round(softmax(np.array([2.0, 1.0, 0.1])), 3))

w = 1
x = 2
b = 0
t = 10

dw = 2 * (w * x + b - t) * x
db = 2 * (w * x + b - t)

print("Hand gradient:", dw, db)

w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

loss = (w * 2 + b - 10) ** 2
loss.backward()

print("Autograd: w.grad =", w.grad.item())
print("Autograd: b.grad =", b.grad.item())

def train_network(lr, epochs=5000):
    np.random.seed(42)

    W1 = np.random.randn(2, 4)
    b1 = np.zeros((1, 4))

    W2 = np.random.randn(4, 1)
    b2 = np.zeros((1, 1))

    losses = []

    for epoch in range(epochs):
        z1 = X @ W1 + b1
        a1 = relu(z1)

        z2 = a1 @ W2 + b2
        a2 = sigmoid(z2)

        loss = cross_entropy(y, a2)
        losses.append(loss)

        dz2 = (a2 - y) / len(X)

        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        dz1 = (dz2 @ W2.T) * (z1 > 0)

        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        W1 -= lr * dW1
        b1 -= lr * db1

        W2 -= lr * dW2
        b2 -= lr * db2

    z1 = X @ W1 + b1
    a1 = relu(z1)

    z2 = a1 @ W2 + b2
    predictions = sigmoid(z2)

    return losses, predictions

losses, predictions = train_network(0.5)

print("XOR predictions after training:",
      np.round(predictions.flatten(), 2))

loss_001, _ = train_network(0.01)
loss_05, _ = train_network(0.5)
loss_5, _ = train_network(5)

plt.plot(loss_001, label="Learning rate 0.01")
plt.plot(loss_05, label="Learning rate 0.5")
plt.plot(loss_5, label="Learning rate 5")

plt.xlabel("Epoch")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("XOR Network Loss Curve")
plt.legend()
plt.show()

print("\nDropout:")
print("Randomly disables neurons during training.")
print("It helps reduce overfitting.")

print("\nBatchNorm:")
print("Normalizes layer inputs during training.")
print("It can make neural network training more stable.")

print("\nEarly Stopping:")
print("Stops training when validation performance stops improving.")
print("It helps prevent overfitting.")
