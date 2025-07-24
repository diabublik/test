import torch
import numpy as np
from torchvision import datasets
import sys

mnist_train = datasets.MNIST(root="./data", train=True, download=False)
mnist_test = datasets.MNIST(root="./data", train=False, download=False)

images = mnist_train.data[:1000].float().reshape(1000, 28*28) / 255.0
labels = mnist_train.targets[:1000]

one_hot_labels = torch.zeros(len(labels), 10)
one_hot_labels[torch.arange(len(labels)), labels] = 1

test_images = mnist_test.data.float().reshape(10000, 28*28) / 255.0
test_labels = mnist_test.targets

one_hot_test_labels = torch.zeros(len(test_labels), 10)
one_hot_test_labels[torch.arange(len(test_labels)), test_labels] = 1

torch.manual_seed(1)

tanh = lambda x: np.tanh(x)
tanh_2_deriv = lambda x: 1 - (x ** 2)

alpha, iterations, hidden_size = 0.02, 300, 100
pixels_in_image, num_labels, batch_size = 784, 10, 32
dropout_prob = 0.5

weights_0_1 = 0.02 * torch.rand((pixels_in_image, hidden_size)) - 0.01 # (784, 100)
weights_1_2 = 0.02 * torch.rand((hidden_size, num_labels)) - 0.01 # (100, 10)

for j in range(iterations):
    error, correct_count = 0.0, 0.0
    
    for batch_start in range(0, len(labels), batch_size):
        batch_end = batch_start + batch_size

        layer_0 = images[batch_start:batch_end] # (32, 784)

        layer_1 = tanh(layer_0 @ weights_0_1)
        dropout_mask = (torch.rand(layer_1.size()) > dropout_prob).float()
        layer_1 = layer_1 * dropout_mask / (1.0 - dropout_prob) # (32, 100)

        layer_2 = torch.softmax(layer_1 @ weights_1_2, dim=1) # (32, 10)

        batch_labels = one_hot_labels[batch_start:batch_end]
        error += torch.sum((batch_labels - layer_2) ** 2).item()
        correct_count += torch.sum(torch.argmax(layer_2, dim=1) == labels[batch_start:batch_end]).item()

        layer_2_delta = (layer_2 - batch_labels) / batch_size # (32, 10)
        layer_1_delta = (layer_2_delta @ weights_1_2.T) * tanh_2_deriv(layer_1) * dropout_mask # (32, 100)

        weights_1_2 -= alpha * (layer_1.T @ layer_2_delta)
        weights_0_1 -= alpha * (layer_0.T @ layer_1_delta)

    train_error = error / len(labels)
    train_acc = correct_count / len(labels)

    test_error, test_cor_count = 0.0, 0.0
    for test_batch_start in range(0, len(test_labels), batch_size):
        test_batch_end = test_batch_start + batch_size
        test_layer_0 = test_images[test_batch_start:test_batch_end]
        test_layer_1 = tanh(test_layer_0 @ weights_0_1)
        
        test_layer_2 = test_layer_1 @ weights_1_2

        test_batch_labels = one_hot_test_labels[test_batch_start:test_batch_end]
        test_error += torch.sum((test_batch_labels - test_layer_2) ** 2).item()
        test_cor_count += torch.sum(torch.argmax(test_layer_2, dim=1) == test_labels[test_batch_start:test_batch_end]).item()

    test_error /= len(test_labels)
    test_acc = test_cor_count / len(test_labels)

    print(f"Epoch = {j + 1} | train_acc = {train_acc:.4f} | test_acc = {test_acc:.4f}")

