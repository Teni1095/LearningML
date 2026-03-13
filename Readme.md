#  MLEngine: A Minimalist Autograd Library

> **Note on Authorship:** I am the architect of the system and I decided every line in this Engine. I used AI as a tool to help me write this.

**Why I built this:** I built this to understand how backpropagation actually works. I kept following the logic- chain rule, partial derivatives, recursive traversal, until I arrived at computation graphs as a natural solution. I later discovered this approach is the foundation of PyTorch's dynamic autograd. The XOR test confirms gradients flow correctly end to end.

**MLEngine** is a lightweight automatic differentiation engine built from scratch using Python and NumPy. It enables the construction of computational graphs to automate the forward and backward passes required for machine learning.

---

##  Core Architecture

This engine is defined by three core classes that work together to build and solve computational graphs.

### 1. The `Node` Class
**Nodes** are the building blocks for this MLEngine. A Node carries the initial data and the graph structure, which it builds automatically using **operator overloads**.
* **Automatic Linking**: Automatically registers `parents` for the backward climb.
* **Operator Overloading**: Supports native math syntax like `X = Node(2), Y = Node(3), Z = X + Y`.

### 2. The `Engine` Class
The **Engine** is the driver of the entire system. By calling `engine.forward()`, the math is calculated recursively from the graph structure.
* **Calculation**: Uses registries to store and retrieve intermediate results.
* **Backpropagation**: Implements the chain rule to compute gradients for nodes in the graph.
* **Optimization**: Updates parameter nodes via Gradient Descent using the `step()` method.

### 3. The `Activation` Class
This class contains **Activation functions** to help non-linearize the neurons. These are implemented as static methods that return new computational sub-graphs.
* **Sigmoid**: $1 / (1 + \exp(-x))$
* **ReLU**: $(x + |x|) / 2$
* **Tanh**: $(\exp(x) - \exp(-x)) / (\exp(x) + \exp(-x))$
* **Softmax**: $\exp(x) / \text{sum}(\exp(x))$

---

##  Practical Example: Solving XOR
The following script demonstrates how to use **MLEngine** to train a 3-layer neural network to solve the classic XOR problem.


```python
from MLClass2 import Node, Engine, Activation
import numpy as np

# XOR Data
x_data = np.array([[0,0], [0,1], [1,0], [1,1]])
y_target = np.array([[0], [1], [1], [0]])

# Initialize Weights (Random is better for XOR to "break symmetry")
W1 = Node(data=np.random.randn(2, 5) * 0.1)
B1 = Node(data=np.zeros((1, 5)))
W2 = Node(data=np.random.randn(5, 8) * 0.1)
B2 = Node(data=np.zeros((1, 8)))
W3 = Node(data=np.random.randn(8, 1) * 0.1)
B3 = Node(data=np.zeros((1, 1)))

X = Node(data=x_data)
Y = Node(data=y_target)

lr = 0.1



for i in range(1000):
    
    for leaf in [W1, B1, W2, B2, W3, B3, X]:
        leaf.parents = []
        
# 2. THE FORWARD PASS: Re-calculate and link the graph
    h1 = Activation.relu((X @ W1) + B1)
    h2 = Activation.relu((h1 @ W2) + B2)
    out = (h2 @ W3) + B3
    
    diff = out - Y
    loss = (diff * diff).sum()
    
    # --- BACKWARD ---
    engine = Engine(loss)
    engine.forward()
    engine.grad_registry = {}
    engine.backward(W1)
    engine.backward(B1)
    engine.backward(W2)
    engine.backward(B2)
    engine.backward(W3)
    engine.backward(B3)

    
    # --- UPDATE (Leaf nodes only) ---
    for param in [W1, B1, W2, B2, W3, B3]:
        grad = engine.grad_registry[param]
        # Handle broadcasting sum for biases
        if grad.shape != param.data.shape:
            grad = np.sum(grad, axis=0, keepdims=True)
        param.data -= lr * grad
        
    if i % 50 == 0:
        print(f"Epoch {i}: Loss {engine.data_registry[loss]:.4f}")

    if i == 999:
        # Final Prediction
        print("\nFinal Predictions:")
        print(engine.data_registry[out])
    engine.clear_registries()
```

##  The output
```
Epoch 0: Loss 2.0017
Epoch 50: Loss 0.9441
Epoch 100: Loss 0.1458
Epoch 150: Loss 0.0000
Epoch 200: Loss 0.0000
Epoch 250: Loss 0.0000
Epoch 300: Loss 0.0000
Epoch 350: Loss 0.0000
Epoch 400: Loss 0.0000
Epoch 450: Loss 0.0000
Epoch 500: Loss 0.0000
Epoch 550: Loss 0.0000
Epoch 600: Loss 0.0000
Epoch 650: Loss 0.0000
Epoch 700: Loss 0.0000
Epoch 750: Loss 0.0000
Epoch 800: Loss 0.0000
Epoch 850: Loss 0.0000
Epoch 900: Loss 0.0000
Epoch 950: Loss 0.0000

Final Predictions:
[[ 3.14992935e-14]
 [ 1.00000000e+00]
 [ 1.00000000e+00]
 [-2.70476814e-14]]
```
