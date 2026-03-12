#  MLEngine: A Minimalist Autograd Library

> **Note on Authorship:** I am the architect of the system and I decided every line in this Engine. I used AI as a tool to help me write this.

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

# 1. Setup XOR Data
x_data = np.array([[0,0], [0,1], [1,0], [1,1]])
y_target = np.array([[0], [1], [1], [0]])

# 2. Initialize Weights & Biases (Symmetry Breaking)
W1 = Node(data=np.random.randn(2, 5) * 0.1)
B1 = Node(data=np.zeros((1, 5)))
W2 = Node(data=np.random.randn(5, 8) * 0.1)
B2 = Node(data=np.zeros((1, 8)))
W3 = Node(data=np.random.randn(8, 1) * 0.1)
B3 = Node(data=np.zeros((1, 1)))

X, Y = Node(data=x_data), Node(data=y_target)
lr = 0.1

# 3. Training Loop
for i in range(500):
    # Reset graph connections to prevent accumulation
    for leaf in [W1, B1, W2, B2, W3, B3, X]:
        leaf.parents = []
        
    # FORWARD PASS: Build the computational graph
    h1 = Activation.relu((X @ W1) + B1)
    h2 = Activation.relu((h1 @ W2) + B2)
    out = (h2 @ W3) + B3
    
    # Define Loss (Sum of Squared Errors)
    loss = ((out - Y) * (out - Y)).sum()
    
    # BACKWARD PASS: Compute gradients
    engine = Engine(loss)
    engine.forward()
    engine.backward(loss)
    
    # UPDATE: Manual Gradient Descent
    for param in [W1, B1, W2, B2, W3, B3]:
        grad = engine.grad_registry[param]
        # Handle broadcasting for Biases
        if grad.shape != param.data.shape:
            grad = np.sum(grad, axis=0, keepdims=True)
        param.data -= lr * grad
        
    if i % 50 == 0:
        print(f"Epoch {i}: Loss {engine.data_registry[loss]:.4f}")

