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


