import numpy as np

class Node:
    def __init__(self, data=None, left=None, right=None, op_name=None):
        self.data = data
        self.left = left
        self.right = right
        self.op_name = op_name
        self.parents = []
        
        # Automatic parent registration for the backward climb
        if left is not None and self not in left.parents:
            left.parents.append(self)
        if right is not None and self not in right.parents:
            right.parents.append(self)

    # Operator overloads to support Activation macros and inline math
    def __add__(self, other): return Node(left=self, right=other, op_name="+")
    def __sub__(self, other): return Node(left=self, right=other, op_name="-")
    def __mul__(self, other): return Node(left=self, right=other, op_name="*")
    def __truediv__(self, other): return Node(left=self, right=other, op_name="/")
    def __pow__(self, other): return Node(left=self, right=other, op_name="**")
    def __matmul__(self, other): return Node(left=self, right=other, op_name="@")
    def __abs__(self): return Node(left=self, op_name="abs")
    
    def exp(self): return Node(left=self, op_name="exp")
    def log(self): return Node(left=self, op_name="log")
    def sum(self): return Node(left=self, op_name="sum")

class Activation:
    @staticmethod
    def sigmoid(x: Node):
        # Formula: 1 / (1 + exp(-x))
        return Node(1.0) / (Node(1.0) + (Node(0.0) - x).exp())

    @staticmethod
    def relu(x: Node):
        # Formula: (x + |x|) / 2
        return (x + abs(x)) / Node(2.0)

    @staticmethod
    def tanh(x: Node):
        # Formula: (exp(x) - exp(-x)) / (exp(x) + exp(-x))
        pos, neg = x.exp(), (Node(0.0) - x).exp()
        return (pos - neg) / (pos + neg)

    @staticmethod
    def softmax(x: Node):
        # Formula: exp(x) / sum(exp(x))
        exps = x.exp()
        return exps / exps.sum()

class Engine:
    def __init__(self, root: Node):
        self.root = root
        self.data_registry = {}
        self.grad_registry = {} 

    def clear_registries(self):
        """Empties the stored results and gradients."""
        self.data_registry.clear()
        self.grad_registry.clear()

    def _calculate(self, op_name, left_val, right_val):
        match op_name:
            case "+":   return left_val + right_val
            case "-":   return left_val - right_val
            case "*":   return left_val * right_val
            case "/":   return left_val / right_val
            case "**":  return left_val ** right_val
            case "@":   return left_val @ right_val
            case "exp": return np.exp(left_val)
            case "log": return np.log(left_val)
            case "abs": return np.abs(left_val)
            case "sum": return np.sum(left_val)
            case _:     return None

    def _gradient(self, op_name, op1, op2):
        match op_name:
            case "+":   return 1.0, 1.0
            case "-":   return 1.0, -1.0
            case "*":   return self.data_registry[op2], self.data_registry[op1]
            case "/":
                u, v = self.data_registry[op1], self.data_registry[op2]
                return 1.0 / v, -u / (v**2)
            case "**":
                u, v = self.data_registry[op1], self.data_registry[op2]
                return v * (u**(v - 1)), (u**v) * np.log(u)
            case "@":   return self.data_registry[op2], self.data_registry[op1]
            case "exp": return np.exp(self.data_registry[op1]), None
            case "log": return 1.0 / self.data_registry[op1], None
            case "abs": return np.sign(self.data_registry[op1]), None
            case "sum": return 1.0, None
            case _:     return None, None

    def forward(self):
        
        result = self._forward(self.root)
        return result

    def _forward(self, node):
        curr = node
        if node is None:
            return None
        if curr in self.data_registry: return self.data_registry[curr]
        if curr.data is not None:
            self.data_registry[curr] = curr.data
            return curr.data

        # Paradox handling: replace missing children with self
        t_left = curr.left
        t_right = curr.right
        
        result = self._calculate(curr.op_name, self._forward(t_left), self._forward(t_right))
        self.data_registry[curr] = result
        return result
            

    def backward(self, node):
        # Root case: no parents means gradient of self w.r.t self is 1.0
        if not node.parents:
            return 1.0
        if node in self.grad_registry:
            return self.grad_registry[node]
        
        total_grad = 0.0
        for parent in node.parents:
            # Recursive climb to find upstream influence
            upstream_grad = self.backward(parent)
            d_left, d_right = self._gradient(parent.op_name, parent.left, parent.right)

        
            # Accumulate if node is an explicit child in the graph structure
            if parent.op_name == '@':
                if node == parent.left:
                    if np.isscalar(upstream_grad):
                        total_grad += d_left.T * upstream_grad
                    else:
                        total_grad += upstream_grad @ d_left.T
                if node == parent.right:
                    if np.isscalar(upstream_grad):
                        total_grad += (d_right.T if d_right is not None else 0.0) * upstream_grad
                    else:
                        total_grad += (d_right.T if d_right is not None else 0.0) @ upstream_grad
            else:   
                if node == parent.left:
                    total_grad += upstream_grad * d_left
                if node == parent.right:
                    total_grad += upstream_grad * (d_right if d_right is not None else 0.0)
        
        self.grad_registry[node] = total_grad
        return total_grad

    def step(self, lr=0.01):
        for node in self.grad_registry:
            # If the node has no operation, it's a leaf/parameter
            if node.op_name is None:
                if node.data is not None:
                    # Gradient Descent update
                    node.data -= lr * self.grad_registry[node]
