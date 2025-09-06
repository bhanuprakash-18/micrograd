
# Import math for mathematical operations
import math

# Value class represents a scalar value and its gradient for autograd
class Value:
    """
    Stores a single scalar value and its gradient.
    Supports automatic differentiation via backward method.
    """

    def __init__(self, data, _children=(), _op=''):
        """
        Initialize a Value object.
        Args:
            data (float): The scalar value.
            _children (tuple): Parent nodes for autograd graph.
            _op (str): Operation that produced this node.
        """
        self.data = data  # scalar value
        self.grad = 0     # gradient
        # internal variables for autograd graph construction
        self._backward = lambda: None  # function to compute gradient
        self._prev = set(_children)    # parent nodes
        self._op = _op                 # operation name (for debugging/graphviz)

    def __add__(self, other):
        """
        Add two Value objects (or Value and scalar).
        Returns a new Value with autograd info.
        """
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            # Gradient of addition is distributed to both operands
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        """
        Multiply two Value objects (or Value and scalar).
        Returns a new Value with autograd info.
        """
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            # Gradient of multiplication uses the other operand's value
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __pow__(self, other):
        """
        Raise Value to a power (int/float only).
        Returns a new Value with autograd info.
        """
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data**other, (self,), f'**{other}')

        def _backward():
            # Power rule for gradients
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        """
        Applies ReLU activation (max(0, x)).
        Returns a new Value with autograd info.
        """
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            # Gradient flows only if output > 0
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out
    
    def tanh(self):
        """
        Applies tanh activation function.
        Returns a new Value with autograd info.
        """
        out = Value((math.exp(2*self.data)-1)/(math.exp(2*self.data)+1), (self,), 'tanh')
        def _backward():
            # Derivative of tanh: 1 - tanh^2(x)
            self.grad += (1-out.data**2)*out.grad
        out._backward = _backward
        return out

    def backward(self):
        """
        Computes gradients for all nodes in the autograd graph using backpropagation.
        Sets self.grad = 1 and propagates gradients backward.
        """
        # Build topological order of nodes in the graph
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        # Apply chain rule in reverse topological order
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    def __neg__(self):
        """Negation: -self"""
        return self * -1

    def __radd__(self, other):
        """Right-side addition: other + self"""
        return self + other

    def __sub__(self, other):
        """Subtraction: self - other"""
        return self + (-other)

    def __rsub__(self, other):
        """Right-side subtraction: other - self"""
        return other + (-self)

    def __rmul__(self, other):
        """Right-side multiplication: other * self"""
        return self * other

    def __truediv__(self, other):
        """Division: self / other"""
        return self * other**-1

    def __rtruediv__(self, other):
        """Right-side division: other / self"""
        return other * self**-1

    def __repr__(self):
        """String representation of Value object."""
        return f"Value(data={self.data}, grad={self.grad})"