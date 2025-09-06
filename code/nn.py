
# Import required modules
import random
from engine import Value


# Base class for all neural network modules
class Module:
    def zero_grad(self):
        """Sets gradients of all parameters to zero."""
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        """Returns a list of parameters for the module."""
        return []


# Represents a single neuron with nin inputs
class Neuron(Module):
    def __init__(self, nin, nonlin=True):
        """
        Initializes the neuron with random weights and zero bias.
        Args:
            nin (int): Number of inputs to the neuron.
            nonlin (bool): If True, applies ReLU activation; else linear.
        """
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]  # weights
        self.b = Value(0)  # bias
        self.nonlin = nonlin  # activation type

    def __call__(self, x):
        """
        Computes the output of the neuron for input x.
        Args:
            x (list of Value): Input values.
        Returns:
            Value: Output after applying activation.
        """
        act = sum((wi*xi for wi,xi in zip(self.w, x)), self.b)  # weighted sum + bias
        return act.relu() if self.nonlin else act  # apply activation

    def parameters(self):
        """Returns all weights and bias as parameters."""
        return self.w + [self.b]

    def __repr__(self):
        """String representation of the neuron."""
        return f"{'ReLU' if self.nonlin else 'Linear'}Neuron({len(self.w)})"


# Represents a layer of neurons
class Layer(Module):
    def __init__(self, nin, nout, **kwargs):
        """
        Initializes a layer with nout neurons, each with nin inputs.
        Args:
            nin (int): Number of inputs to each neuron.
            nout (int): Number of neurons in the layer.
            **kwargs: Additional arguments for Neuron (e.g., nonlin).
        """
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        """
        Computes the output of the layer for input x.
        Args:
            x (list of Value): Input values.
        Returns:
            list of Value or Value: Output from all neurons.
        """
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out  # single neuron returns scalar

    def parameters(self):
        """Returns all parameters of all neurons in the layer."""
        return [p for n in self.neurons for p in n.parameters()]

    def __repr__(self):
        """String representation of the layer."""
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


# Multi-Layer Perceptron (MLP) composed of multiple layers
class MLP(Module):
    def __init__(self, nin, nouts):
        """
        Initializes an MLP with given layer sizes.
        Args:
            nin (int): Number of inputs to the network.
            nouts (list of int): List of output sizes for each layer.
        """
        sz = [nin] + nouts  # sizes of each layer
        # Create layers; last layer is linear, others are ReLU
        self.layers = [Layer(sz[i], sz[i+1], nonlin=i!=len(nouts)-1) for i in range(len(nouts))]

    def __call__(self, x):
        """
        Forward pass through all layers of the MLP.
        Args:
            x (list of Value): Input values.
        Returns:
            Value or list of Value: Output of the network.
        """
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        """Returns all parameters of all layers in the MLP."""
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        """String representation of the MLP."""
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"