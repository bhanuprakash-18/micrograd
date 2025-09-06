# Micrograd Neural Network Engine

This project is a minimal neural network engine inspired by micrograd, implemented in pure Python. It includes a simple autograd engine, a neural network module, and a demo notebook for training and experimentation.

## Project Structure
- `engine.py`: Core autograd engine and Value class for automatic differentiation.
- `nn.py`: Neural network modules (Neuron, Layer, MLP).
- `test.ipynb`: Jupyter notebook demo for training and experimenting with the neural network.

## Getting Started
1. Clone this repository:
   ```sh
   git clone https://github.com/bhanuprakash-18/micrograd.git
   cd Micrograd
   ```
2. (Optional) Create a virtual environment:
   ```sh
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```sh
   pip install pandas matplotlib
   ```
4. Run the notebook `test.ipynb` to see a training example.

## Example Usage
```python
from engine import Value
from nn import MLP

# Create a simple MLP
mlp = MLP(3, [4, 4, 1])
output = mlp([2.0, 3.0, -1.0])
print(output)
```

## License
MIT
