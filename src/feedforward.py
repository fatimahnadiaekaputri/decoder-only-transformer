import numpy as np

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi)*(x + 0.044715*x**3)))

class FeedForward:
    def __init__(self, d_model, d_ff, seed=3):
        rng = np.random.RandomState(seed)
        self.W1 = rng.normal(scale=d_model**-0.5, size=(d_model, d_ff))
        self.b1 = np.zeros((d_ff,))
        self.W2 = rng.normal(scale=d_ff**-0.5, size=(d_ff, d_model))
        self.b2 = np.zeros((d_model,))
    def __call__(self, x):
        return (gelu(x @ self.W1 + self.b1) @ self.W2) + self.b2
