import numpy as np

class TokenEmbedding:
    def __init__(self, vocab_size, d_model, seed=0):
        rng = np.random.RandomState(seed)
        self.W = rng.normal(scale=d_model**-0.5, size=(vocab_size, d_model)).astype(np.float32)

    def __call__(self, ids):
        return self.W[ids]
