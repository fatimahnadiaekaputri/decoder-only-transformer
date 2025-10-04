import numpy as np
from .attention import MultiHeadAttention
from .feedforward import FeedForward

# normalisasi per token
class LayerNorm:
    def __init__(self, d_model, eps=1e-5):
        self.gamma = np.ones((d_model,))
        self.beta = np.zeros((d_model,))
        self.eps = eps
    def __call__(self, x):
        mean = np.mean(x, axis=-1, keepdims=True)
        var = np.var(x, axis=-1, keepdims=True)
        return self.gamma * (x - mean) / np.sqrt(var + self.eps) + self.beta

class DecoderBlock:
    def __init__(self, d_model, num_heads, d_ff):
        self.ln1 = LayerNorm(d_model)
        self.ln2 = LayerNorm(d_model)
        self.mha = MultiHeadAttention(d_model, num_heads) 
        self.ff = FeedForward(d_model, d_ff)
    def __call__(self, x, mask):
        x_norm = self.ln1(x) # pre-norm
        attn_out, attn = self.mha(x_norm, mask)
        x2 = x + attn_out # residual connection

        # LayerNorm kedua + Feed-Forward Network (FFN)
        x2_norm = self.ln2(x2)
        ff_out = self.ff(x2_norm)
        return x2 + ff_out, attn # residual connection
