import numpy as np

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

# mask segitiga bawah untuk causal masking 
def causal_mask(seq_len):
    return np.tril(np.ones((seq_len, seq_len), dtype=np.float32))[np.newaxis, np.newaxis, :, :]

# untuk memproses multi head paralel
def split_heads(x, num_heads):
    b, t, d = x.shape
    hd = d // num_heads
    return x.reshape(b, t, num_heads, hd).transpose(0,2,1,3)

def combine_heads(x):
    b, h, t, hd = x.shape
    return x.transpose(0,2,1,3).reshape(b, t, h*hd)

class MultiHeadAttention:
    def __init__(self, d_model, num_heads, seed=2):
        rng = np.random.RandomState(seed)
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.Wq = rng.normal(scale=d_model**-0.5, size=(d_model, d_model))
        self.Wk = rng.normal(scale=d_model**-0.5, size=(d_model, d_model))
        self.Wv = rng.normal(scale=d_model**-0.5, size=(d_model, d_model))
        self.Wo = rng.normal(scale=d_model**-0.5, size=(d_model, d_model))
    def __call__(self, x, mask=None):
        # linear projection
        Q = x @ self.Wq
        K = x @ self.Wk
        V = x @ self.Wv
        Qh = split_heads(Q, self.num_heads)
        Kh = split_heads(K, self.num_heads)
        Vh = split_heads(V, self.num_heads)
        # scaled dot product attention
        scores = np.matmul(Qh, Kh.transpose(0,1,3,2)) / np.sqrt(self.head_dim)
        if mask is not None:
            scores = np.where(mask==1, scores, -1e9) # causal mask
        attn = softmax(scores)
        out = np.matmul(attn, Vh)
        concat = combine_heads(out)
        return concat @ self.Wo, attn
