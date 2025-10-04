import numpy as np

# positional encoding using sinusoidal
def sinusoidal_pe(max_len, d_model):
    pos = np.arange(max_len)[:, None]
    i = np.arange(d_model)[None, :]
    angle = pos / np.power(10000, (2*(i//2))/d_model)
    pe = np.zeros((max_len, d_model), dtype=np.float32)
    pe[:, 0::2] = np.sin(angle[:, 0::2])
    pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe

class PositionalEncoding:
    def __init__(self, max_len, d_model, mode='sinusoidal', seed=1):
        self.mode = mode
        if mode == 'sinusoidal':
            self.pe = sinusoidal_pe(max_len, d_model)
        else:
            raise ValueError("Mode harus sinusoidal.")
    def get(self, seq_len):
        return self.pe[:seq_len]
