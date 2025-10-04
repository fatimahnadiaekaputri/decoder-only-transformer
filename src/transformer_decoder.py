import numpy as np
from .embeddings import TokenEmbedding
from .positional_encoding import PositionalEncoding
from .decoder_block import DecoderBlock
from .attention import causal_mask, softmax

class TransformerDecoder:
    def __init__(self, vocab_size, max_len, d_model, num_heads, d_ff, num_layers, tie_weights=True):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tie_weights = tie_weights

        # Embedding + Positional encoding
        self.embed = TokenEmbedding(vocab_size, d_model)
        self.pos = PositionalEncoding(max_len, d_model)
        self.layers = [DecoderBlock(d_model, num_heads, d_ff) for _ in range(num_layers)]

        # Output projection
        if not tie_weights:
            self.W_out = np.random.randn(d_model, vocab_size) * d_model**-0.5
        else:
            self.W_out = None  # pakai shared embedding weight

    def forward(self, token_ids):
        b, t = token_ids.shape
        x = self.embed(token_ids)
        x += self.pos.get(t) # positional encoding

        # Masked multi-head attention + feed-forward
        mask = causal_mask(t) 
        attn_all = []

        for layer in self.layers:
            x, attn = layer(x, mask)
            attn_all.append(attn)

        # Output projection (Using Weight tying or not) 
        if self.tie_weights:
            logits = x @ self.embed.W.T
        else:
            logits = x @ self.W_out

        probs_last = softmax(logits[:, -1, :]) # last softmax
        return logits, probs_last, attn_all

    def count_parameters(self):
        """Hitung total parameter"""
        total = self.embed.W.size
        if not self.tie_weights:
            total += self.W_out.size
        return total
