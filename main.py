import numpy as np
from src.transformer_decoder import TransformerDecoder
from src.visualize import plot_attention, compare_probabilities, compare_logits

def run_model(tie):
    print(f"\n=== Running model with tie_weights={tie} ===")
    model = TransformerDecoder(
        vocab_size=10, # jumlah token unik
        max_len=16, # panjang maks sequence
        d_model=32, # dimensi embedding per token (ukuran vektor)
        num_heads=4, # jumlah head dalam multi head attention
        d_ff=64, # ukuran hidden layer di feed forward network
        num_layers=2, # jumlah blok decoder
        tie_weights=tie # apakah output layer menggunakan weight tying
    )

    tokens = np.array([[1, 5, 8, 2, 0]]) # input token
    logits, probs_last, attn_all = model.forward(tokens)
    upper_triangle = np.triu(np.ones((tokens.shape[1], tokens.shape[1])), k=1) # cek masking dan dimensi

    print("Logits:", logits.shape)
    print("Sum probs:", np.sum(probs_last))
    print("Probabilities (last):", probs_last)
    print("Predicted token:", np.argmax(probs_last))
    print("Total parameters:", model.count_parameters())
    print("Attention upper-triangle sum:", np.sum(attn_all[0][0, 0] * upper_triangle))

    plot_attention(attn_all[0], f"Layer 1 Attention Heads (tie_weights={tie})")
    return logits, probs_last

def main():
    logits_tied, probs_tied = run_model(True)
    logits_untied, probs_untied = run_model(False)

    compare_probabilities(probs_tied, probs_untied)
    compare_logits(logits_tied, logits_untied)

if __name__ == "__main__":
    main()
