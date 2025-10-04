import matplotlib.pyplot as plt
import numpy as np

def plot_attention(attn, title="Attention Heads"):
    heads = attn.shape[1]
    fig, axes = plt.subplots(1, heads, figsize=(12, 3))
    fig.suptitle(title)
    for i in range(heads):
        axes[i].imshow(attn[0, i], cmap="viridis")
        axes[i].set_title(f"Head {i+1}")
        axes[i].set_xlabel("Key positions")
        axes[i].set_ylabel("Query positions")
    plt.tight_layout()
    plt.show()

def compare_probabilities(probs_tied, probs_untied):
    plt.figure(figsize=(8,4))
    plt.plot(probs_tied[0], label="Weight Tied", marker="o")
    plt.plot(probs_untied[0], label="No Weight Tying", marker="x")
    plt.title("Comparison of Output Probabilities")
    plt.xlabel("Token Index in Vocabulary")
    plt.ylabel("Probability")
    plt.legend()
    plt.grid(True)
    plt.show()

def compare_logits(logits_tied, logits_untied):
    plt.figure(figsize=(8,4))
    plt.plot(logits_tied[0,-1,:], label="Weight Tied")
    plt.plot(logits_untied[0,-1,:], label="No Weight Tying")
    plt.title("Logits Comparison (Last Token)")
    plt.xlabel("Vocabulary Index")
    plt.ylabel("Logit Value")
    plt.legend()
    plt.grid(True)
    plt.show()
