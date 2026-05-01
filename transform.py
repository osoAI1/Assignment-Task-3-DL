import numpy as np

sentence = ["What", "are", "the", "symptoms", "of", "diabetes"]

# Assume embedding size = 4
X = np.array([
    [0.2, 0.1, 0.4, 0.7],  # What
    [0.3, 0.5, 0.1, 0.2],  # are
    [0.6, 0.1, 0.8, 0.4],  # the
    [0.9, 0.7, 0.3, 0.5],  # symptoms
    [0.1, 0.4, 0.6, 0.2],  # of
    [0.8, 0.9, 0.5, 0.6]   # diabetes
])

Wq = np.random.rand(4, 4)
Wk = np.random.rand(4, 4)
Wv = np.random.rand(4, 4)


Q = X @ Wq
K = X @ Wk
V = X @ Wv

scores = Q @ K.T


dk = K.shape[1]
scaled_scores = scores / np.sqrt(dk)


def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

attention_weights = softmax(scaled_scores)


output = attention_weights @ V

print(f"Attention Scores:\n{scores}")

print(f"\nAttention Weights:\n{attention_weights}")

print(f"\nSelf-Attention Output:\n{output}")