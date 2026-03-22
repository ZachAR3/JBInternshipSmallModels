import numpy as np
import requests
import os
import re
from collections import Counter
from typing import List, Tuple, Dict
from numpy.typing import NDArray
from tqdm import tqdm

def download_tiny_shakespeare(filepath: str = "input.txt") -> str:
    """Downloads the Tiny Shakespeare dataset as a lightweight text corpus."""
    if not os.path.exists(filepath):
        print("Downloading Tiny Shakespeare dataset...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        response = requests.get(url)
        response.raise_for_status()
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(response.text)
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()

def tokenize_and_build_vocab(text: str, min_count: int = 5) -> Tuple[List[int], Dict[str, int], Dict[int, str], Dict[int, int]]:
    """Tokenizes text, builds vocabulary, and maps words to integer indices."""
    print("Tokenizing text and building vocabulary...")
    words = re.findall(r'\b\w+\b', text.lower())
    word_counts = Counter(words)
    
    vocab = [w for w, count in word_counts.items() if count >= min_count]
    word2idx = {w: i for i, w in enumerate(vocab)}
    idx2word = {i: w for i, w in enumerate(vocab)}
    
    corpus_indices = [word2idx[w] for w in words if w in word2idx]
    filtered_counts = {word2idx[w]: word_counts[w] for w in vocab}
    
    return corpus_indices, word2idx, idx2word, filtered_counts

def subsample_corpus(corpus_indices: List[int], counts: Dict[int, int], threshold: float = 1e-4) -> List[int]:
    """
    Subsamples frequent words using the original Mikolov heuristic.
    """
    print("Subsampling frequent words...")
    total_words = len(corpus_indices)
    frequencies = {idx: count / total_words for idx, count in counts.items()}
    
    subsampled_corpus = []
    
    for idx in corpus_indices:
        freq = frequencies[idx]
        # Exact formula from Mikolov's original word2vec.c
        p_keep = (np.sqrt(freq / threshold) + 1) * (threshold / freq)
        
        if np.random.rand() < p_keep:
            subsampled_corpus.append(idx)
            
    return subsampled_corpus

def create_unigram_table(counts: Dict[int, int], vocab_size: int, table_size: int = 100_000_000, power: float = 0.75) -> NDArray[np.int32]:
    """Creates a pre-computed array for O(1) negative sampling."""
    print("Building unigram table for negative sampling...")
    pow_counts = np.array([counts.get(i, 0)**power for i in range(vocab_size)])
    probs = pow_counts / np.sum(pow_counts)
    
    counts_in_table = np.round(probs * table_size).astype(int)
    table = np.zeros(np.sum(counts_in_table), dtype=np.int32)
    
    idx_pointer = 0
    for word_idx, count in enumerate(counts_in_table):
        if count > 0:
            table[idx_pointer:idx_pointer+count] = word_idx
            idx_pointer += count
            
    return table

def generate_batches(corpus: List[int], window_size: int, batch_size: int):
    """
    Yields batches of (target_word, context_word) pairs using pre-allocated NumPy arrays
    to bypass Python list overhead.
    """
    targets = np.empty(batch_size, dtype=np.int32)
    contexts = np.empty(batch_size, dtype=np.int32)
    idx = 0
    
    for i, target in enumerate(corpus):
        actual_window = np.random.randint(1, window_size + 1)
        start = max(0, i - actual_window)
        end = min(len(corpus), i + actual_window + 1)
        
        for j in range(start, end):
            if i != j:
                targets[idx] = target
                contexts[idx] = corpus[j]
                idx += 1
                
                if idx == batch_size:
                    yield targets.copy(), contexts.copy()
                    idx = 0
                    
    if idx > 0:
        yield targets[:idx].copy(), contexts[:idx].copy()

class Word2VecSGNS:
    def __init__(self, vocab_size: int, embedding_dim: int):
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        
        # W1: Target word embeddings
        self.W1 = np.random.uniform(-0.5/embedding_dim, 0.5/embedding_dim, (vocab_size, embedding_dim))
        # W2: Context word embeddings
        self.W2 = np.zeros((vocab_size, embedding_dim))

    @staticmethod
    def sigmoid(x: NDArray[np.float64]) -> NDArray[np.float64]:
        x = np.clip(x, -10, 10)
        return 1 / (1 + np.exp(-x))
        
    def train_batch(self, targets: NDArray[np.int32], contexts: NDArray[np.int32], 
                    unigram_table: NDArray[np.int32], num_neg: int, lr: float) -> float:
        B = len(targets)
        N = num_neg + 1
        
        # O(1) negative sampling
        table_indices = np.random.randint(0, len(unigram_table), size=(B, num_neg))
        negatives = unigram_table[table_indices] 
        
        # Pre-allocate array to avoid np.concatenate overhead
        all_contexts = np.empty((B, N), dtype=np.int32)
        all_contexts[:, 0] = contexts
        all_contexts[:, 1:] = negatives
        
        # Pre-allocate true labels
        labels = np.zeros((B, N), dtype=np.float32)
        labels[:, 0] = 1.0
        
        v_w = self.W1[targets]                 # Shape: (B, D)
        u_vectors = self.W2[all_contexts]      # Shape: (B, N, D)
        
        # --- FORWARD PASS (Einsum Optimization) ---
        # Calculates dot product directly, bypassing massive 3D broadcasting
        scores = np.einsum('bd,bnd->bn', v_w, u_vectors)  # Shape: (B, N)
        preds = self.sigmoid(scores)                      # Shape: (B, N)
        
        # --- BACKWARD PASS ---
        error = preds - labels                            # Shape: (B, N)
        
        # Einsum computes intermediate gradients highly efficiently
        grad_u = np.einsum('bn,bd->bnd', error, v_w)      # Shape: (B, N, D)
        grad_w = np.einsum('bn,bnd->bd', error, u_vectors)# Shape: (B, D)
        
        # --- WEIGHT UPDATE ---
        # np.add.at accumulates gradients correctly when duplicate context/target words exist in the batch
        np.add.at(self.W2, all_contexts, -lr * grad_u)
        np.add.at(self.W1, targets, -lr * grad_w)
        
        # Calculate loss (Binary Cross Entropy)
        eps = 1e-10
        loss = -np.sum(labels * np.log(preds + eps) + (1 - labels) * np.log(1 - preds + eps))
        return loss / B

    def train(self, corpus: List[int], unigram_table: NDArray[np.int32], 
              window_size: int = 5, num_neg: int = 5, 
              batch_size: int = 512, epochs: int = 5, 
              initial_lr: float = 0.025):
        
        # Adjusted total pair estimation factoring in dynamic window resizing
        expected_pairs_per_target = window_size + 1 
        total_batches = (len(corpus) * expected_pairs_per_target) // batch_size
        
        print(f"Starting training for {epochs} epochs...")
        for epoch in range(epochs):
            loss_sum = 0
            batches = generate_batches(corpus, window_size, batch_size)
            
            with tqdm(batches, total=total_batches, desc=f"Epoch {epoch+1}/{epochs}") as pbar:
                for step, (batch_targets, batch_contexts) in enumerate(pbar):
                    progress = (epoch * total_batches + step) / (epochs * total_batches)
                    lr = max(initial_lr * (1.0 - progress), initial_lr * 0.0001) 
                    
                    loss = self.train_batch(batch_targets, batch_contexts, unigram_table, num_neg, lr)
                    loss_sum += loss
                    
                    if step % 100 == 0:
                        pbar.set_postfix({"loss": f"{loss_sum / (step + 1):.4f}", "lr": f"{lr:.5f}"})

if __name__ == "__main__":
    text = download_tiny_shakespeare()
    corpus_indices, word2idx, idx2word, counts = tokenize_and_build_vocab(text, min_count=5)
    
    vocab_size = len(word2idx)
    subsampled_corpus = subsample_corpus(corpus_indices, counts)
    unigram_table = create_unigram_table(counts, vocab_size)
    
    model = Word2VecSGNS(vocab_size, embedding_dim=100)
    model.train(subsampled_corpus, unigram_table, window_size=5, num_neg=5, batch_size=1024, epochs=3)
    
    # Cosine Similarity Sanity Check
    def get_similar_words(word, top_k=5):
        if word not in word2idx: return []
        vec = model.W1[word2idx[word]]
        norms = np.linalg.norm(model.W1, axis=1)
        sims = np.dot(model.W1, vec) / (norms * np.linalg.norm(vec) + 1e-10)
        closest = np.argsort(sims)[::-1][1:top_k+1]
        return [(idx2word[i], f"{sims[i]:.3f}") for i in closest]

    print("\n--- Nearest Neighbors ---")
    for w in ['king', 'queen', 'man', 'woman', 'romeo', 'juliet']:
        if w in word2idx: print(f"'{w}': {get_similar_words(w)}")