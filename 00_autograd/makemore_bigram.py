"""
makemore Part 1: Bigram Language Model

Following Karpathy's "makemore" series.
Video: https://www.youtube.com/watch?v=PaCmpygFfXo

Goal: Build the simplest possible language model
- Given current character, predict next character
- Just counting and normalizing — no neural network (yet!)

YOUR TASKS:
1. Load the names dataset
2. Build bigram count matrix
3. Convert to probability matrix (with smoothing)
4. Sample names from the model
5. Compute negative log likelihood loss
6. (Optional) Convert to neural network formulation

Dataset: Download names.txt from
https://github.com/karpathy/makemore/blob/master/names.txt
"""

import torch
import matplotlib.pyplot as plt

# =============================================================================
# PART 1: Load and explore the dataset
# =============================================================================

def load_names(filepath: str = 'names.txt') -> list[str]:
    """Load names from file, one per line."""
    words = open(filepath, 'r').read().splitlines()
    return words

def build_char_mappings(words: list[str]) -> tuple[dict, dict]:
    """
    Build character-to-index and index-to-character mappings.
    
    Use '.' as the special start/end token (index 0).
    
    Returns:
        stoi: dict mapping char -> index
        itos: dict mapping index -> char
    """
    chars = sorted(list(set(''.join(words))))
    stoi = {'.': 0, **{c: i+1 for i, c in enumerate(chars)}}
    itos = {0: '.', **{i: c for c, i in stoi.items()}}
    return stoi, itos


# =============================================================================
# PART 2: Build the bigram count matrix
# =============================================================================

def build_count_matrix(words: list[str], stoi: dict) -> torch.Tensor:
    """
    Count all bigram occurrences in the dataset.
    
    Args:
        words: List of names
        stoi: Character to index mapping
        
    Returns:
        N: Count matrix of shape (vocab_size, vocab_size)
           N[i, j] = count of character j following character i
    """
    # Hint: For each word, prepend and append '.' for start/end
    # Then count all (ch1, ch2) pairs
    count_matrix = {}
    N = torch.zeros((27, 27), dtype=torch.int32)
    for w in words:
        ch = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(ch, ch[1:]):
            ix1 = stoi[ch1]
            ix2 = stoi[ch2]
            N[ix1, ix2] += 1

    return N



def visualize_counts(N: torch.Tensor, itos: dict) -> None:
    """Visualize the count matrix as a heatmap."""
    plt.figure(figsize=(16, 16))
    plt.imshow(N, cmap='Blues')
    
    for i in range(N.shape[0]):
        for j in range(N.shape[1]):
            chstr = itos[i] + itos[j]
            plt.text(j, i, chstr, ha='center', va='bottom', color='gray')
            plt.text(j, i, N[i, j].item(), ha='center', va='top', color='gray')
    
    plt.axis('off')
    plt.title('Bigram Counts')
    plt.savefig('bigram_counts.png', dpi=150, bbox_inches='tight')
    plt.show()


# =============================================================================
# PART 3: Convert to probabilities
# =============================================================================

def counts_to_probs(N: torch.Tensor, smoothing: float = 1.0) -> torch.Tensor:
    """
    Convert count matrix to probability matrix.
    
    Args:
        N: Count matrix
        smoothing: Add-k smoothing (default 1.0 for Laplace smoothing)
        
    Returns:
        P: Probability matrix where P[i, j] = P(j | i)
    """
    P = (N + smoothing).float()
    P = P / P.sum(dim=1, keepdim=True)
    return P


# =============================================================================
# PART 4: Generate names from the model
# =============================================================================

def sample_name(P: torch.Tensor, itos: dict, seed: int = None) -> str:
    """
    Sample a name from the bigram model.
    
    Args:
        P: Probability matrix
        itos: Index to character mapping
        seed: Random seed for reproducibility
        
    Returns:
        Generated name as a string
    """
    if seed is not None:
        torch.manual_seed(seed)
    
    # Start at index 0 (start token '.')
    # Sample next character using torch.multinomial(P[ix], ...)
    # Stop when we sample index 0 again (end token)
    g = torch.Generator().manual_seed(seed)
    index = 0
    name = []
    while True:
        p = P[index]
        index = torch.multinomial(p, num_samples=1).item()
        if index == 0:
            break
        name.append(itos[index])
    return ''.join(name)


# =============================================================================
# PART 5: Compute loss (negative log likelihood)
# =============================================================================

def compute_nll(words: list[str], P: torch.Tensor, stoi: dict) -> float:
    """
    Compute the average negative log likelihood of the dataset.
    
    This measures how "surprised" the model is by the data.
    Lower is better.
    
    Args:
        words: List of names
        P: Probability matrix
        stoi: Character to index mapping
        
    Returns:
        Average negative log likelihood
    """

    log_likelihood = 0.0
    num_bigrams = 0
    for w in words:
        chs = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(chs, chs[1:]):
            log_likelihood += torch.log(P[stoi[ch1], stoi[ch2]])
            num_bigrams += 1


    return -log_likelihood / num_bigrams


# =============================================================================
# PART 6 (Optional): Neural network formulation
# =============================================================================

def bigram_neural_net(words: list[str], stoi: dict, itos: dict, 
                       num_epochs: int = 100, lr: float = 50.0):
    """
    Reformulate the bigram model as a neural network.
    
    Instead of counting, we:
    - One-hot encode the input character
    - Multiply by a weight matrix W (27x27)
    - Apply softmax to get probabilities
    - Train with gradient descent on cross-entropy loss
    
    This should converge to the same solution as counting!
    """
    xs = []
    ys = []

    W = torch.randn((27, 27), requires_grad=True)
    for w in words:
        ch = ['.'] + list(w) + ['.']
        for ch1, ch2 in zip(ch, ch[1:]):
            ix1 = stoi[ch1]
            ix2 = stoi[ch2]
            xs.append(ix1)
            ys.append(ix2)

    

    print(f"Dataset size: {len(xs)} bigrams")
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for i in range(len(xs)):
            x = torch.zeros(27)
            x[xs[i]] = 1.0
            #Forward pass
            logits = x @ W
            # probs = logits.softmax(dim=-1)
            counts = logits.exp()
            probs = counts / counts.sum()
            #Loss
            loss = -torch.log(probs[ys[i]])
            epoch_loss += loss.item()
            loss.backward()
            with torch.no_grad():
                W.data -= lr * W.grad
                W.grad = None
        if epoch % 10 == 0:
            print(f"epoch {epoch}/{num_epochs}  loss={epoch_loss/len(xs):.4f}")
    


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    # Load data
    print("Loading dataset...")
    words = load_names()
    print(f"Loaded {len(words)} names")
    print(f"Examples: {words[:5]}")
    
    # Build mappings
    stoi, itos = build_char_mappings(words)
    print(f"Vocabulary size: {len(stoi)}")
    
    # Build count matrix
    N = build_count_matrix(words, stoi)
    print(f"Count matrix shape: {N.shape}")
    
    # Visualize (optional)
    # visualize_counts(N, itos)
    
    # Convert to probabilities
    P = counts_to_probs(N)
    
    # Generate some names
    print("\nGenerated names:")
    for i in range(10):
         name = sample_name(P, itos, seed=42 + i)
         print(f"  {name}")
    
    # Compute loss
    nll = compute_nll(words, P, stoi)
    print(f"\nNegative log likelihood: {nll:.4f}")
    
    # Compare with neural net formulation (optional)
    bigram_neural_net(words, stoi, itos)
    
    #print("TODO: Implement the functions above!")
    #print("Download names.txt from: https://github.com/karpathy/makemore/blob/master/names.txt")

