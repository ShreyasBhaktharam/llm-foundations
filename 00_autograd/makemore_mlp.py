"""
makemore Parts 2-4: MLP Language Model

Following Karpathy's "makemore" series.
- Part 2: MLP language model (Bengio et al. 2003)
- Part 3: Activations, gradients, BatchNorm
- Part 4: Becoming a backprop ninja

Videos:
- Part 2: https://www.youtube.com/watch?v=TCH_1BHY58I
- Part 3: https://www.youtube.com/watch?v=P6sfmUTpUmc
- Part 4: https://www.youtube.com/watch?v=q8SA3rM6ckI

YOUR TASKS:
1. Build dataset with context window
2. Implement embedding layer
3. Implement MLP (embed -> hidden -> output)
4. Train with minibatch SGD
5. Add BatchNorm and analyze activations
6. (Part 4) Manual backprop for all operations
"""

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from typing import Tuple

# =============================================================================
# CONFIGURATION
# =============================================================================

BLOCK_SIZE = 3      # Context window size
EMBED_DIM = 10      # Embedding dimension
HIDDEN_DIM = 200    # Hidden layer size
BATCH_SIZE = 32
LEARNING_RATE = 0.1
NUM_EPOCHS = 10000

# =============================================================================
# DATA PREPARATION
# =============================================================================

def load_and_prepare_data(filepath: str = 'names.txt') -> Tuple[dict, dict, list]:
    """Load names and build character mappings."""
    words = open(filepath, 'r').read().splitlines()
    
    chars = sorted(list(set(''.join(words))))
    stoi = {s: i+1 for i, s in enumerate(chars)}
    stoi['.'] = 0
    itos = {i: s for s, i in stoi.items()}
    
    return stoi, itos, words


def build_dataset(words: list, stoi: dict, block_size: int = BLOCK_SIZE) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build training dataset from words.
    
    For each word, create (context, target) pairs using a sliding window.
    
    Example for "emma" with block_size=3:
        Context: [...] -> Target: e
        Context: [..e] -> Target: m
        Context: [.em] -> Target: m
        Context: [emm] -> Target: a
        Context: [mma] -> Target: .
    
    Args:
        words: List of names
        stoi: Character to index mapping
        block_size: Size of context window
        
    Returns:
        X: Context tensor of shape (num_examples, block_size)
        Y: Target tensor of shape (num_examples,)
    """
    # TODO: Implement this
    X, Y = [], []
    for w in words:
        context = [0] * block_size
        for ch in w + '.':
            ix = stoi[ch]
            X.append(context)
            Y.append(ix)
            context = context[1:] + [ix]
    return torch.tensor(X), torch.tensor(Y)


# =============================================================================
# PART 2: MLP MODEL
# =============================================================================

class MLPLanguageModel:
    """
    MLP Language Model following Bengio et al. 2003.
    
    Architecture:
        Input: block_size character indices
        -> Embedding lookup: (block_size, embed_dim)
        -> Flatten: (block_size * embed_dim,)
        -> Linear + Tanh: (hidden_dim,)
        -> Linear: (vocab_size,)
        -> Softmax (implicit in cross_entropy)
    """
    
    def __init__(self, vocab_size: int = 27, block_size: int = BLOCK_SIZE,
                 embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM):
        """Initialize model parameters."""
        self.block_size = block_size
        self.embed_dim = embed_dim
        
        # TODO: Initialize parameters
        self.C = torch.randn((vocab_size, embed_dim))  # embedding table
        self.W1 = torch.randn((block_size * embed_dim, hidden_dim)) * 0.01
        self.b1 = torch.randn(hidden_dim) * 0.01
        self.W2 = torch.randn((hidden_dim, vocab_size)) * 0.01
        self.b2 = torch.randn(vocab_size) * 0.01
        self.bn = BatchNorm1d(hidden_dim)
        
        self.parameters = [self.C, self.W1, self.b1, self.W2, self.b2]
        self.parameters += self.bn.parameters()
        for p in self.parameters:
            p.requires_grad = True
        
    
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            X: Input tensor of shape (batch_size, block_size)
            
        Returns:
            logits: Output tensor of shape (batch_size, vocab_size)
        """
        emb = self.C[X]  # (batch, block_size, embed_dim)
        emb_flat = emb.view(emb.shape[0], -1)  # (batch, block_size * embed_dim)
        h = torch.tanh(self.bn(emb_flat @ self.W1 + self.b1))  # (batch, hidden_dim)
        logits = h @ self.W2 + self.b2  # (batch, vocab_size)
        return logits
    
    def loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy loss."""
        return F.cross_entropy(logits, targets)
    
    def generate(self, itos: dict, max_len: int = 20, seed: int = None) -> str:
        """Generate a name from the model."""
        if seed is not None:
            torch.manual_seed(seed)
        
        # TODO: Implement generation
        # Start with context of all zeros (start tokens)
        # Sample one character at a time
        # Stop at end token or max_len
        context = [0] * self.block_size
        name = []
        while True:
            # tensor = torch.tensor([context])
            logits = self.forward(torch.tensor([context]))
            probs = F.softmax(logits, dim=-1)
            ix = torch.multinomial(probs, num_samples=1).item()
            if ix == 0 or len(name) == max_len:
                break
            context = context[1:] + [ix]
            name.append(itos[ix])

        return ''.join(name)


def train_mlp(model: MLPLanguageModel, X: torch.Tensor, Y: torch.Tensor,
              num_epochs: int = NUM_EPOCHS, batch_size: int = BATCH_SIZE,
              lr: float = LEARNING_RATE):
    """
    Train the MLP model.
    
    Args:
        model: The MLP model
        X: Training inputs
        Y: Training targets
        num_epochs: Number of training iterations
        batch_size: Minibatch size
        lr: Learning rate
    """
    losses = []
    
    for epoch in range(num_epochs):
        # 1. Sample minibatch
        # 2. Forward pass
        # 3. Compute loss
        # 4. Backward pass
        # 5. Update parameters
        # 6. Log loss

        ix = torch.randint(0, X.shape[0], (32,))
        x = X[ix]
        y = Y[ix]
        # emb = model.C[x]
        # emb_flat = emb.view(emb.shape[0], -1)
        # h = torch.tanh(emb_flat @ model.W1 + model.b1)
        # logits = h @ model.W2 + model.b2

        logits = model.forward(x)

        loss = model.loss(logits, y)
        losses.append(loss.item())

        for p in model.parameters:
            p.grad = None
        loss.backward()

        for p in model.parameters:
            p.data -= 0.1 * p.grad
    
    return losses


# =============================================================================
# PART 3: ACTIVATIONS & BATCHNORM
# =============================================================================

def visualize_activations(h: torch.Tensor, title: str = "Activations"):
    """
    Visualize activation distribution.
    
    A healthy activation distribution should be:
    - Not saturated (most values NOT at -1 or 1 for tanh)
    - Not dead (values NOT all near 0)
    - Roughly uniform/gaussian spread
    """
    plt.figure(figsize=(10, 4))
    plt.hist(h.view(-1).tolist(), 50, density=True)
    plt.xlabel('Activation value')
    plt.ylabel('Density')
    plt.title(title)
    plt.savefig('activations.png', dpi=150)
    plt.show()


def visualize_gradients(parameters: list, names: list):
    """
    Visualize gradient distributions for each parameter.
    
    Look for:
    - Vanishing gradients (all near 0)
    - Exploding gradients (very large values)
    - Healthy: reasonable spread
    """
    plt.figure(figsize=(15, 4))
    for i, (p, name) in enumerate(zip(parameters, names)):
        if p.grad is not None:
            plt.subplot(1, len(parameters), i+1)
            plt.hist(p.grad.view(-1).tolist(), 50, density=True)
            plt.title(f'{name}\nmean: {p.grad.mean():.2e}')
            plt.xlabel('Gradient value')
    plt.tight_layout()
    plt.savefig('gradients.png', dpi=150)
    plt.show()


class BatchNorm1d:
    """
    Batch Normalization layer (from scratch).
    
    During training: normalize using batch statistics
    During inference: use running mean/var
    """
    
    def __init__(self, dim: int, eps: float = 1e-5, momentum: float = 0.1):
        self.eps = eps
        self.momentum = momentum
        self.training = True
        
        # Learnable parameters
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        
        # Running statistics (for inference)
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Apply batch normalization."""
        if self.training:
            mean = x.mean(dim=0, keepdim=True)
            var = x.var(dim=0, keepdim=True)
            # Update running stats
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
            # h_norm = (x - mean) / torch.sqrt(var + 1e-5)
            # h_out = self.gamma * h_norm + self.beta
            # Normalize
            x_norm = (x - mean) / torch.sqrt(var + self.eps)

        else:
            # Use running stats
            x_norm = (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)
        return self.gamma * x_norm + self.beta
    
    def parameters(self):
        return [self.gamma, self.beta]


# =============================================================================
# PART 4: MANUAL BACKPROP (BACKPROP NINJA)
# =============================================================================

def manual_backprop_exercise():
    """
    Exercise: Manually compute gradients for the entire forward pass.
    
    This is the "backprop ninja" exercise from Part 4.
    You should compute gradients WITHOUT using loss.backward().
    Then verify by comparing with PyTorch autograd.
    """
    # TODO: This is an advanced exercise
    # 1. Do a forward pass, saving all intermediates
    # 2. Manually compute gradients starting from dloss
    # 3. Compare with PyTorch: torch.allclose(manual_grad, auto_grad)
    pass


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("makemore MLP Language Model")
    print("=" * 60)
    
    # TODO: Uncomment and implement as you progress
    
    # Load data
    stoi, itos, words = load_and_prepare_data()
    print(f"Loaded {len(words)} names")
    
    # Split into train/val
    import random
    random.seed(42)
    random.shuffle(words)
    n1 = int(0.8 * len(words))
    n2 = int(0.9 * len(words))
    train_words = words[:n1]
    val_words = words[n1:n2]
    test_words = words[n2:]
    
    # Build datasets
    X_train, Y_train = build_dataset(train_words, stoi)
    X_val, Y_val = build_dataset(val_words, stoi)
    print(f"Training examples: {X_train.shape[0]}")
    
    # Initialize model
    model = MLPLanguageModel()
    
    # Train
    losses = train_mlp(model, X_train, Y_train)
    
    # Plot loss curve
    # plt.plot(losses)
    # plt.xlabel('Epoch')
    # plt.ylabel('Loss')
    # plt.title('Training Loss')
    # plt.savefig('loss_curve.png')
    # plt.show()
    
    model.bn.training = False
    # Evaluate on validation set
    val_logits = model.forward(X_val)
    val_loss = model.loss(val_logits, Y_val)
    print(f"Validation loss: {val_loss.item():.4f}")
    
    # Generate names
    print("\nGenerated names:")
    for i in range(10):
        name = model.generate(itos, seed=42 + i)
        print(f"  {name}")
    
    # print(model.bn.running_mean[:5])   # should NOT be all zeros
    # print(model.bn.running_var[:5])    # should NOT be all ones

    
    print("\nTODO: Implement the functions above!")
    print("Make sure you have names.txt in this directory.")

