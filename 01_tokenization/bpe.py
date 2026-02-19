"""
Byte-Pair Encoding (BPE) Tokenizer - Implement from Scratch

Reference: "Neural Machine Translation of Rare Words with Subword Units" (Sennrich et al., 2016)

YOUR TASKS:
1. Implement get_pair_counts() - Count frequency of adjacent byte pairs
2. Implement merge_pair() - Merge the most frequent pair into a new token
3. Implement train() - Run the BPE algorithm for N merges
4. Implement encode() - Tokenize text using learned merges
5. Implement decode() - Convert token IDs back to text

HINTS:
- Start with characters as your base vocabulary
- Each merge creates a new token (e.g., 'th' from 't' + 'h')
- Store merges in order - you'll need them for encoding new text
"""

from typing import Dict, List, Tuple
from collections import defaultdict


class BPETokenizer:
    def __init__(self):
        self.vocab: Dict[int, bytes] = {}  # token_id -> bytes
        self.merges: List[Tuple[bytes, bytes]] = []  # ordered list of merge rules
        
    def get_pair_counts(self, token_sequences: List[List[bytes]]) -> Dict[Tuple[bytes, bytes], int]:
        """
        Count the frequency of adjacent byte pairs across all sequences.
        
        Args:
            token_sequences: List of sequences, where each sequence is a list of byte tokens
            
        Returns:
            Dictionary mapping (byte1, byte2) pairs to their frequency count
            
        Example:
            Input: [[b'l', b'o', b'w'], [b'l', b'o', b'w', b'e', b'r']]
            Output: {(b'l', b'o'): 2, (b'o', b'w'): 2, (b'w', b'e'): 1, (b'e', b'r'): 1}
        """
        # TODO: Implement this
        raise NotImplementedError("Your turn! Count adjacent pairs.")
    
    def merge_pair(
        self, 
        token_sequences: List[List[bytes]], 
        pair: Tuple[bytes, bytes]
    ) -> List[List[bytes]]:
        """
        Merge all occurrences of a byte pair into a single new token.
        
        Args:
            token_sequences: Current tokenized sequences
            pair: The (byte1, byte2) pair to merge
            
        Returns:
            New token sequences with the pair merged
            
        Example:
            Input: [[b'l', b'o', b'w']], pair=(b'l', b'o')
            Output: [[b'lo', b'w']]
        """
        # TODO: Implement this
        raise NotImplementedError("Your turn! Merge the pair into a new token.")
    
    def train(self, text: str, num_merges: int) -> None:
        """
        Train the BPE tokenizer on the given text.
        
        Algorithm:
        1. Start with character-level tokenization
        2. Repeat num_merges times:
           a. Count all adjacent pairs
           b. Find the most frequent pair
           c. Merge that pair everywhere
           d. Add to merges list and vocab
        
        Args:
            text: Training text corpus
            num_merges: Number of merge operations to perform
        """
        # TODO: Implement this
        raise NotImplementedError("Your turn! Implement the BPE training loop.")
    
    def encode(self, text: str) -> List[int]:
        """
        Encode text into token IDs using the learned BPE merges.
        
        Algorithm:
        1. Convert text to bytes
        2. Apply merges in the order they were learned
        3. Map resulting tokens to IDs
        
        Args:
            text: Text to encode
            
        Returns:
            List of token IDs
        """
        # TODO: Implement this
        raise NotImplementedError("Your turn! Apply merges to encode text.")
    
    def decode(self, token_ids: List[int]) -> str:
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: List of token IDs
            
        Returns:
            Decoded text string
        """
        # TODO: Implement this
        raise NotImplementedError("Your turn! Convert IDs back to text.")
    
    def save_vocab(self, path: str) -> None:
        """Save vocabulary and merges to a file."""
        # TODO: Implement this (optional, do after core functions work)
        pass
    
    def load_vocab(self, path: str) -> None:
        """Load vocabulary and merges from a file."""
        # TODO: Implement this (optional, do after core functions work)
        pass


# =============================================================================
# TEST YOUR IMPLEMENTATION
# =============================================================================

if __name__ == "__main__":
    # Simple test corpus
    corpus = """
    low lower lowest
    new newer newest
    show shower shown
    """
    
    tokenizer = BPETokenizer()
    
    # Train with a small number of merges
    print("Training BPE tokenizer...")
    tokenizer.train(corpus, num_merges=10)
    
    # Test encoding
    test_text = "lower"
    print(f"\nEncoding '{test_text}':")
    tokens = tokenizer.encode(test_text)
    print(f"Token IDs: {tokens}")
    
    # Test decoding
    decoded = tokenizer.decode(tokens)
    print(f"Decoded: '{decoded}'")
    
    # Verify round-trip
    assert decoded == test_text, "Round-trip failed!"
    print("\n✓ Round-trip successful!")
    
    # Print learned vocabulary
    print(f"\nLearned {len(tokenizer.merges)} merges:")
    for i, merge in enumerate(tokenizer.merges[:5]):
        print(f"  {i+1}. {merge[0]} + {merge[1]} -> {merge[0] + merge[1]}")

