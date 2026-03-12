"""
micrograd - Tiny Autograd Engine

Following Karpathy's micrograd video.
Video: https://www.youtube.com/watch?v=VMj-3S1tku0

STATUS: ✅ COMPLETED 

This file is a reference/archive of your micrograd implementation.
If you haven't saved your implementation yet, paste it here!

The key concepts you learned:
1. Value class wraps scalars and tracks computation graph
2. Each operation stores its inputs (children) and a backward function
3. backward() traverses the graph in reverse topological order
4. Chain rule: multiply local gradient by upstream gradient

Core operations you implemented:
- add, mul, pow, neg, sub, div
- tanh, relu, exp
- backward propagation

Usage:
    a = Value(2.0)
    b = Value(-3.0)
    c = a * b + a
    c.backward()
    print(a.grad)  # dc/da
"""

# TODO: Paste your micrograd implementation here (or link to your repo)

# Example skeleton:
# 
# class Value:
#     def __init__(self, data, _children=(), _op=''):
#         self.data = data
#         self.grad = 0.0
#         self._backward = lambda: None
#         self._prev = set(_children)
#         self._op = _op
#     
#     def __add__(self, other):
#         ...
#     
#     def __mul__(self, other):
#         ...
#     
#     def backward(self):
#         # Topological sort
#         # Reverse order backward pass
#         ...

print("micrograd completed! ✅")
print("If you haven't saved your implementation, paste it in this file.")
print("Then move on to makemore_bigram.py")

