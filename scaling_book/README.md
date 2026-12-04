# Exercise 4 — Scaling Book Chapter 1 (Rooflines)

Pencil-and-paper solutions for [How To Scale Your Model — Chapter 1: Roofline Analysis](https://jax-ml.github.io/scaling-book/roofline/).

## Links

- Walkthrough: https://youtu.be/v2ZcoJzPZx0
- Solutions PDF: [`chapter01_solutions.pdf`](chapter01_solutions.pdf) (handwritten Apple Notes export)

## Questions covered

1. int8 matmul bytes / OPs / arithmetic intensity / roofline times
2. int8 weights + bf16 activations — batch size to become compute-bound
3. Roofline plot of peak FLOPs/s vs batch size
4. Per-batch weight matrix arithmetic intensity
5. H100 SXM memory roofline / critical batch size
