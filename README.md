# CUDA kernels

GPU kernels in CUDA C++, each built step by step and measured after every change:
what was slow, why, and what fixed it.

I'm an AI student at SRH University Heidelberg with an electrical and computer engineering
background, learning what happens below PyTorch. Kernels run on a Tesla T4 (Google Colab)
and an RTX A6000 (university GPU server).

| # | Kernel | Result | GPU |
|---|---|---|---|
| 01 | [Vector add](01-vector-add/) | 95 ms → 0.046 ms (~2,000×), ~85% of peak bandwidth | T4 |
| 02 | [Grayscale filter](02-grayscale/) | CPU 1.25 ms → GPU 0.017 ms (~70×), first 2D kernel | T4 |

**Next:** blur filter (shared memory), then matrix multiplication optimized
step by step towards cuBLAS.
