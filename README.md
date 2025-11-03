# SimpleNN  Tiny Autodiff Engine (Starter Skeleton)

This repository is an **empty shell** for a from-scratch neural network with a
computation graph and reversemode autodiff. It includes files, functions, type
signatures, and comments  **no implementations**.

## Structure
```
simplenn-autodiff-starter/
 pyproject.toml
 src/simplenn/
   __init__.py
   tensor.py
   ops.py
   autograd.py
   nn.py
   losses.py
   optim.py
   data.py
   types.py
 tests/
   test_gradcheck.py
   test_overfit10.py
   test_loss_decreases.py
 examples/
   train_mlp_digits.py
 .github/workflows/ci.yml
```

### Getting started
- Implement `Tensor`, core ops, and `backward()`.
- Make `gradcheck` pass on small graphs.
- Implement `Linear`, `ReLU`, and `SoftmaxCrossEntropy`.
- Run `examples/train_mlp_digits.py`.
