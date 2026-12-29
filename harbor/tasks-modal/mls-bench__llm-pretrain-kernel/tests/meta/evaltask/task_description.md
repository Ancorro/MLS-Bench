# LLM Pretraining: Custom GPU Kernel Optimization

## Research Question

Write a custom GPU kernel (Triton or CUDA via PyTorch) to implement a
fused MLP operation for GPT-2 pretraining. Your kernel should fuse
multiple operations to reduce memory bandwidth and improve throughput
while maintaining or improving model quality.

## What You Can Modify
You may also set the scalar training options `learning_rate`, `weight_decay`, `warmup_iters`, `min_lr`, and `grad_clip` in the editable `CONFIG_OVERRIDES` dictionary.


The `fused_mlp_forward` function in `custom_pretrain.py`:

- The MLP activation function (default: GELU via separate PyTorch ops)
- Kernel fusion strategy (fuse linear + activation, save intermediate
  values)
- Memory optimization (avoid materializing intermediate tensors)
- Custom autograd Functions for efficient backward pass

The function signature `fused_mlp_forward(x, w_fc, w_proj)` must be
preserved.

- `x`: input tensor `(B*T, n_embd)`
- `w_fc`: first linear weight `(4*n_embd, n_embd)`
- `w_proj`: second linear weight `(n_embd, 4*n_embd)`
- Returns: output tensor `(B*T, n_embd)`

The MLP class calls this function and handles dropout separately.

## Evaluation

- The score combines validation loss and WikiText-2 and LAMBADA perplexity
  (lower is better) with downstream accuracy (higher is better). The verifier
  reports kernel speed separately until all three reference kernels have valid
  timing measurements with a nonzero spread. After calibration, the pretraining
  score weights validation loss twice and each perplexity and kernel speed
  once. Downstream accuracy remains required.
- Throughput is `mlp_speedup`, measured after training by a fixed
  benchmark: the forward+backward time of the unfused PyTorch GELU MLP
  (the unmodified `fused_mlp_forward`) divided by that of your
  `fused_mlp_forward`, both under `torch.compile` and bf16 autocast at the
  default shape (32,768 tokens, width 1024) on the same GPU (higher is better; > 1 means faster than
  the unfused reference)
- Model: GPT-2 Medium (24L/16H/1024D, ~355M params)
- Dataset: Nemotron-ClimbMix (GPT-2 tokenizer), ~7.1B tokens (D=20N
  Chinchilla-optimal)
- **Training**: Steps 0 through 13,535 inclusive (13,536 optimizer steps). The default uses 4 H100 GPUs with 32 sequences per GPU per micro-batch (`GRAD_ACCUM=16`). The H200 profile uses 2 GPUs with 64 sequences each (`GRAD_ACCUM=8`). The loop divides `GRAD_ACCUM` by the GPU count, giving 4 micro-batches per GPU and 512 sequences per update in either profile.
