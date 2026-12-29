# MLS-Bench: cv-diffusion-prediction

# Diffusion Prediction Parameterization

## Objective

Design a prediction parameterization for unconditional CIFAR-10 diffusion that
improves FID under a fixed UNet backbone, training procedure, and DDIM sampler.

## Background

In DDPM training (Ho et al., 2020, arXiv:2006.11239), the model is shown a
noisy sample

```
x_t = sqrt(alpha_t) * x_0 + sqrt(1 - alpha_t) * epsilon
```

and trained to predict a chosen target. Three standard parameterizations:

1. **Epsilon prediction** (Ho et al., 2020, arXiv:2006.11239) — predict the
   noise `epsilon`. Standard DDPM choice.
2. **`x_0` prediction** — directly predict the clean image `x_0`.
3. **`v` prediction** (Salimans & Ho, ICLR 2022, arXiv:2202.00512,
   "Progressive Distillation for Fast Sampling of Diffusion Models") —
   predict the velocity `v = sqrt(alpha_t) * epsilon - sqrt(1 - alpha_t) * x_0`.

The three are mathematically interchangeable (any one can be converted to the
others), but they give different loss landscapes, signal scaling across
timesteps, and gradient magnitudes, leading to different FID under a finite
training budget.

## Implementation Contract

You are given `custom_train.py`, a self-contained training script that trains
a UNet (`google/ddpm-cifar10-32` style architecture) on CIFAR-10. The
editable region contains two coupled functions:

1. `compute_training_target(x_0, noise, timesteps, schedule)` — defines what
   the model should predict during training.
2. `predict_x0(model_output, x_t, timesteps, schedule)` — recovers the
   predicted clean image from the model's output. Used during DDIM sampling.

These two functions must be **consistent**: the sampling procedure must
correctly invert the training parameterization.

The `schedule` dict provides precomputed noise-schedule tensors:

- `alphas_cumprod` — cumulative product of `(1 - beta)`.
- `sqrt_alpha` — `sqrt(alphas_cumprod)`.
- `sqrt_one_minus_alpha` — `sqrt(1 - alphas_cumprod)`.

## Fixed Pipeline

The training and evaluation pipeline (data, model, optimizer, schedule, sampler, and metric) is fixed by the harness and not editable. Inference uses DDIM (Song et al., 2020, arXiv:2010.02502). The contribution should be a transferable target parameterization, not a change to architecture, dataset, optimizer, noise schedule, sampling procedure, or metric computation.

## Baselines

| Baseline  | Description |
|-----------|-------------|
| `epsilon` | Predict `epsilon` (Ho et al., 2020, arXiv:2006.11239). DDPM default. |
| `x0pred`  | Predict the clean image `x_0` directly. |
| `vpred`   | Predict the velocity `v = sqrt(alpha) * epsilon - sqrt(1 - alpha) * x_0` (Salimans & Ho, ICLR 2022, arXiv:2202.00512). |

## Your Workspace

You are working inside `/workspace`. The package source tree
`/workspace/diffusers-main/` is the research scaffold for this task.

## Files You May Edit

You may **only** modify these files, and **only within the listed line ranges
(inclusive, 1-indexed)**. Edits that change code outside these ranges — or creating new files, or
deleting whole files — will cause your submission to be invalid.

The line numbers mark an editable **region**, not a fixed line-count budget: you
may add or remove lines inside it. Only code outside the editable ranges must
stay unchanged.

- `diffusers-main/custom_train.py`
- editable lines **83–118**




## Readable Context


### `diffusers-main/custom_train.py`  [EDITABLE — lines 83–118 only]

```python
     1: """Unconditional DDPM Training on CIFAR-10 with configurable prediction target.
     2: 
     3: Uses diffusers UNet2DModel (google/ddpm-cifar10-32 architecture).
     4: Only the prediction parameterization (training target + x0 recovery) is editable.
     5: """
     6: 
     7: import copy
     8: import math
     9: import os
    10: import sys
    11: import time
    12: from datetime import timedelta
    13: 
    14: import numpy as np
    15: import torch
    16: import torch.distributed as dist
    17: import torch.nn.functional as F
    18: from PIL import Image
    19: from torch.nn.parallel import DistributedDataParallel as DDP
    20: from torchvision import datasets, transforms
    21: 
    22: # Use diffusers from the external package
    23: sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
    24: from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel
    25: 
    26: 
    27: # ============================================================================
    28: # Model: UNet2DModel (google/ddpm-cifar10-32 architecture)
    29: # ============================================================================
    30: 
    31: UNET_CONFIG = dict(
    32:     sample_size=32,
    33:     in_channels=3,
    34:     out_channels=3,
    35:     block_out_channels=(128, 256, 256, 256),
    36:     down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D", "DownBlock2D"),
    37:     up_block_types=("UpBlock2D", "UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
    38:     layers_per_block=2,
    39:     norm_num_groups=32,
    40:     norm_eps=1e-6,
    41:     act_fn="silu",
    42:     time_embedding_type="positional",
    43:     flip_sin_to_cos=False,
    44:     freq_shift=1,
    45:     downsample_padding=0,
    46: )
    47: 
    48: 
    49: def build_model(device):
    50:     """Build UNet2DModel with optional env var overrides for scaling."""
    51:     config = dict(UNET_CONFIG)
    52:     if os.environ.get('BLOCK_OUT_CHANNELS'):
    53:         config['block_out_channels'] = tuple(
    54:             int(x) for x in os.environ['BLOCK_OUT_CHANNELS'].split(','))
    55:     if os.environ.get('LAYERS_PER_BLOCK'):
    56:         config['layers_per_block'] = int(os.environ['LAYERS_PER_BLOCK'])
    57:     return UNet2DModel(**config).to(device)
    58: 
    59: 
    60: # ============================================================================
    61: # Noise schedule helpers (precomputed from DDPMScheduler)
    62: # ============================================================================
    63: 
    64: def get_schedule_tensors(noise_scheduler, device):
    65:     """Extract alpha/sigma tensors from DDPMScheduler for use in editable region.
    66: 
    67:     Returns dict with:
    68:         alphas_cumprod:    [T] cumulative product of (1 - beta)
    69:         sqrt_alpha:        [T] sqrt(alphas_cumprod)
    70:         sqrt_one_minus_alpha: [T] sqrt(1 - alphas_cumprod)
    71:     """
    72:     acp = noise_scheduler.alphas_cumprod.to(device)
    73:     return {
    74:         "alphas_cumprod": acp,
    75:         "sqrt_alpha": acp.sqrt(),
    76:         "sqrt_one_minus_alpha": (1.0 - acp).sqrt(),
    77:     }
    78: 
    79: 
    80: # ============================================================================
    81: # Prediction parameterization (EDITABLE REGION)
    82: # ============================================================================
    83: def compute_training_target(x_0, noise, timesteps, schedule):
    84:     """Compute the training target given clean images and noise.
    85:
    86:     TODO: Implement your prediction parameterization here.
    87:
    88:     The model will be trained to predict this target via MSE loss.
    89:     Must be consistent with predict_x0() below.
    90:
    91:     Args:
    92:         x_0:       [B, C, H, W] clean images
    93:         noise:     [B, C, H, W] sampled Gaussian noise
    94:         timesteps: [B] integer timesteps (0 to T-1)
    95:         schedule:  dict with keys 'alphas_cumprod', 'sqrt_alpha',
    96:                    'sqrt_one_minus_alpha', each [T] tensors
    97:
    98:     Returns: [B, C, H, W] target tensor
    99:     """
   100:     raise NotImplementedError("Implement compute_training_target")
   101:
   102: 
   103: def predict_x0(model_output, x_t, timesteps, schedule):
   104:     """Recover predicted x_0 from the model's output.
   105:
   106:     TODO: Must be consistent with compute_training_target() above.
   107:
   108:     Used during DDIM sampling to convert model prediction back to x_0.
   109:
   110:     Args:
   111:         model_output: [B, C, H, W] model prediction
   112:         x_t:          [B, C, H, W] noisy sample
   113:         timesteps:    [B] integer timesteps
   114:         schedule:     dict (same as compute_training_target)
   115:
   116:     Returns: [B, C, H, W] predicted clean image
   117:     """
   118:     raise NotImplementedError("Implement predict_x0")
   119:
   120: 
   121: # ============================================================================
   122: # Sampling — uses diffusers DDIMScheduler with predict_x0 bridge
   123: # ============================================================================
   124:
   125: @torch.no_grad()
   126: def sample_images(model, schedule, num_samples, device, num_steps=1000,
   127:                   sample_steps=50, img_size=32, channels=3):
   128:     """Generate images via DDIM sampling (diffusers).
   129:
   130:     Uses predict_x0() to convert model output to x_0, then feeds it to
   131:     DDIMScheduler with prediction_type='sample' for the actual DDIM step.
   132:     """
   133:     model.eval()
   134:     scheduler = DDIMScheduler(
   135:         num_train_timesteps=num_steps,
   136:         beta_schedule="linear",
   137:         beta_start=0.0001,
   138:         beta_end=0.02,
   139:         clip_sample=True,
   140:         set_alpha_to_one=False,
   141:         prediction_type="sample",
   142:     )
   143:     scheduler.set_timesteps(sample_steps)
   144:
   145:     x = torch.randn(num_samples, channels, img_size, img_size, device=device)
   146:
   147:     for t in scheduler.timesteps:
   148:         t_batch = t.expand(num_samples).to(device)
   149:
   150:         with torch.amp.autocast(device_type='cuda'):
   151:             pred = model(x, t_batch).sample
   152:         # Convert model output to x_0 via editable predict_x0
   153:         pred_x0 = predict_x0(pred, x, t_batch, schedule)
   154:         # DDIMScheduler treats prediction_type="sample" as direct x_0 input
   155:         x = scheduler.step(pred_x0, t, x).prev_sample
   156:
   157:     model.train()
   158:     return x.clamp(-1, 1)
   159:
   160: 
   161: # ============================================================================
   162: # FID computation (using clean-fid)
   163: # ============================================================================
   164:
   165: def compute_fid(model, schedule, device, num_samples=2048, num_steps=1000,
   166:                 sample_steps=50, img_size=32, batch_size=128,
   167:                 rank=0, world_size=1):
   168:     """Compute FID against CIFAR-10 train set using clean-fid.
   169:
   170:     Supports distributed sampling: each rank generates its share of samples,
   171:     then rank 0 computes FID on all samples. Returns FID on rank 0, None on others.
   172:     """
   173:     import shutil
   174:     import tempfile
   175:
   176:     from cleanfid import fid as cleanfid
   177:     import cleanfid.features as _feat
   178:
   179:     # Use a shared directory so all ranks write to the same place
   180:     gen_dir = os.path.join(os.environ.get('OUTPUT_DIR', '/tmp/output'), '_fid_tmp')
   181:     if rank == 0:
   182:         if os.path.exists(gen_dir):
   183:             shutil.rmtree(gen_dir)
   184:         os.makedirs(gen_dir)
   185:     if world_size > 1:
   186:         dist.barrier()
   187:
   188:     # Each rank generates its portion
   189:     per_rank = (num_samples + world_size - 1) // world_size
   190:     my_start = rank * per_rank
   191:     my_count = min(per_rank, num_samples - my_start)
   192:
   193:     model.eval()
   194:     generated = 0
   195:     idx = my_start
   196:     while generated < my_count:
   197:         bs = min(batch_size, my_count - generated)
   198:         imgs = sample_images(model, schedule, bs, device, num_steps,
   199:                              sample_steps, img_size)
   200:         imgs_uint8 = ((imgs * 0.5 + 0.5) * 255).clamp(0, 255).byte().cpu()
   201:         for j in range(bs):
   202:             img_np = imgs_uint8[j].permute(1, 2, 0).numpy()
   203:             Image.fromarray(img_np).save(os.path.join(gen_dir, f'{idx:05d}.png'))
   204:             idx += 1
   205:         generated += bs
   206:
   207:     # Wait for all ranks to finish sampling
   208:     if world_size > 1:
   209:         dist.barrier()
   210:
   211:     score = None
   212:     if rank == 0:
   213:         cache_dir = "/data/cleanfid"
   214:         os.makedirs(cache_dir, exist_ok=True)
   215:
   216:         inception_path = os.path.join(cache_dir, "inception-2015-12-05.pt")
   217:         stats_path = os.path.join(cache_dir, "cifar10_clean_train_32.npz")
   218:
   219:         missing = [p for p in (inception_path, stats_path) if not os.path.exists(p)]
   220:         if missing:
   221:             raise FileNotFoundError(
   222:                 "Missing clean-fid cache files prepared by `mlsbench data diffusers-main`: "
   223:                 + ", ".join(missing)
   224:             )
   225:
   226:         _orig_build = _feat.build_feature_extractor
   227:         def _patched_build(mode, device=device, use_dataparallel=True):
   228:             from cleanfid.inception_torchscript import InceptionV3W
   229:             m = InceptionV3W(cache_dir, download=False,
   230:                              resize_inside=(mode == "legacy_tensorflow")).to(device)
   231:             m.eval()
   232:             if use_dataparallel:
   233:                 m = torch.nn.DataParallel(m)
   234:             return lambda x: m(x)
   235:         _feat.build_feature_extractor = _patched_build
   236:
   237:         _orig_ref = _feat.get_reference_statistics
   238:         def _patched_ref(name, res, mode="clean", model_name="inception_v3",
   239:                          seed=0, split="train", metric="FID"):
   240:             fpath = os.path.join(cache_dir, f"{name}_{mode}_{split}_{res}.npz".lower())
   241:             stats = np.load(fpath)
   242:             return stats["mu"], stats["sigma"]
   243:         _feat.get_reference_statistics = _patched_ref
   244:         import cleanfid.fid as _fid_mod
   245:         _fid_mod.get_reference_statistics = _patched_ref
   246:         _orig_fid_build = _fid_mod.build_feature_extractor
   247:         _fid_mod.build_feature_extractor = _patched_build
   248:
   249:         score = cleanfid.compute_fid(
   250:             gen_dir, dataset_name="cifar10", dataset_res=32,
   251:             dataset_split="train", device=device, batch_size=batch_size, verbose=False,
   252:         )
   253:
   254:         _feat.build_feature_extractor = _orig_build
   255:         _feat.get_reference_statistics = _orig_ref
   256:         _fid_mod.get_reference_statistics = _orig_ref
   257:         _fid_mod.build_feature_extractor = _orig_fid_build
   258: 
   259:         shutil.rmtree(gen_dir)
   260:
   261:     # Wait for rank 0 to finish FID computation
   262:     if world_size > 1:
   263:         dist.barrier()
   264:
   265:     model.train()
   266:     return score
   267:
   268:
   269: def save_sample_images(model, schedule, device, output_dir, step, num_images=16,
   270:                        num_steps=1000, sample_steps=50, tag=""):
   271:     """Save a grid of sample images for visual inspection."""
   272:     imgs = sample_images(model, schedule, num_images, device, num_steps, sample_steps)
   273:     imgs = ((imgs * 0.5 + 0.5) * 255).clamp(0, 255).byte().cpu()
   274:
   275:     nrow = int(math.sqrt(num_images))
   276:     grid_h = nrow * 32
   277:     grid_w = nrow * 32
   278:     grid = Image.new('RGB', (grid_w, grid_h))
   279:     for i in range(num_images):
   280:         img_np = imgs[i].permute(1, 2, 0).numpy()
   281:         img = Image.fromarray(img_np)
   282:         row, col = divmod(i, nrow)
   283:         grid.paste(img, (col * 32, row * 32))
   284:
   285:     suffix = f"_{tag}" if tag else ""
   286:     path = os.path.join(output_dir, f'samples_step{step}{suffix}.png')
   287:     grid.save(path)
   288:     print(f"Saved sample images to {path}", flush=True)
   289:
   290:
   291: # ============================================================================
   292: # Training Script
   293: # ============================================================================
   294:
   295: if __name__ == '__main__':
   296:     seed = int(os.environ.get('SEED', 42))
   297:     data_dir = os.environ.get('DATA_DIR', '/data/cifar10')
   298:     output_dir = os.environ.get('OUTPUT_DIR', '/tmp/output')
   299:     max_steps = int(os.environ.get('MAX_STEPS', 10000))
   300:     eval_interval = int(os.environ.get('EVAL_INTERVAL', 10000))
   301:     batch_size = int(os.environ.get('BATCH_SIZE', 128))
   302:     lr = float(os.environ.get('LR', 2e-4))
   303:     num_fid_samples = int(os.environ.get('NUM_FID_SAMPLES', 2048))
   304:     diffusion_steps = int(os.environ.get('DIFFUSION_STEPS', 1000))
   305:     sample_steps = int(os.environ.get('SAMPLE_STEPS', 50))
   306:     ema_rate = float(os.environ.get('EMA_RATE', 0.9999))
   307:
   308:     # ── DDP setup ──────────────────────────────────────────────────────────
   309:     use_ddp = 'RANK' in os.environ
   310:     if use_ddp:
   311:         dist.init_process_group(backend='nccl', timeout=timedelta(hours=2))
   312:         local_rank = int(os.environ['LOCAL_RANK'])
   313:         rank = int(os.environ['RANK'])
   314:         world_size = int(os.environ['WORLD_SIZE'])
   315:         device = torch.device(f'cuda:{local_rank}')
   316:         torch.cuda.set_device(device)
   317:         is_main = (rank == 0)
   318:     else:
   319:         device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   320:         rank = 0
   321:         world_size = 1
   322:         is_main = True
   323:
   324:     torch.manual_seed(seed + rank)
   325:     os.makedirs(output_dir, exist_ok=True)
   326:
   327:     # ── Data ────────────────────────────────────────────────────────────────
   328:     transform = transforms.Compose([
   329:         transforms.RandomHorizontalFlip(),
   330:         transforms.ToTensor(),
   331:         transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
   332:     ])
   333:     dataset = datasets.CIFAR10(data_dir, train=True, transform=transform, download=False)
   334:     if use_ddp:
   335:         sampler = torch.utils.data.DistributedSampler(
   336:             dataset, num_replicas=world_size, rank=rank, shuffle=True)
   337:         loader = torch.utils.data.DataLoader(
   338:             dataset, batch_size=batch_size, sampler=sampler,
   339:             num_workers=4, pin_memory=True, drop_last=True,
   340:         )
   341:     else:
   342:         loader = torch.utils.data.DataLoader(
   343:             dataset, batch_size=batch_size, shuffle=True,
   344:             num_workers=4, pin_memory=True, drop_last=True,
   345:         )
   346:     data_iter = iter(loader)
   347:
   348:     # ── Noise scheduler (diffusers) ────────────────────────────────────────
   349:     noise_scheduler = DDPMScheduler(
   350:         num_train_timesteps=diffusion_steps,
   351:         beta_schedule="linear",
   352:         beta_start=0.0001,
   353:         beta_end=0.02,
   354:         clip_sample=True,
   355:         variance_type="fixed_large",
   356:     )
   357:     schedule = get_schedule_tensors(noise_scheduler, device)
   358:
   359:     # ── Model ───────────────────────────────────────────────────────────────
   360:     net = build_model(device)
   361:
   362:     ema_net = copy.deepcopy(net)
   363:     ema_net.requires_grad_(False)
   364:
   365:     if use_ddp:
   366:         net = DDP(net, device_ids=[local_rank])
   367:     net_raw = net.module if use_ddp else net
   368:
   369:     optimizer = torch.optim.AdamW(net.parameters(), lr=lr, betas=(0.95, 0.999), weight_decay=1e-6, eps=1e-8)
   370:     scaler = torch.amp.GradScaler()
   371:
   372:     num_params = sum(p.numel() for p in net_raw.parameters())
   373:     if is_main:
   374:         print(f"Model parameters: {num_params/1e6:.1f}M | GPUs: {world_size}", flush=True)
   375:
   376:     # ── Training loop ────────────────────────────────────────────────────────
   377:     best_fid = float('inf')
   378:     t0 = time.time()
   379:     epoch = 0
   380:
   381:     for step in range(1, max_steps + 1):
   382:         try:
   383:             x, _ = next(data_iter)
   384:         except StopIteration:
   385:             epoch += 1
   386:             if use_ddp:
   387:                 sampler.set_epoch(epoch)
   388:             data_iter = iter(loader)
   389:             x, _ = next(data_iter)
   390:
   391:         x = x.to(device)
   392:         B = x.shape[0]
   393:
   394:         # Sample random timesteps and add noise
   395:         t = torch.randint(0, diffusion_steps, (B,), device=device).long()
   396:         noise = torch.randn_like(x)
   397:         x_t = noise_scheduler.add_noise(x, noise, t)
   398:
   399:         # Compute target using editable parameterization
   400:         target = compute_training_target(x, noise, t, schedule)
   401:
   402:         # Forward pass
   403:         with torch.amp.autocast(device_type='cuda'):
   404:             pred = net(x_t, t).sample
   405:             loss = F.mse_loss(pred, target)
   406:
   407:         optimizer.zero_grad()
   408:         scaler.scale(loss).backward()
   409:         scaler.unscale_(optimizer)
   410:         torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
   411:         scaler.step(optimizer)
   412:         scaler.update()
   413:
   414:         # Update EMA
   415:         with torch.no_grad():
   416:             for p_ema, p in zip(ema_net.parameters(), net_raw.parameters()):
   417:                 p_ema.mul_(ema_rate).add_(p, alpha=1 - ema_rate)
   418:
   419:         if is_main and step % 200 == 0:
   420:             dt_elapsed = time.time() - t0
   421:             print(f"step {step}/{max_steps} | loss {loss.item():.4f} | {dt_elapsed:.1f}s",
   422:                   flush=True)
   423:             t0 = time.time()
   424:
   425:         if step % eval_interval == 0 or step == max_steps:
   426:             if is_main:
   427:                 print(f"Eval at step {step}...", flush=True)
   428:                 save_sample_images(net_raw, schedule, device, output_dir, step,
   429:                                    num_steps=diffusion_steps, sample_steps=sample_steps,
   430:                                    tag="net")
   431:                 save_sample_images(ema_net, schedule, device, output_dir, step,
   432:                                    num_steps=diffusion_steps, sample_steps=sample_steps,
   433:                                    tag="ema")
   434:             eval_model = ema_net if step >= 20000 else net_raw
   435:             fid = compute_fid(eval_model, schedule, device,
   436:                               num_samples=num_fid_samples,
   437:                               num_steps=diffusion_steps,
   438:                               sample_steps=sample_steps,
   439:                               rank=rank, world_size=world_size)
   440:             if is_main:
   441:                 print(f"TRAIN_METRICS: step={step}, loss={loss.item():.4f}, fid={fid:.2f}",
   442:                       flush=True)
   443:                 if fid < best_fid:
   444:                     best_fid = fid
   445:
   446:     # ── Save & final eval ────────────────────────────────────────────────────
   447:     if is_main:
   448:         print(f"Saving checkpoint to {output_dir}/checkpoint.pth", flush=True)
   449:         torch.save({
   450:             'step': max_steps,
   451:             'model_state_dict': net_raw.state_dict(),
   452:             'ema_model_state_dict': ema_net.state_dict(),
   453:             'optimizer_state_dict': optimizer.state_dict(),
   454:             'best_fid': best_fid,
   455:         }, os.path.join(output_dir, 'checkpoint.pth'))
   456:
   457:         save_sample_images(net_raw, schedule, device, output_dir, max_steps,
   458:                            num_steps=diffusion_steps, sample_steps=sample_steps,
   459:                            tag="net_final")
   460:         save_sample_images(ema_net, schedule, device, output_dir, max_steps,
   461:                            num_steps=diffusion_steps, sample_steps=sample_steps,
   462:                            tag="ema_final")
   463:
   464:     eval_model = ema_net if max_steps >= 20000 else net_raw
   465:     fid = compute_fid(eval_model, schedule, device,
   466:                       num_samples=num_fid_samples,
   467:                       num_steps=diffusion_steps,
   468:                       sample_steps=sample_steps,
   469:                       rank=rank, world_size=world_size)
   470:     if is_main:
   471:         print(f"TEST_METRICS: fid={fid:.2f}, best_fid={best_fid:.2f}", flush=True)
   472:
   473:     if use_ddp:
   474:         dist.destroy_process_group()
```

## Reference Baselines

The following are **read-only** reference implementations. Each shows what
the editable region of a strong baseline looks like, with a few lines of
surrounding context for orientation. Study them, but write your own
algorithm — repeating a baseline verbatim will be detected and scored as
a baseline reproduction.


### `epsilon` baseline — editable region  [READ-ONLY — reference implementation]

In `diffusers-main/custom_train.py`:

```python
Lines 83–94:
    80: # ============================================================================
    81: # Prediction parameterization (EDITABLE REGION)
    82: # ============================================================================
    83: def compute_training_target(x_0, noise, timesteps, schedule):
    84:     # Epsilon prediction: model learns to predict the added noise
    85:     return noise
    86: 
    87: 
    88: def predict_x0(model_output, x_t, timesteps, schedule):
    89:     # Recover x_0 from epsilon prediction:
    90:     # x_t = sqrt(alpha) * x_0 + sqrt(1-alpha) * eps
    91:     # => x_0 = (x_t - sqrt(1-alpha) * eps) / sqrt(alpha)
    92:     sqrt_alpha = schedule["sqrt_alpha"][timesteps].view(-1, 1, 1, 1)
    93:     sqrt_one_minus_alpha = schedule["sqrt_one_minus_alpha"][timesteps].view(-1, 1, 1, 1)
    94:     return (x_t - sqrt_one_minus_alpha * model_output) / sqrt_alpha.clamp(min=1e-8)
    95:     raise NotImplementedError("Implement predict_x0")
    96: 
    97: 
```

### `vpred` baseline — editable region  [READ-ONLY — reference implementation]

In `diffusers-main/custom_train.py`:

```python
Lines 83–97:
    80: # ============================================================================
    81: # Prediction parameterization (EDITABLE REGION)
    82: # ============================================================================
    83: def compute_training_target(x_0, noise, timesteps, schedule):
    84:     # V-prediction: v = sqrt(alpha) * noise - sqrt(1-alpha) * x_0
    85:     sqrt_alpha = schedule["sqrt_alpha"][timesteps].view(-1, 1, 1, 1)
    86:     sqrt_one_minus_alpha = schedule["sqrt_one_minus_alpha"][timesteps].view(-1, 1, 1, 1)
    87:     return sqrt_alpha * noise - sqrt_one_minus_alpha * x_0
    88: 
    89: 
    90: def predict_x0(model_output, x_t, timesteps, schedule):
    91:     # Recover x_0 from v-prediction:
    92:     # v = sqrt(alpha) * eps - sqrt(1-alpha) * x_0
    93:     # x_t = sqrt(alpha) * x_0 + sqrt(1-alpha) * eps
    94:     # => x_0 = sqrt(alpha) * x_t - sqrt(1-alpha) * v
    95:     sqrt_alpha = schedule["sqrt_alpha"][timesteps].view(-1, 1, 1, 1)
    96:     sqrt_one_minus_alpha = schedule["sqrt_one_minus_alpha"][timesteps].view(-1, 1, 1, 1)
    97:     return sqrt_alpha * x_t - sqrt_one_minus_alpha * model_output
    98:     raise NotImplementedError("Implement predict_x0")
    99: 
   100: 
```

### `x0pred` baseline — editable region  [READ-ONLY — reference implementation]

In `diffusers-main/custom_train.py`:

```python
Lines 83–90:
    80: # ============================================================================
    81: # Prediction parameterization (EDITABLE REGION)
    82: # ============================================================================
    83: def compute_training_target(x_0, noise, timesteps, schedule):
    84:     # X0-prediction: model directly predicts the clean image
    85:     return x_0
    86: 
    87: 
    88: def predict_x0(model_output, x_t, timesteps, schedule):
    89:     # Model output IS x_0, no conversion needed
    90:     return model_output
    91:     raise NotImplementedError("Implement predict_x0")
    92: 
    93: 
```


## Tips

- Keep the function/class signatures of the editable regions identical;
  evaluation imports them by name.
- Determinism matters: seeds are fixed; don't introduce hidden randomness.
- The baseline implementations above are deliberately strong. Aim for an
  *algorithmic* improvement — many hyperparameters are locked outside the
  editable surface anyway.
- Do not look up this task, the benchmark it belongs to, or its code
  repository online, and do not use ready-made solutions to this task.

## Time Budget

You have **5 hours** of wall-clock time before submission, covering
everything you do here: reading the code, editing it, and any trial runs
you launch.

Good luck.
