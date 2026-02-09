# PyTorch DataLoader Optimization

A hands-on toolkit for profiling and optimizing PyTorch data loading pipelines. Demonstrates how to cut data loading overhead from ~40% to ~10% of total training time using smart batching, parallel augmentation, and CUDA prefetching.

## Why this exists

I kept running into the same bottleneck in my training loops — the GPU was sitting idle waiting for data. After reading through a bunch of blog posts and PyTorch docs, I decided to put together a clean, modular project that tackles the main sources of data loading overhead:

- **Padding waste** in NLP workloads with variable-length sequences
- **Slow augmentations** blocking the main thread
- **Synchronous host-to-device transfers** stalling the pipeline
- **Suboptimal DataLoader settings** (num_workers, pin_memory, etc.)

Everything runs on synthetic data so there's nothing to download.

## Quick start

```bash
git clone https://github.com/ishaanijain/pytorch-dataloader-opt.git
cd pytorch-dataloader-opt
pip install -e ".[dev]"

# Run the NLP batching benchmark
python benchmarks/bench_nlp.py

# Run the full naive-vs-optimized comparison
python benchmarks/bench_naive_vs_optimized.py

# Run tests
python -m pytest tests/ -v
```

## Project structure

```
dataloader_opt/
├── config.py                 # LoaderConfig — all tuning knobs in one place
├── profiling/                # Timers, ProfiledDataLoader wrapper, reports
├── datasets/                 # Synthetic vision + NLP datasets
├── augmentation/             # Heavy/light transforms, parallel augmentor
├── batching/                 # Bucket sampler, sorted sampler, collate fns
└── loading/                  # CUDA prefetcher, optimized loader factories, mmap dataset

benchmarks/                   # Comparison scripts with timing tables
demos/                        # Full training loops you can run end-to-end
tests/                        # Unit tests
```

## What's inside

### Smart batching for NLP

The core algorithmic piece. `BucketBatchSampler` groups sequences by length into buckets before forming batches, so sequences within a batch have similar lengths and padding waste drops dramatically.

| Strategy | Padding waste | Total tokens |
|----------|:---:|:---:|
| Random batching | ~77% | 1.1M |
| Bucket batching (k=10) | ~17% | 367K |
| Approximate sorted | ~6% | 268K |
| Fully sorted | ~3% | 247K |

Bucket batching hits a good sweet spot — big padding reduction while preserving some randomness for training.

### CUDA prefetching

`CUDAPrefetcher` uses a non-default CUDA stream to overlap host-to-device transfer with the current compute step. Falls back gracefully to a threaded `BackgroundPrefetcher` when running on CPU.

### Profiling

`ProfiledDataLoader` wraps any iterable (DataLoader, prefetcher, whatever) and measures data loading, H2D transfer, and compute time per batch. Uses composition instead of inheritance so it works with anything.

### Augmentation

Includes heavy and light vision transform pipelines, text augmentations (masking, insertion, n-gram shuffling), and a `ParallelAugmentor` that runs transforms through a process pool for batch-level parallelism.

## Running the benchmarks

```bash
# NLP: compare random vs sorted vs bucket batching
python benchmarks/bench_nlp.py

# Vision: compare serial vs multi-worker vs parallel augmentor
python benchmarks/bench_vision.py

# Full comparison: naive vs optimized for both vision and NLP
python benchmarks/bench_naive_vs_optimized.py

# Generate plots
python benchmarks/plot_results.py
```

## Training demos

```bash
# Vision training with heavy augmentation + prefetching
python demos/demo_vision_training.py

# NLP training with bucket batching + profiling
python demos/demo_nlp_training.py
```

Both demos print a profiling report at the end showing the time breakdown.

## Key design choices

- **ProfiledDataLoader uses composition** — wraps any iterable, doesn't inherit from DataLoader
- **BucketBatchSampler plugs into `batch_sampler`** — clean integration with standard DataLoader
- **Augmentation through `num_workers` is preferred** — the parallel augmentor is there for batch-level ops (MixUp, CutMix) and for benchmarking
- **Graceful CPU fallback** — everything works without a GPU, CUDA prefetcher degrades to a background thread
- **Synthetic data everywhere** — no downloads, fully reproducible

## Requirements

- Python >= 3.9
- PyTorch >= 2.0
- torchvision >= 0.15
- numpy, Pillow, matplotlib, tqdm

## License

MIT
