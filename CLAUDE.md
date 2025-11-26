# CLAUDE.md - AI Assistant Guide for B3D-LoRA Trainer

**Last Updated**: 2025-11-26
**Project**: B3D-LoRA Trainer - LoRA fine-tuning for build123d code completion

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture & Design Philosophy](#architecture--design-philosophy)
3. [Codebase Structure](#codebase-structure)
4. [Key Components](#key-components)
5. [Development Workflow](#development-workflow)
6. [Training Process](#training-process)
7. [Checkpoint Management](#checkpoint-management)
8. [Important Conventions](#important-conventions)
9. [Hardware Configuration](#hardware-configuration)
10. [Memory Management](#memory-management)
11. [Common Patterns](#common-patterns)
12. [Testing & Inference](#testing--inference)
13. [Troubleshooting Guide](#troubleshooting-guide)

---

## Project Overview

### Purpose
This project fine-tunes the StarCoder2-7B model using LoRA (Low-Rank Adaptation) to improve code completion accuracy for the [build123d](https://github.com/gumyr/build123d) Python library. The goal is to train the model to better understand build123d-specific syntax, parameters, and patterns.

### Key Technologies
- **Base Model**: StarCoder2-7B (bigcode/starcoder2-7b)
- **Training Method**: LoRA (Low-Rank Adaptation via PEFT library)
- **Distributed Training**: FSDP2 (Fully Sharded Data Parallel v2)
- **Hardware**: AMD GPUs with ROCm 6.4.1
- **Framework**: PyTorch 2.6
- **Precision**: Mixed precision (bfloat16)

### Project Origin
This codebase was adapted from [PyTorch FSDP2 examples](https://github.com/pytorch/examples/tree/main/distributed/FSDP2) and has been extensively modified for LoRA training on AMD hardware with ROCm support.

---

## Architecture & Design Philosophy

### Core Design Principles

1. **Hardware-Specific Optimization**: Tailored for AMD GPUs with ROCm, not NVIDIA CUDA
2. **Memory Efficiency**: Uses gradient accumulation, activation checkpointing, and FSDP2 sharding
3. **Fault Tolerance**: Robust checkpoint management with retry logic and graceful shutdown handling
4. **Distributed Training**: Multi-GPU training via FSDP2 with proper synchronization
5. **Production-Ready**: Includes memory monitoring, error handling, and emergency checkpointing

### Training Strategy

- **LoRA Parameters**: Only trains adapter weights (~1% of model parameters)
- **Base Model**: Frozen during training
- **Data**: Code samples from build123d examples
- **Loss**: Next-token prediction (causal language modeling)
- **Optimization**: AdamW with linear warmup schedule

---

## Codebase Structure

```
b3d-lora-trainer/
├── train.py                          # Main training script with FSDP2 orchestration
├── model.py                          # LoRA model wrapper (uses PEFT)
├── checkpoint.py                     # FSDP2-compatible checkpoint management
├── build123d_dataset.py             # Simple text dataset (sliding window)
├── parameter_dataset.py             # Advanced parameter-aware dataset (unused currently)
├── utils.py                         # Utility functions (memory, seeding)
├── inference.py                     # Inference engine and evaluation suite
├── extract_peft_weights.py          # Extract PEFT weights from FSDP2 checkpoints
├── launch.sh                        # Distributed training launcher script
├── reset_gpus.sh                    # GPU reset utility
├── requirements.txt                 # Python dependencies (ROCm-specific)
├── pyproject.toml                   # Project metadata and type checking config
├── build123d_all_examples.txt       # Training data (build123d code examples)
└── parameter_matrix.md              # Parameter reference documentation
```

### File Responsibilities

| File | Purpose | Key Functions/Classes |
|------|---------|----------------------|
| `train.py` | Training orchestration, FSDP2 setup, training loop | `main()`, `train_epoch_with_accumulation()`, `apply_fsdp2_to_model()` |
| `model.py` | LoRA model wrapper | `LoRAModel` class |
| `checkpoint.py` | Checkpoint save/load with FSDP2 support | `FSDP2Checkpointer`, `safe_checkpoint_save()`, `verify_checkpoint_integrity()` |
| `build123d_dataset.py` | Dataset implementation | `CodeTextDataset` |
| `inference.py` | Model inference and evaluation | `LoRAInference`, `run_evaluation_suite()` |
| `extract_peft_weights.py` | PEFT weight extraction | `extract_peft_from_checkpoint()` |
| `launch.sh` | Training launcher | Environment setup and torchrun invocation |

---

## Key Components

### 1. Training Script (`train.py`)

**Critical Features**:
- FSDP2 initialization with device mesh
- Graceful shutdown handling (SIGTERM/SIGINT)
- Memory monitoring and emergency checkpointing
- Gradient accumulation for effective batch sizes
- Mixed precision training (bfloat16)
- Activation checkpointing for memory efficiency

**Key Functions**:
```python
setup()                           # Initialize distributed environment
apply_fsdp2_to_model()           # Apply FSDP2 sharding to model
train_epoch_with_accumulation()  # Main training loop
signal_handler()                  # Graceful shutdown handler
safe_checkpoint_save()           # Checkpoint with retry logic
```

**Important Patterns**:
- Model is created on `meta` device first, then materialized to CUDA
- Base model weights loaded before LoRA adapter application
- FSDP2 applied to transformer layers first, then entire model
- Barrier timeouts prevent hanging in distributed training

### 2. Model Wrapper (`model.py`)

**Purpose**: Wraps base model with LoRA adapters using PEFT library

```python
class LoRAModel(nn.Module):
    def __init__(self, model_name, lora_rank, lora_alpha, lora_dropout,
                 target_modules, base_model=None)
    # Configures LoRA for attention layers (q_proj, v_proj, k_proj, o_proj)
```

**Default LoRA Configuration**:
- Rank (r): 16-32
- Alpha: 16-64
- Dropout: 0.05-0.1
- Target modules: `["q_proj", "v_proj", "k_proj", "o_proj"]`
- Task type: `CAUSAL_LM`

### 3. Checkpoint System (`checkpoint.py`)

**Architecture**:
```
checkpoints/
└── checkpoint_YYYYMMDD_HHMMSS/
    ├── model/                    # FSDP2 distributed model state
    ├── optimizer/                # FSDP2 distributed optimizer state
    ├── metadata.json            # Training metadata
    └── peft/                    # PEFT-format adapter weights (optional)
        ├── adapter_config.json
        └── adapter_model.bin
```

**Key Features**:
- Uses DTensor state dicts for FSDP2 compatibility
- Automatic checkpoint integrity verification
- Retry logic with exponential backoff
- Emergency checkpoint on OOM or signals
- Old checkpoint cleanup (keeps last N)
- Safe barrier operations with timeouts

### 4. Dataset (`build123d_dataset.py`)

**Current Implementation**: `CodeTextDataset`
- **Strategy**: Sliding window over tokenized text
- **Window size**: 256 tokens (configurable via `block_size`)
- **Stride**: block_size // 3 (overlapping windows)
- **Format**: Returns (input_tokens, target_tokens) pairs
- **Target**: Next token prediction for each position

**Alternative Available**: `CodeParametersDataset` in `parameter_dataset.py`
- More sophisticated parameter-aware training
- Currently not in use but available for future experiments

---

## Development Workflow

### Initial Setup

1. **Environment Setup**:
   ```bash
   pip install -r requirements.txt
   ```
   Note: Installs ROCm-specific PyTorch wheels from AMD's repository

2. **Data Preparation**:
   - Training data: `build123d_all_examples.txt` (320KB of build123d code)
   - No preprocessing needed (handled by dataset)

3. **Configuration**:
   - Edit `launch.sh` to configure training parameters
   - Set `NUM_GPUS` to match available GPUs
   - Adjust batch size, learning rate, LoRA rank, etc.

### Training Launch

```bash
./launch.sh
```

**What happens**:
1. Environment variables set (NCCL, ROCm optimizations)
2. `torchrun` launches distributed training
3. Each GPU gets a process (RANK 0 to N-1)
4. Model sharded across GPUs with FSDP2
5. Training runs with checkpoint saves at intervals
6. Graceful shutdown on Ctrl+C (saves checkpoint)

### Development Guidelines

**When modifying code**:

1. **Never skip barriers** - Can cause hanging in distributed training
2. **Test checkpoint integrity** - Use `verify_checkpoint_integrity()`
3. **Monitor memory** - Use memory snapshots and monitoring functions
4. **Handle all ranks** - Code runs on all GPUs, use rank checks for single-execution tasks
5. **Preserve FSDP2 compatibility** - Don't break DTensor state dict structure

**Code modification patterns**:
```python
# Pattern 1: Rank 0 only operations
rank = dist.get_rank() if dist.is_initialized() else 0
if rank == 0:
    print("This only prints on rank 0")

# Pattern 2: Safe barrier with timeout
barrier_success = safe_barrier_with_timeout(timeout_seconds=60)
if not barrier_success:
    # Handle timeout

# Pattern 3: DTensor parameter handling
for name, param in model.named_parameters():
    if isinstance(param, DTensor):
        # Handle distributed tensor
        local_param = param.to_local()
    else:
        # Handle regular tensor
        local_param = param
```

---

## Training Process

### Training Flow

```
1. Setup Phase
   ├── Initialize distributed environment (NCCL)
   ├── Set random seeds
   ├── Load tokenizer
   └── Create base model on meta device

2. Model Preparation
   ├── Materialize model to CUDA
   ├── Load base model weights
   ├── Apply LoRA adapters
   ├── Cast to bfloat16
   └── Apply FSDP2 sharding

3. Data & Optimization Setup
   ├── Create dataset and dataloader
   ├── Initialize optimizer (AdamW)
   ├── Load checkpoint (if exists)
   └── Initialize scheduler (linear warmup)

4. Training Loop (per epoch)
   ├── Set sampler epoch
   ├── For each batch:
   │   ├── Move batch to GPU
   │   ├── Forward pass
   │   ├── Backward pass
   │   ├── Gradient accumulation
   │   ├── Optimizer step (every N steps)
   │   ├── Memory monitoring
   │   └── Emergency checkpoint (if needed)
   ├── Save checkpoint (every N epochs)
   └── Cleanup old checkpoints

5. Cleanup Phase
   ├── Final checkpoint save
   ├── Synchronize all ranks
   ├── Destroy process group
   └── Clear CUDA cache
```

### Gradient Accumulation

Effective batch size = `batch_size * num_gpus * gradient_accumulation_steps`

Example with default `launch.sh`:
- Batch size per GPU: 1
- Number of GPUs: 5
- Gradient accumulation: 4
- **Effective batch size**: 1 × 5 × 4 = 20

### Memory Management Strategy

1. **Model Sharding**: FSDP2 distributes model across GPUs
2. **Mixed Precision**: Uses bfloat16 for computation, reduces memory 2x
3. **Gradient Accumulation**: Small per-GPU batches, accumulate gradients
4. **Activation Checkpointing**: Recompute activations during backward pass
5. **Memory Monitoring**: Track peak usage, save emergency checkpoints at 90% usage

---

## Checkpoint Management

### Checkpoint Structure

FSDP2 checkpoints use distributed format:

```
checkpoint_20231126_143022/
├── model/
│   ├── __0_0.pt          # Rank 0 model shard
│   ├── __1_0.pt          # Rank 1 model shard
│   ├── ...
│   └── .metadata         # Checkpoint metadata
├── optimizer/
│   ├── __0_0.pt          # Rank 0 optimizer shard
│   ├── ...
│   └── .metadata
├── metadata.json         # Human-readable metadata
└── peft/                 # Optional PEFT format
    ├── adapter_config.json
    └── adapter_model.bin
```

### Checkpoint Operations

**Save Checkpoint**:
```python
metadata = {
    "epoch": epoch,
    "model_name": args.model_name,
    "lora_rank": args.lora_rank,
    "lora_alpha": args.lora_alpha,
}
success = safe_checkpoint_save(checkpointer, model, optimizer, metadata)
```

**Load Checkpoint**:
```python
checkpointer = FSDP2Checkpointer("checkpoints", save_peft_format=True)
success = checkpointer.load(model, optimizer)
```

**Extract PEFT Weights**:
```bash
python extract_peft_weights.py checkpoints/checkpoint_20231126_143022
# Creates peft/ subdirectory with adapter weights
```

### Checkpoint Best Practices

1. **Keep last N checkpoints**: Set `keep_last_n=3` in cleanup
2. **Verify integrity**: Use `verify_checkpoint_integrity()` before loading
3. **Emergency saves**: Automatic on OOM, high memory, or signals
4. **PEFT format**: Enable for easy inference with `save_peft_format=True`
5. **Retry logic**: Use `safe_checkpoint_save()` with retries, not direct save

---

## Important Conventions

### Code Style

1. **Type Hints**: Use type hints for function signatures
2. **Docstrings**: Document complex functions and classes
3. **Comments**: Explain "why" not "what" - code should be self-documenting
4. **Region Markers**: Use `# region` and `# endregion` for logical sections
5. **Error Handling**: Always catch and handle exceptions in distributed code

### Naming Conventions

- **Files**: lowercase with underscores (snake_case)
- **Classes**: PascalCase (e.g., `LoRAModel`, `FSDP2Checkpointer`)
- **Functions**: snake_case (e.g., `apply_fsdp2_to_model`)
- **Constants**: UPPER_CASE (e.g., `NUM_GPUS`)
- **Private methods**: prefix with `_` (e.g., `_save_metadata`)

### Distributed Training Conventions

```python
# Always check if distributed
if dist.is_initialized():
    rank = dist.get_rank()
    world_size = dist.get_world_size()
else:
    rank = 0
    world_size = 1

# Rank 0 for I/O operations
if rank == 0:
    print("Saving checkpoint...")
    save_checkpoint()

# All ranks for computation
loss = model(**batch).loss
loss.backward()

# Synchronize when needed (with timeout)
barrier_success = safe_barrier_with_timeout(timeout_seconds=60)
```

### Memory Management Conventions

```python
# Clear cache after large operations
torch.cuda.empty_cache()

# Reset peak memory stats for accurate measurement
torch.cuda.reset_peak_memory_stats()

# Monitor memory at regular intervals
if step % 20 == 0:
    allocated = torch.cuda.memory_allocated() / 1024**3
    print(f"Memory: {allocated:.2f} GB")

# Emergency checkpoint on high memory
peak_memory = torch.cuda.max_memory_allocated() / (1024**3)
gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
if peak_memory > gpu_memory * 0.9:
    save_emergency_checkpoint()
```

---

## Hardware Configuration

### AMD GPU Specifics

This project is **optimized for AMD GPUs with ROCm**, not NVIDIA CUDA.

**Key Differences**:
- Uses ROCm-specific PyTorch builds
- RCCL instead of NCCL (though env vars still say NCCL for compatibility)
- HIP instead of CUDA runtime
- Different memory hierarchy and optimization patterns

### Environment Variables (from `launch.sh`)

**NCCL/RCCL Configuration**:
```bash
export NCCL_TIMEOUT=300                    # 5 minute timeout
export TORCH_NCCL_BLOCKING_WAIT=1          # Block on collective ops
export NCCL_NSOCKS_PERTHREAD=4             # Socket optimization
export NCCL_P2P_LEVEL=PHB                  # P2P via PCIe
export NCCL_ALGO=Ring,Tree,Fused           # Communication algorithms
```

**ROCm Optimizations**:
```bash
export HSA_FORCE_FINE_GRAIN_PCIE=1         # Better PCIe performance
export HSA_XNACK=0                         # Disable XNACK for P2P
export ROCR_VISIBLE_DEVICES=0,1,2,3,4      # GPU visibility
export HIP_VISIBLE_DEVICES=0,1,2,3,4       # HIP-specific visibility
```

**Disable MSCCL++** (compatibility):
```bash
export NCCL_MSCCL_ENABLE=0
export RCCL_MSCCLPP_ENABLE=0
export MSCCL_ENABLE=0
```

### GPU Reset Utility

If GPUs hang or get into bad state:
```bash
./reset_gpus.sh
```

---

## Memory Management

### Memory Hierarchy

```
Total GPU Memory (e.g., 24GB)
├── Model Parameters (sharded across GPUs)
│   ├── Base model: ~7B params × 2 bytes (bfloat16) = ~14GB
│   │   → With 5 GPUs: ~2.8GB per GPU
│   └── LoRA adapters: ~0.14GB (1% of base)
├── Optimizer States (AdamW: 2 states per param)
│   └── ~2x parameter memory
├── Gradients
│   └── ~1x parameter memory
├── Activations (depends on sequence length & batch size)
│   └── ~batch_size × seq_length × hidden_dim × layers × 8 bytes
└── Attention Matrices
    └── ~batch_size × num_heads × seq_length²
```

### Memory Optimization Techniques Used

1. **FSDP2 Sharding**:
   - Parameters sharded across GPUs
   - Gathered only when needed for computation
   - Reduced per-GPU memory footprint

2. **Mixed Precision (bfloat16)**:
   - 2 bytes per parameter vs 4 bytes (fp32)
   - No loss scaling needed (unlike fp16)
   - Maintains training stability

3. **Gradient Accumulation**:
   - Small batch size per step (e.g., 1)
   - Accumulate gradients over multiple steps
   - Effective batch size = batch_size × accumulation_steps

4. **Activation Checkpointing**:
   - Don't store all activations during forward pass
   - Recompute during backward pass
   - Trades compute for memory

5. **Sequence Length Management**:
   - Max length 512-1536 tokens
   - Longer sequences = quadratic memory in attention
   - Adjust based on GPU memory

### Memory Monitoring

**Built-in Tools**:
```python
# In train.py
print_memory_stats(rank)           # CPU and GPU memory
monitor_memory(step, log_every=10) # Periodic monitoring
dump_memory_snapshot(step)         # Detailed memory snapshot
```

**Memory Snapshots**:
- Saved to `snapshots/` directory
- Use PyTorch memory profiler to analyze
- Helpful for debugging OOM issues

**Emergency Handling**:
- Automatic checkpoint at 90% memory usage
- OOM errors trigger emergency checkpoint before exit
- Graceful shutdown includes checkpoint save

---

## Common Patterns

### 1. Adding New Training Features

**Pattern**: Modify `train.py` training loop

```python
# In train_epoch_with_accumulation()
for step, batch in enumerate(dataloader):
    # Your new feature here
    # Example: custom loss weighting
    outputs = model(**batch)
    loss = outputs.loss

    # Add custom loss term
    custom_loss = compute_custom_loss(outputs)
    total_loss = loss + 0.1 * custom_loss

    total_loss.backward()
    # ... rest of training loop
```

### 2. Changing Model Architecture

**Pattern**: Modify `model.py` LoRA configuration

```python
# Add new target modules
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=lora_rank,
    target_modules=[
        "q_proj", "v_proj", "k_proj", "o_proj",  # Existing
        "dense", "fc1", "fc2"  # Add MLP layers
    ],
)
```

### 3. Custom Dataset

**Pattern**: Create new dataset class in separate file

```python
from torch.utils.data import Dataset

class MyCustomDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        # Load and process data

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # Return (input_ids, labels) tensors
        return input_ids, labels

# In train.py, replace dataset creation:
dataset = MyCustomDataset(args.data_path, tokenizer)
```

### 4. Modifying Hyperparameters

**Pattern**: Edit `launch.sh` or pass command-line args

```bash
# In launch.sh
LORA_RANK=64              # Increase LoRA rank
LORA_ALPHA=128            # Increase alpha (2x rank typical)
LEARNING_RATE=2e-5        # Adjust learning rate
GRAD_ACCUMULATION_STEPS=8 # More gradient accumulation
```

### 5. Inference on Trained Model

**Pattern**: Use `inference.py`

```python
from inference import LoRAInference

# Load model with LoRA weights
engine = LoRAInference(
    base_model_name="bigcode/starcoder2-7b",
    lora_checkpoint_path="checkpoints/checkpoint_20231126_143022/peft",
    device="cuda"
)

# Generate code
prompt = "with BuildPart() as part:\n    "
completions = engine.generate_code(
    prompt,
    max_new_tokens=150,
    temperature=0.3,
    top_p=0.9
)
print(completions[0])
```

---

## Testing & Inference

### Running Inference

**Method 1: Python Script**
```bash
python inference.py \
    --base-model bigcode/starcoder2-7b \
    --lora-checkpoint checkpoints/latest/peft \
    --mode interactive
```

**Method 2: Programmatic**
```python
from inference import LoRAInference, run_evaluation_suite, load_test_prompts

# Initialize engine
engine = LoRAInference(
    base_model_name="bigcode/starcoder2-7b",
    lora_checkpoint_path="path/to/peft",
)

# Run evaluation
test_prompts = load_test_prompts()
results = run_evaluation_suite(
    engine,
    test_prompts,
    lora_checkpoint_path="path/to/peft",
    output_file="results.json"
)
```

### Evaluation Modes

1. **Interactive Mode**: Chat-like interface for testing
2. **Evaluate Mode**: Run predefined test suite
3. **Compare Mode**: Compare base model vs LoRA fine-tuned

### Test Prompts

Built-in test prompts cover:
- Basic shapes (Box, Cylinder, Sphere)
- Holes and fillets
- 2D sketches
- Location contexts
- Complex operations

### Parameter Accuracy Analysis

The evaluation suite analyzes:
- Correct parameter usage
- Incorrect/hallucinated parameters
- Accuracy scores per construct
- Improvement over base model

---

## Troubleshooting Guide

### Common Issues

#### 1. Training Hangs at Barrier

**Symptoms**: Training stuck, no progress, all ranks waiting

**Causes**:
- One rank crashed but others waiting
- Network issues between GPUs
- Timeout too short

**Solutions**:
```python
# Use safe barriers with timeout
barrier_success = safe_barrier_with_timeout(timeout_seconds=60)
if not barrier_success:
    # Handle timeout gracefully

# Increase NCCL timeout in launch.sh
export NCCL_TIMEOUT=600  # 10 minutes
```

#### 2. Out of Memory (OOM)

**Symptoms**: `RuntimeError: CUDA out of memory`

**Solutions**:
1. Reduce batch size: `--batch-size 1`
2. Reduce sequence length: `--max-length 512`
3. Increase gradient accumulation: `--gradient-accumulation-steps 16`
4. Check memory leaks with snapshots

**In launch.sh**:
```bash
BATCH_SIZE=1
MAX_LENGTH=512
GRAD_ACCUMULATION_STEPS=16
```

#### 3. Checkpoint Loading Fails

**Symptoms**: Checkpoint not loading, missing keys, shape mismatch

**Causes**:
- Corrupted checkpoint
- Mismatched model configuration
- Wrong checkpoint format

**Solutions**:
```bash
# Verify checkpoint integrity
python -c "
from checkpoint import verify_checkpoint_integrity
from pathlib import Path
print(verify_checkpoint_integrity(Path('checkpoints/checkpoint_...')))
"

# Extract PEFT weights
python extract_peft_weights.py checkpoints/checkpoint_...

# Start fresh training
./launch.sh --no-resume
```

#### 4. NaN Loss

**Symptoms**: Loss becomes NaN during training

**Causes**:
- Learning rate too high
- Gradient overflow
- Data issues

**Solutions**:
```bash
# Reduce learning rate
LEARNING_RATE=1e-6  # Lower than default 5e-5

# Enable gradient clipping (already in code)
--grad-clip 1.0

# Check data for issues
python -c "
from build123d_dataset import CodeTextDataset
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('bigcode/starcoder2-7b')
dataset = CodeTextDataset('build123d_all_examples.txt', tokenizer)
print(f'Dataset size: {len(dataset)}')
"
```

#### 5. NCCL/RCCL Errors

**Symptoms**: Communication errors, P2P failures, timeout

**Solutions**:
```bash
# Reset GPUs
./reset_gpus.sh

# Adjust NCCL settings in launch.sh
export NCCL_P2P_DISABLE=1  # Disable P2P if failing
export NCCL_DEBUG=INFO     # More verbose logging

# Reduce number of GPUs
NUM_GPUS=2  # Start with fewer GPUs
```

### Debugging Workflow

1. **Check Logs**: Look for error messages, warnings
2. **Verify Environment**: Check GPU availability, ROCm version
3. **Test Single GPU**: Run with `NUM_GPUS=1` first
4. **Memory Profiling**: Use memory snapshots
5. **Simplify**: Reduce batch size, sequence length, gradient accumulation
6. **Fresh Start**: Delete checkpoints, start fresh training

### Getting Help

When reporting issues:
1. Include full error traceback
2. Share configuration (batch size, LoRA rank, etc.)
3. GPU model and memory
4. ROCm version
5. Checkpoint details if loading fails

---

## Quick Reference

### Training Commands

```bash
# Start training
./launch.sh

# Start training without resuming
./launch.sh --no-resume

# Custom configuration
torchrun --nproc_per_node=5 train.py \
    --model-name bigcode/starcoder2-7b \
    --batch-size 1 \
    --learning-rate 1e-5 \
    --num-epochs 3 \
    --lora-rank 32 \
    --checkpoint-dir checkpoints
```

### Inference Commands

```bash
# Interactive mode
python inference.py \
    --lora-checkpoint checkpoints/latest/peft \
    --mode interactive

# Evaluation
python inference.py \
    --lora-checkpoint checkpoints/latest/peft \
    --mode evaluate \
    --output-file results.json

# Compare base vs LoRA
python inference.py \
    --lora-checkpoint checkpoints/latest/peft \
    --mode compare
```

### Checkpoint Commands

```bash
# Extract PEFT weights
python extract_peft_weights.py checkpoints/checkpoint_20231126_143022

# Extract from all checkpoints
python extract_peft_weights.py checkpoints --all-checkpoints

# Verify checkpoint
python extract_peft_weights.py checkpoints/checkpoint_20231126_143022/peft --verify-only
```

### Utility Commands

```bash
# Reset GPUs
./reset_gpus.sh

# Check GPU status
rocm-smi

# Monitor memory
watch -n 1 rocm-smi

# Check training progress
tail -f training.log
```

---

## Key Takeaways for AI Assistants

1. **This is ROCm/AMD, not CUDA**: Don't suggest CUDA-specific optimizations
2. **FSDP2 is different from FSDP1**: Use DTensor APIs, not old state dict methods
3. **Always use safe barriers**: Timeouts prevent hanging in distributed training
4. **Checkpoint integrity matters**: Always verify before loading
5. **Memory is tight**: Every GB counts, use monitoring and optimization
6. **Graceful shutdown is critical**: Don't lose training progress on interrupts
7. **Rank 0 for I/O**: Only rank 0 should do file operations
8. **Test changes carefully**: Distributed training is hard to debug
9. **Follow existing patterns**: The code has been battle-tested
10. **Document changes**: Help future maintainers (including AI assistants)

---

## Version History

| Date | Changes |
|------|---------|
| 2025-11-26 | Initial CLAUDE.md creation - comprehensive documentation of entire codebase |

---

**End of CLAUDE.md**

This document should be updated whenever significant changes are made to the codebase architecture, training process, or conventions. When in doubt, refer to the source code as the ultimate source of truth.
