import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum
from collections.abc import Callable, Iterable
import math
from typing import Optional
import numpy as np
import wandb
import pickle
import copy
from src.transformer import Transformer
from src.optimization import AdamW, lr_cosine_schedule, clip_grads, get_batch, batch_generator, save_checkpoint, load_checkpoint, cross_entropy_loss
import sys 

project = "transformer-train-practice"
entity = "nathanmhitt-user"

@torch.no_grad()
def validation_pass(transformer, val_data, batch_size, max_seq_len, device):

    transformer.eval()
    total_correct = 0
    total_tokens = 0
    total_loss = 0.0

    for inputs, targets in batch_generator(val_data, batch_size, max_seq_len, device, shuffle=False):

        logits = transformer(inputs)
        loss = cross_entropy_loss(logits, targets)

        predictions = logits.argmax(dim=-1)

        total_correct += (predictions == targets).sum().item()
        total_tokens += targets.numel()
        total_loss += loss.item() * targets.numel()

    transformer.train()

    accuracy = total_correct / total_tokens
    avg_loss = total_loss / total_tokens

    return {
        "val/loss": avg_loss,
        "val/accuracy": accuracy,
        "val/perplexity": math.exp(avg_loss),
    }


@torch.no_grad()
def get_parameter_metrics(model):

    metrics = {}

    grad_norms = [p.grad.detach().float().norm() for p in model.parameters() if p.grad is not None]
    metrics["gradients/global_norm"] = torch.stack(grad_norms).norm().item() if grad_norms else 0.0

    for name, param in model.named_parameters():

        metrics[f"weights/{name}"] = (
            param.detach().float().norm(p=2).item()
        )

        if param.grad is not None:

            metrics[f"gradients/{name}"] = (
                param.grad.detach().float().norm(p=2).item()
            )

    return metrics



def overfit_test(
    transformer,
    train_data,
    max_seq_len,
    device,
    lr,
    adam_betas,
    adam_eps,
    max_l2_norm,
    num_steps=500,
    batch_size=2,
):
    test_model = copy.deepcopy(transformer)
    test_model.train()

    test_opt = AdamW(
        params=test_model.parameters(),
        lr=lr,
        eps=adam_eps,
        betas=adam_betas,
        weight_decay=0.0,
    )

    # Sample only once
    test_inp, test_target = get_batch(
        train_data,
        batch_size,
        max_seq_len,
        device,
    )

    for i in range(num_steps):
        test_opt.zero_grad()

        logits = test_model(test_inp)
        loss = cross_entropy_loss(logits, test_target)

        with torch.no_grad():
            predictions = logits.argmax(dim=-1)
            accuracy = (predictions == test_target).float().mean()

        loss.backward()

        clip_grads(
            params=test_model.parameters(),
            max_l2_norm=max_l2_norm,
        )

        test_opt.step()

        if i % 25 == 0:
            print(
                f"Step {i}: "
                f"Loss={loss.item():.4f}, "
                f"Accuracy={accuracy.item():.4f}"
            )

        if loss.item() < 0.01:
            print("Successfully overfit minibatch!")
            return True

    print("Warning: minibatch overfit threshold not reached.")
    return False


def training_iter(iteration, transformer, optimizer, inputs, targets, max_l2_norm, max_lr, min_lr, warmup_iters, lr_cutoff_iter, collect_diagnostics=False):

    # Get Learning Rate
    current_lr = lr_cosine_schedule(
        t=iteration,
        a_max=max_lr,
        a_min=min_lr,
        T_w=warmup_iters,
        T_c=lr_cutoff_iter,
    )
    for group in optimizer.param_groups:
        group["lr"] = current_lr

    optimizer.zero_grad()

    # Forward Pass
    logits = transformer(inputs)
    predictions = logits.argmax(dim=-1)

    # Calculate Loss & Accuracy
    loss = cross_entropy_loss(logits, targets)
    accuracy = (predictions == targets).float().mean()

    metrics = {
            "train/loss": loss.item(),
            "train/accuracy": accuracy.item(),
            "train/lr": current_lr,
            }

    # Compute Gradients & Step
    loss.backward()

    if collect_diagnostics:
        metrics.update(get_parameter_metrics(transformer))
    
    clip_grads(params=transformer.parameters(), max_l2_norm=max_l2_norm)
    optimizer.step()

    return metrics


def training_run(
    vocab_path: str,
    data_path: str,
    val_data_path: str,
    d_model: int,
    num_heads: int,
    theta: float,
    d_ff: int,
    num_layers: int,
    max_seq_len: int,
    adam_betas: tuple[float, float],
    adam_weight_decay: float,
    adam_eps: float,
    max_lr: float,
    min_lr: float,
    warmup_iters: int,
    token_budget: int,
    checkpoint_interval: int,
    max_l2_norm: float,
    batch_size: int,
    eval_interval: int,
    device=None,
    dtype=None,
    run_overfit_test: bool = True,
    overfit_steps: int = 50,
    diagnostic_interval: int = 100,
    numpy_seed: int = 42,
    pytorch_seed: int = 42,
    run = None,
) -> None:

    if batch_size <= 0 or max_seq_len <= 0:
        raise ValueError("Batch size and sequence length must be positive.")
    tokens_per_batch = batch_size * max_seq_len
    num_iters = token_budget // tokens_per_batch
    lr_cutoff_iter = num_iters
    if num_iters < 1 or not 0 <= warmup_iters < num_iters:
        raise ValueError("Invalid token budget or warmup duration.")
    if min(eval_interval, checkpoint_interval, diagnostic_interval) <= 0:
        raise ValueError("Intervals must be positive.")

    if min_lr is None:
        min_lr = 0.1 * max_lr

    torch.manual_seed(pytorch_seed)
    np.random.seed(numpy_seed)

    train_data = np.memmap(data_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_data_path, dtype=np.uint16, mode="r")
    with open(vocab_path, "rb") as f:
        vocab = pickle.load(f)

    transformer = Transformer(
        d_model=d_model,
        num_heads=num_heads,
        theta=theta,
        vocab_size=len(vocab),
        d_ff=d_ff,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        device=device,
        dtype=dtype,
    )
    transformer.to(device)
    transformer.train()

    optimizer = AdamW(
        params=transformer.parameters(),
        lr=max_lr,
        eps=adam_eps,
        betas=adam_betas,
        weight_decay=adam_weight_decay,
    )

    # Set up config dictionary from function arguments
    config = {
        "vocab_path": vocab_path,
        "data_path": data_path,
        "val_data_path": val_data_path,
        "vocab_size": len(vocab),
        "d_model": d_model,
        "num_heads": num_heads,
        "theta": theta,
        "d_ff": d_ff,
        "num_layers": num_layers,
        "max_seq_len": max_seq_len,
        "adam_betas": adam_betas,
        "adam_weight_decay": adam_weight_decay,
        "adam_eps": adam_eps,
        "max_lr": max_lr,
        "min_lr": min_lr,
        "warmup_iters": warmup_iters,
        "lr_cutoff_iter": lr_cutoff_iter,
        "token_budget": token_budget,
        "effective_token_budget": num_iters * tokens_per_batch,
        "num_iters": num_iters,
        "checkpoint_interval": checkpoint_interval,
        "diagnostic_interval": diagnostic_interval,
        "max_l2_norm": max_l2_norm,
        "batch_size": batch_size,
        "device": str(device),
        "dtype": str(dtype),
        "eval_interval": eval_interval,
        "pytorch_seed": pytorch_seed,
        "numpy_seed": numpy_seed,
        # Derived metrics
        "num_parameters": sum(p.numel() for p in transformer.parameters()),
        "num_trainable_parameters": sum(
            p.numel() for p in transformer.parameters() if p.requires_grad
        ),
        "dataset_tokens": len(train_data),
        "tokens_per_batch": batch_size * max_seq_len,
        "head_dim": d_model // num_heads,
    }


    if run_overfit_test:
        passed = overfit_test(
            transformer=transformer,
            train_data=train_data,
            max_seq_len=max_seq_len,
            device=device,
            lr=max_lr,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            max_l2_norm=max_l2_norm,
            num_steps = overfit_steps
        )

        if not passed:
            raise RuntimeError("Minibatch overfit test failed.")

    if run is not None:
        run.config.update(config, allow_val_change=True)


    #-----------------------------------------------------------#

    iteration = 0
    tokens_seen = 0
    best_val_ppl = float("inf")


    batches = batch_generator(
        train_data, batch_size, max_seq_len, device,
        shuffle=True, infinite=True
    )

    while tokens_seen + tokens_per_batch <= token_budget:
        inputs, targets = next(batches)
        
        metrics = training_iter(
            iteration, transformer, optimizer, inputs, targets,
            max_l2_norm, max_lr, min_lr, warmup_iters, lr_cutoff_iter,
            collect_diagnostics=(iteration + 1) % diagnostic_interval == 0,
        )
        iteration += 1
        tokens_seen += targets.numel()
        metrics["tokens_seen"] = tokens_seen

        is_final = iteration == num_iters
        should_checkpoint = iteration % checkpoint_interval == 0 or is_final
        should_validate = iteration % eval_interval == 0 or should_checkpoint

        if should_validate:
            val_metrics = validation_pass(
                transformer, val_data, batch_size, max_seq_len, device,
            )
            metrics.update(val_metrics)
            is_best = val_metrics["val/perplexity"] < best_val_ppl
            if is_best:
                best_val_ppl = val_metrics["val/perplexity"]
            if should_checkpoint or is_best:
                checkpoint(transformer, optimizer, iteration, tokens_seen,
                           best_val_ppl, val_metrics, config, run, is_best)

        if run is not None:
            run.log(metrics, step=iteration)

    assert iteration == num_iters
    assert tokens_seen == num_iters * tokens_per_batch


def checkpoint(transformer, optimizer, iteration, tokens_seen,
               best_val_ppl, val_metrics, config, run, is_best=False):
    if run is None:
        return
    aliases = [f"iter-{iteration}", "latest"]
    if is_best:
        aliases.append("best")
    artifact = wandb.Artifact(
        name=f"{project}-model-{run.id}", type="model",
        metadata={**config, "iteration": iteration,
                  "tokens_seen": tokens_seen, **val_metrics},
    )
    with artifact.new_file("checkpoint.pt", mode="wb") as f:
        torch.save({
            "iteration": iteration,
            "tokens_seen": tokens_seen,
            "best_val_ppl": best_val_ppl,
            "model_state_dict": transformer.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
        }, f)
    run.log_artifact(artifact, aliases=aliases)


def sweep_train():

    with wandb.init(
        project = project,
        entity = entity,
        config = DEFAULT_CONFIG
    ) as run:

        config = dict(run.config)

        training_run(
            **config,
            device = "mps",
            dtype = torch.float32,
            run = run
        )

# support checkpoint loading

DEFAULT_CONFIG = {
    # Data
    "vocab_path": "vocab.pkl",
    "data_path": "data/tinystories_train.bin",
    "val_data_path": "data/tinystories_valid.bin",

    # Architecture
    "d_model": 256,
    "num_heads": 4,
    "theta": 10000.0,
    "d_ff": 704,
    "num_layers": 4,
    "max_seq_len": 128,

    # Optimizer
    "adam_betas": (0.9, 0.95),
    "adam_weight_decay": 0.1,
    "adam_eps": 1e-8,

    # Learning rate schedule
    "max_lr": 1e-3,
    "min_lr": None,
    "warmup_iters": 100,

    # Training
    "max_l2_norm": 1.0,
    "token_budget": 5_120_000,
    "checkpoint_interval": 2500,
    "numpy_seed": 42,
    "pytorch_seed": 42,
    "batch_size": 16,
    "eval_interval": 250,
    "diagnostic_interval": 250,

    # Sanity check
    "run_overfit_test": False,
    "overfit_steps": 500,
}


SWEEP_CONFIG = {
    "name": "tinystories-lr-sweep",

    "method": "grid",

    "metric": {
        "name": "val/loss",
        "goal": "minimize",
    },

    "parameters": {

        "max_lr": {
            "values":  [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
        },
    },
}

if __name__ == "__main__":

    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )

    if "--sweep" in sys.argv:

        sweep_id = wandb.sweep(
            SWEEP_CONFIG,
            project=project,
            entity=entity,
        )

        wandb.agent(
            sweep_id,
            function=sweep_train,
            count=5,
        )

    else:

        with wandb.init(
            project=project,
            entity=entity,
            config=DEFAULT_CONFIG,
        ) as run:

            training_run(
                **DEFAULT_CONFIG,
                device=device,
                dtype=torch.float32,
                run=run,
            )