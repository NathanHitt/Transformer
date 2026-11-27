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
from src.optimization import AdamW, lr_cosine_schedule, clip_grads, get_batch, get_batches, save_checkpoint, load_checkpoint, cross_entropy_loss
import sys 

project = "transformer-train-practice"
entity = "nathanmhitt-user"

@torch.no_grad()
def validation_pass(transformer, val_data, batch_size, max_seq_len, device):

    transformer.eval()
    total_correct = 0
    total_tokens = 0
    total_loss = 0.0

    for inputs, targets in get_batches(val_data, batch_size, max_seq_len, device, shuffle=False):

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
    lr: float,
    adam_betas: tuple[float, float],
    adam_weight_decay: float,
    adam_eps: float,
    max_lr: float,
    min_lr: float,
    warmup_iters: int,
    lr_cutoff_iter: int,
    max_l2_norm: float,
    num_iters: int,
    num_epochs: int,
    batch_size: int,
    eval_interval: int,
    device=None,
    dtype=None,
    run_overfit_test: bool = True,
    overfit_steps: int = 50,
    diagnostic_interval: int = 100,
    run = None,
) -> None:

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
        lr=lr,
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
        "lr": lr,
        "adam_betas": adam_betas,
        "adam_weight_decay": adam_weight_decay,
        "adam_eps": adam_eps,
        "max_lr": max_lr,
        "min_lr": min_lr,
        "warmup_iters": warmup_iters,
        "lr_cutoff_iter": lr_cutoff_iter,
        "max_l2_norm": max_l2_norm,
        "num_iters": num_iters,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "device": str(device),
        "dtype": str(dtype),
        "eval_interval": eval_interval,
        # Derived metrics
        "num_parameters": sum(p.numel() for p in transformer.parameters()),
        "num_trainable_parameters": sum(
            p.numel() for p in transformer.parameters() if p.requires_grad
        ),
        "dataset_tokens": len(train_data),
        "tokens_per_batch": batch_size * max_seq_len,
        "head_dim": d_model // num_heads,
        "total_training_tokens": num_iters * batch_size * max_seq_len,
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
        run.config.update(config)


    #-----------------------------------------------------------#

    iteration = 0
    tokens_seen = 0
    best_val_ppl = float("inf")

    for epoch in range(num_epochs):

        for inputs, targets in get_batches(train_data, batch_size, max_seq_len, device, shuffle=True):

            if iteration >= num_iters:
                break 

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
            tokens_seen += targets.numel()

            # Calculate Loss & Accuracy
            loss = cross_entropy_loss(logits, targets)
            accuracy = (predictions == targets).float().mean()

            metrics = {
                    "train/loss": loss.item(),
                    "train/accuracy": accuracy.item(),
                    "train/lr": current_lr,
                    "tokens_seen": tokens_seen,
                    }

            # Compute Gradients & Step
            loss.backward()
            clip_grads(params=transformer.parameters(), max_l2_norm=max_l2_norm)
            optimizer.step()


            if (iteration + 1) % diagnostic_interval == 0:
                metrics.update(get_parameter_metrics(transformer))

            if (iteration + 1) % eval_interval == 0:

                val_metrics = validation_pass(transformer, val_data, batch_size, max_seq_len, device)
                metrics.update(val_metrics)
                
                aliases = [f"epoch-{epoch}", f"iter-{iteration}", "latest"]
                if val_metrics["val/perplexity"] < best_val_ppl:
                    best_val_ppl = val_metrics["val/perplexity"]
                    aliases.append("best")

                model_artifact = wandb.Artifact(
                    name=f"{project}-model-{run.id}",
                    type="model",
                    metadata={
                        "epoch": epoch,
                        "iteration": iteration,
                        "val_perplexity": val_metrics["val/perplexity"],
                        **config,
                    },
                )

                with model_artifact.new_file("checkpoint.pt", mode="wb") as f:
                    torch.save(
                        {
                            "iteration": iteration + 1,
                            "epoch": epoch,
                            "tokens_seen": tokens_seen,
                            "best_val_ppl": best_val_ppl,
                            "model_state_dict": transformer.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "config": config,
                            "torch_rng_state": torch.get_rng_state(),
                            "numpy_rng_state": np.random.get_state(),
                        },
                        f,
                    )

                run.log_artifact(model_artifact, aliases=aliases)

            run.log(
                    metrics,
                    step=iteration,
                )

            iteration += 1

        if iteration >= num_iters:
            break


def sweep_train():

    with wandb.init(
        project = project,
        entity = entity,
        config = DEFAULT_CONFIG
    ) as run:

        config = dict(run.config)


        torch.manual_seed(42)
        np.random.seed(42)

        training_run(
            **config,
            device = "mps",
            dtype = torch.float32,
            run = run
        )

# support checkpoint loading

# support hyperamrmter sweeps

# log norm of activations, model_weights, and gradients for exploding or vanishing


DEFAULT_CONFIG = {
    # Data
    "vocab_path": "vocab.pkl",
    "data_path": "data/tinystories_train.bin",
    "val_data_path": "data/tinystories_valid.bin",

    # Architecture
    "d_model": 128,
    "num_heads": 4,
    "theta": 10000.0,
    "d_ff": 352,
    "num_layers": 2,
    "max_seq_len": 64,

    # Optimizer
    "lr": 1e-3,
    "adam_betas": (0.9, 0.95),
    "adam_weight_decay": 0.1,
    "adam_eps": 1e-8,

    # Learning rate schedule
    "max_lr": 1e-3,
    "min_lr": 1e-4,
    "warmup_iters": 50,
    "lr_cutoff_iter": 1000,

    # Training
    "max_l2_norm": 1.0,
    "num_iters": 1000,
    "num_epochs": 1,
    "batch_size": 8,
    "eval_interval": 250,
    "diagnostic_interval": 100,

    # Sanity check
    "run_overfit_test": False,
    "overfit_steps": 500,
}


SWEEP_CONFIG = {
    "name": "tinystories-optimizer-sweep",

    "method": "random",

    "metric": {
        "name": "val/loss",
        "goal": "minimize",
    },

    "parameters": {

        "max_lr": {
            "distribution": "log_uniform_values",
            "min": 1e-4,
            "max": 3e-3,
        },

        "adam_weight_decay": {
            "values": [0.0, 0.01, 0.1],
        },

        "warmup_iters": {
            "values": [25, 50, 100],
        },

        "max_l2_norm": {
            "values": [0.5, 1.0, 2.0],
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
            count=10,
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