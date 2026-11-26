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
from src.transformer import Transformer
from src.optimization import AdamW, lr_cosine_schedule, clip_grads, get_batch, get_batches, save_checkpoint, load_checkpoint, cross_entropy_loss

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
) -> None:

    train_data = np.memmap(data_path, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_data_path, dtype=np.uint16, mode="r")
    with open(vocab_path, "rb") as f:
        vocab, merges = pickle.load(f)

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

    with wandb.init(entity=entity, project=project, config=config) as run:

        iteration = 0
        best_val_ppl = float("inf")

        for epoch in range(num_epochs):

            for input, targets in get_batches(train_data, batch_size, max_seq_len, device, shuffle=True):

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
                logits = transformer(input)
                predictions = logits.argmax(dim=-1)

                # Calculate Loss & Accuracy
                loss = cross_entropy_loss(logits, targets)
                accuracy = (predictions == targets).float().mean()

                run.log(
                    {
                        "train/loss": loss.item(),
                        "train/accuracy": accuracy.item(),
                        "train/lr": current_lr,
                        "tokens_seen": (iteration + 1) * batch_size * max_seq_len,
                    },
                    step=iteration,
                )

                # Compute Gradients & Step
                loss.backward()
                clip_grads(params=transformer.parameters(), max_l2_norm=max_l2_norm)
                optimizer.step()

                if (iteration + 1) % eval_interval == 0:

                    val_metrics = validation_pass(transformer, val_data, batch_size, max_seq_len, device)
                    run.log(val_metrics, step=iteration)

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
                                "iteration": iteration,
                                "epoch": epoch,
                                "model_state_dict": transformer.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "val_perplexity": val_metrics["val/perplexity"],
                            },
                            f,
                        )

                    run.log_artifact(model_artifact, aliases=aliases)

                iteration += 1
