import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum
from collections.abc import Callable, Iterable
import math
from typing import Optional
import numpy as np

# SGD Optimizer
class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr = 1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"] # get the learning rate
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p] # Get state assocaited with p
                t = state.get("t", 0) # get iteration number froxm the state, or 0
                grad = p.grad.data # Get the gradient of the loss with respect to p
                p.data -= lr / math.sqrt(t + 1) * grad # update weight tensor in place
                state["t"] = t + 1
        return loss




# the weights track computations via the computation graph
# optimizer holds a reference to the weights 

# when we run "loss" we build on the computation grpah, loss is a tensor with that built up graph
#   it has grad_fn connecting it to the operations that produced it
# loss.backward() will actually traverse the graph and compute the grads with respect to each weight
#   it stores them in weights.grad
    # how? it sees that loss is derived from weights, and that weights is the "leaf / root" tensor, so it puts it there
# then op.step() runs, which holds the reference to weights, and uses its grads accordingly.



# tiny training loop
weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr = 1e2)

for t in range(100):
    opt.zero_grad()
    loss = (weights**2).mean()
    print(loss.cpu().item())
    loss.backward() # compute gradients as well
    opt.step()



# params: what to optimize
# lr, beta, eps et... how to optimize (hyperparameters)
# defaults: dictionary that Optimizer uses to associate theose hyperameters with the paramters
# self.state: a dictionary that maps paramter objects to their optimizer state
class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr = 1e-3, eps = 1e-8, betas = (0.9, 0.999), weight_decay = 0.01):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        beta_1, beta_2 = betas[0], betas[1]
        defaults = {"lr": lr, "eps": eps, "beta_1": beta_1, "beta_2": beta_2, "weight_decay": weight_decay}
        super().__init__(params, defaults)


    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            eps = group["eps"]
            beta_1 = group["beta_1"]
            beta_2 = group["beta_2"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]

                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["t"] = 0

                m = state["m"]
                v = state["v"]
                t = state["t"]
                t += 1
                grad = p.grad.data

                lr_t = lr * (math.sqrt(1 - (beta_2 ** t)) / (1 - (beta_1 ** t)))

                state["t"] = t

                # Apply weight decay
                p.data -= lr * weight_decay * p.data

                # Update first moment estimate
                state["m"] = beta_1 * m + (1 - beta_1) * grad

                # Update second moment estimate
                state["v"] = beta_2 * v + (1 - beta_2) * (grad ** 2)

                # Apply moment adjusted weight updates
                p.data -= lr_t * (state["m"] / (torch.sqrt(state["v"]) + eps))

        return loss


# scheduler: a function that takes the current step t + other parameters -> returns the learning rate for step t


"""
t: current iteration
a_max: maximum learning rate
a_min: the minimum (final) learning rate
T_w: the numer of warm_up iterations
T_c: t cutoff for the final stage of annealing (use t_min)
"""
def lr_cosine_schedule(t: int, a_max: float, a_min: float, T_w: int, T_c: int) -> float:

    if t < T_w:
        return (t / T_w ) * a_max
    elif T_w <= t and t <= T_c:
        return a_min + (1/2) * (1 + (math.cos((t - T_w) / (T_c - T_w) * math.pi)) ) * (a_max - a_min)
    else:
        return a_min


## Gradient Clipping
def clip_grads(params: list[nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None:

    valid_params = [param for param in params if param.grad is not None]
    if len(valid_params) < 1:
        return

    l2_norm = torch.sqrt(sum(torch.sum(param.grad ** 2) for param in valid_params))

    if l2_norm >= max_l2_norm:
        for param in valid_params:
            param.grad *= max_l2_norm / (l2_norm + eps)


def get_batch(x: np.ndarray, batch_size: int, context_length: int, device = None) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng()
    #idx = rng.choice(x.shape[0], size = batch_size, replace = False)

    starts = rng.integers(0, len(x) - context_length, size = batch_size)

    input_indices = starts[:, None] + np.arange(context_length)
    target_indices = input_indices + 1

    input = torch.tensor(x[input_indices], dtype = torch.long, device = device) 
    target = torch.tensor(x[target_indices], dtype = torch.long, device = device)

    return input, target

def batch_generator(
    data,
    batch_size: int,
    context_length: int,
    device = None,
    shuffle: bool = True,
    infinite: bool = False
):
    starts = np.arange(0, len(data) - context_length, context_length)

    while True:
        if shuffle:
            np.random.shuffle(starts)

        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i: i + batch_size]

            indices = (
                batch_starts[:, None] + np.arange(context_length)
            )

            inputs = data[indices]
            targets = data[indices + 1]

            inputs = torch.tensor(inputs, dtype = torch.long, device = device)

            targets = torch.tensor(targets, dtype = torch.long, device = device)

            yield inputs, targets

        if not infinite:
            break



def save_checkpoint(model: nn.Module, optimizer: torch.optim.Optimizer, iteration: int, out):

    model_state = model.state_dict()
    optim_state = optimizer.state_dict()

    state_dict = {"model_state": model_state, "optimizer_state": optim_state, "iteration": iteration}


    torch.save(state_dict, out)

def load_checkpoint(src, model: nn.Module, optimizer: torch.optim.Optimizer) -> int:

    state_dict = torch.load(src)

    model.load_state_dict(state_dict = state_dict["model_state"])
    optimizer.load_state_dict(state_dict = state_dict["optimizer_state"])

    return state_dict["iteration"]


def cross_entropy_loss(predicted_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:

    # numerical stability 
    pred = predicted_logits - torch.amax(predicted_logits, dim = -1, keepdim = True)

    # # raise e by everything 
    # pred = torch.e ** pred

    negative_logits = -torch.gather(pred, dim = -1, index = targets.unsqueeze(-1))

    per_seq_loss = negative_logits +  torch.log(torch.sum(torch.exp(pred), dim = -1, keepdim = True))

    # average across batches

    return torch.mean(per_seq_loss)



        