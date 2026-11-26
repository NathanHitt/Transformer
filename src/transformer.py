import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum
from collections.abc import Callable, Iterable
import math
from typing import Optional

# 3.3.2 Linear Module
# implements y = Wx

class LinearModel(nn.Module):
    def __init__(self, in_features, out_features, device = None, dtype = None) -> None:
        super().__init__()
        self.W = nn.Parameter(
            torch.empty(out_features, in_features, device = device, dtype=dtype)
        )
        std_dev = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.W, mean = 0.0, std = std_dev, a = -3 * std_dev, b = 3 * std_dev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        # standard
        # y = self.W @ x

        # batch size compatible einops
        return einsum(self.W, x, "out_f in_f, ... in_f -> ... out_f")

# 3.3.3 Embedding Module

class EmbeddingModel(nn.Module):
    def __init__(self, num_embeddings,  embedding_dim, device = None, dtype = None) -> None:
        super().__init__()
        self.embedding_matrix = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device = device, dtype=dtype))

        nn.init.trunc_normal_(self.embedding_matrix, mean = 0, std = 1, a = -3, b = 3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:

        return self.embedding_matrix[token_ids, :]


# 3.4 Pre-norm Transformer Block

## 3.4.1 Root Mean Square Layer Normalization

class RMSNormModel(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device = None, dtype = None) -> None:
        super().__init__()
        self.d_model = d_model
        self.gain_vector = nn.Parameter(torch.ones(d_model, device = device, dtype = dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        gain_vector = self.gain_vector.to(torch.float32)

        rms_vect = torch.sqrt(torch.mean(torch.square(x) + self.eps, dim = -1, keepdim= True)) 
        result = (x / rms_vect) * gain_vector

        return result.to(in_dtype)

## 3.4.2 Position-Wise Feed-forward Network

class SwiGLU_FFN(nn.Module):
    def __init__(self, d_model: int, d_ff = None, device = None, dtype = None) -> None:
        super().__init__()

        self.d_model = d_model
        if d_ff is None:
            self.d_ff = ((8 * d_model) // 3 >> 6) << 6
        else:
            self.d_ff = d_ff
        std_dev = math.sqrt(2 / (d_model + self.d_ff))

        self.W1 = nn.Parameter(torch.empty(self.d_ff, self.d_model, device = device, dtype = dtype))
        nn.init.trunc_normal_(self.W1, mean = 0.0, std = std_dev, a = -3 * std_dev, b = 3 * std_dev)

        self.W3 = nn.Parameter(torch.empty(self.d_ff, self.d_model, device = device, dtype = dtype))
        nn.init.trunc_normal_(self.W3, mean = 0.0, std = std_dev, a = -3 * std_dev, b = 3 * std_dev)

        self.W2 = nn.Parameter(torch.empty(self.d_model, self.d_ff, device = device, dtype = dtype))
        nn.init.trunc_normal_(self.W2, mean = 0.0, std = std_dev, a = -3 * std_dev, b = 3 * std_dev)




    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d_model = x.shape[-1]
        d_ff = ((8 * d_model) // 3 >> 6) << 6

        W1_x = einsum(self.W1, x, "d_ff d_model, ... d_model -> ... d_ff") 
        SiLU = W1_x * torch.sigmoid(W1_x)

        W3_x = einsum(self.W3, x, "d_ff d_model, ... d_model -> ... d_ff")

        inner = SiLU * W3_x

        return einsum(self.W2, inner, "d_model d_ff, ... d_ff -> ... d_model")

## 3.4.3 Relative Positional Embeddings

class RoPE(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device = None):
        super().__init__()

        self.theta = theta # constant
        self.d_k = d_k # dimension of query and key vectors
        self.max_seq_len = max_seq_len # maximum sequence length in the input
        self.device = device


        num_groups = self.d_k // 2
        
        def compute_angle(i, k):
            return i / (self.theta ** ((2 * k - 2) / self.d_k) )

        k_indexes = torch.arange(1, num_groups + 1, device = device).unsqueeze(0)
        i_indexes = torch.arange(0, self.max_seq_len, device= device).unsqueeze(1)

        angles = compute_angle(i_indexes, k_indexes)

        # build cosine angle lookup table
        self.register_buffer('cos_angles', torch.cos(angles), persistent = False)

        # build sin angle lookup table
        self.register_buffer('sin_angles', torch.sin(angles), persistent = False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:

        # use positions vector to index into the cos and sin tables
        cos_slice = self.cos_angles[token_positions, :]
        sin_slice = self.sin_angles[token_positions, : ]

        # break up the x tensor into k_groups
        X = rearrange(x, "... (b c) -> ... b c", c = 2)

        # convert the last one to column
        cos_slice = cos_slice.unsqueeze(-1)
        sin_slice = sin_slice.unsqueeze(-1)

        cos_next = X * cos_slice
        sin_next = X * sin_slice

        # reverse order of last dimension: 
        sin_next = torch.flip(sin_next, dims = (-1,))

        # convert to negative
        sin_next[..., :, 0] *= -1

        rotated_k_groups = cos_next + sin_next

        # then flatten? 

        rotated_x = torch.flatten(rotated_k_groups, start_dim = -2)

        return rotated_x

def softmax(tensor: torch.Tensor, i: int) -> torch.Tensor:

    # get largest element in dimension i
    max_val, _ = torch.max(tensor, dim = i, keepdim = True)

    # numerical stability trick, subtract max from all elements
    tensor = tensor - max_val

    tensor = torch.exp(tensor)

    summed = torch.sum(tensor, dim = i, keepdim = True)

    tensor = tensor / summed
    return tensor

def scaled_dot_product_attention(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
    # n_tokens : number of queries (rows) in the queries matrix
    # m_tokens: number of keys (rows) in the keys matrix

    # Compute the normalized attention matrix
    A = einsum(queries, keys, "... n_tokens d_k, ... m_tokens d_k -> ... n_tokens m_tokens") / math.sqrt(queries.shape[-1])

    # Optionally apply mask
    if mask is not None:
        A = A.masked_fill(~mask, -torch.inf)

    # Apply softmax
    A = softmax(A, i = A.ndim - 1)

    return einsum(A, values, "... n_tokens m_tokens, ... m_tokens d_v -> ... n_tokens d_v")


class Causal_Multihead_Self_Attention(nn.Module): 

    def __init__(self, d_model: int, num_heads: int, theta: float, max_seq_len = 1000, device = None, dtype = None):
        super().__init__()


        if not math.isclose(math.fmod(d_model, num_heads), 0.0, abs_tol = 1e-9):
            raise ValueError("d_model is not evenly divisible by num_heads!")

        if not math.isclose(math.fmod(d_model // num_heads, 2), 0.0, abs_tol = 1e-9):
            raise ValueError("d_k must be even - RoPe rotates pairso f coordinates!")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_v = self.d_k
        self.device = device

        std_dev = math.sqrt(2 / (d_model + d_model) )

        self.W_q = nn.Parameter(torch.empty(self.d_model, self.d_k * num_heads, device = device, dtype = dtype))
        nn.init.trunc_normal_(self.W_q, mean = 0, std = std_dev, a = -3 * std_dev, b = 3 * std_dev)

        self.W_k = nn.Parameter(torch.empty(self.d_model, self.d_k * num_heads, device = device, dtype = dtype))
        nn.init.trunc_normal_(self.W_k, mean = 0, std = std_dev, a = -3 * std_dev, b = 3 * std_dev)

        self.W_v = nn.Parameter(torch.empty(self.d_model, self.d_v * num_heads, device = device, dtype = dtype))
        nn.init.trunc_normal_(self.W_v, mean = 0, std = std_dev, a = -3 * std_dev, b = 3 * std_dev)

        self.W_o = nn.Parameter(torch.empty(self.d_model, self.d_v * num_heads, device = device, dtype = dtype))
        nn.init.trunc_normal_(self.W_o, mean = 0, std = std_dev, a = -3 * std_dev, b = 3 * std_dev)

        self.rope = RoPE(theta=theta, d_k = self.d_k, max_seq_len=max_seq_len, device = device)


    def forward(self, x: torch.Tensor, useRope = False, token_positions = None) -> torch.Tensor:
        # my convention is backwards: d_in by d_out, should switch this at some point 
        # x: batch, seq_len, d_model
        # theta: RoPE hyperapatemer constant 

        Q = einsum(x, self.W_q, "... seq_len d_model, d_model d_k -> ... seq_len d_k")
        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", d_k = self.d_k, num_heads = self.num_heads)

        K = einsum(x, self.W_k, "... seq_len d_model, d_model d_k -> ... seq_len d_k")
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", d_k = self.d_k, num_heads = self.num_heads)

        V = einsum(x, self.W_v, "... seq_len d_model, d_model d_v -> ... seq_len d_v")
        V = rearrange(V, "... seq_len (num_heads d_v) -> ... num_heads seq_len d_v", d_v = self.d_v, num_heads = self.num_heads)

        # Apply RoPE to Query and Key
        if useRope:
            Q_rotated = self.rope(Q, token_positions)

            K_rotated = self.rope(K, token_positions)
        else:
            Q_rotated = Q
            K_rotated = K

        mask = torch.tril(torch.ones(Q.shape[-2], K.shape[-2], dtype = torch.bool, device=Q.device))

        # (batch, heads, tokens, dv)
        attention = scaled_dot_product_attention(queries=Q_rotated, keys= K_rotated, values = V, mask = mask)

        # (batch, tokens heads * dv)
        attention = rearrange(attention, "... num_heads seq_len dv -> ... seq_len (num_heads dv)")

        return einsum(attention, self.W_o, "... seq_len d_input, d_input d_model -> ... seq_len d_model")

class TransfomerBlock(nn.Module):

    def __init__(self, d_model: int, num_heads: int, d_ff: int, theta: float, max_seq_len: int, device = None, dtype = None):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.device = device

        self.causal_mha = Causal_Multihead_Self_Attention(d_model = d_model, num_heads=num_heads, theta = theta, max_seq_len = max_seq_len, device = device, dtype = dtype)
        self.norm_1 = RMSNormModel(d_model = d_model, device = device, dtype = dtype)
        self.norm_2 = RMSNormModel(d_model = d_model, device = device, dtype = dtype)
        self.ffn = SwiGLU_FFN(d_model = d_model, d_ff=self.d_ff, device=device, dtype=dtype)



    def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None) -> torch.Tensor:
        if token_positions is None:
            token_positions = torch.arange(x.shape[-2], device = x.device)

        # sublayer 1 (Causal MHA)

        x_norm = self.norm_1(x)
        attention = self.causal_mha(x=x_norm, useRope=True, token_positions=token_positions)
        x = x + attention

        # sublayer 2 (Feed Forward)

        x_norm = self.norm_2(x)
        ffn_output = self.ffn(x_norm)

        x = x + ffn_output

        return x


class Transformer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, theta: float, vocab_size: int, d_ff: int, num_layers: int, max_seq_len: int = 1000, device = None, dtype = None):
        super().__init__()
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.theta = theta
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype
        self.d_ff = d_ff


        self.embedding = EmbeddingModel(num_embeddings=vocab_size, embedding_dim=d_model, device = device, dtype = dtype)

        transformers = []
        for _ in range(num_layers):
            layer = TransfomerBlock(d_model = d_model, num_heads=num_heads, d_ff = d_ff, theta = theta, max_seq_len=max_seq_len, device = device, dtype = dtype)
            transformers.append(layer)

        self.transformer_layers = nn.Sequential(*transformers)

        self.post_norm = RMSNormModel(d_model = d_model, device = device, dtype = dtype)

        self.linear = LinearModel(in_features=d_model, out_features = vocab_size, device = device, dtype=dtype)

            
    def forward(self, token_ids: torch.Tensor):

        embeddings = self.embedding(token_ids)
        residuals = self.transformer_layers(embeddings)
        post_norm_residuals = self.post_norm(residuals)
        unembedding = self.linear(post_norm_residuals)

        return unembedding











            









        



        








        


    












        









    