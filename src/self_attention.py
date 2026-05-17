import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

class MultiHeadSelfAttention(nn.Module):

    def __init__(self, d_model=64, num_heads=4):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = self.d_model // self.num_heads
        self.q_proj = nn.Linear(d_model, d_model , bias = True )
        self.k_proj = nn.Linear(d_model, d_model , bias = True )
        self.v_proj = nn.Linear(d_model, d_model , bias = True )
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.last_attn = None  # (B, H, S, S)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, S, d_model) -> (B, S, d_model)"""
        B, S, D = x.shape
        assert D == self.d_model

        Q = self.q_proj(x)
        Q = Q.view(B,S,self.num_heads, self.d_head).transpose(1,2)
        K = self.k_proj(x)
        K = K.view(B,S,self.num_heads, self.d_head).transpose(1,2)
        V = self.v_proj(x)
        V = V.view(B,S,self.num_heads, self.d_head).transpose(1,2)

        scores = (1/sqrt(self.d_head))*Q@(K.transpose(2,3))
        
        sft = nn.Softmax(dim=-1)
        A = sft(scores)
        self.last_attn = A

        context = A@V
        context = context.transpose(1,2).contiguous().view(B, S, self.d_model)
        out = self.out_proj(context)

        return out
