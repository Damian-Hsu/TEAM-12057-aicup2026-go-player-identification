"""Source-normalized standalone human retrieval projection."""
import math
import torch
from torch import nn


class RetrievalHead(nn.Module):
    def __init__(self,input_width,width,shift):
        super().__init__()
        self.shift=nn.Parameter(shift.clone())
        self.net=nn.Linear(input_width,width)
        self.log_tau=nn.Parameter(torch.tensor(math.log(20.)))

    def forward(self,x,white):
        return nn.functional.normalize(self.net(x-white[:,None]*self.shift),dim=1)


def sets(embeddings):
    return nn.functional.normalize(embeddings.mean(1),dim=1)
