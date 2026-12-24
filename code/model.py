"""Shared backbone and original weighted alternative layers."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, LayerNorm, ReLU, Dropout, ModuleList
from torch_geometric.nn import GCNConv
from torch_geometric.utils import softmax

class ImprovedGCN1(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout_rate=0.5):
        super().__init__()
        self.input_proj = Linear(input_dim, hidden_dim)
        self.input_norm = LayerNorm(hidden_dim)
        self.relu = ReLU(); self.dropout = Dropout(dropout_rate)
        self.gcn_layers = ModuleList([GCNConv(hidden_dim, hidden_dim, flow="target_to_source") for _ in range(num_layers)])
        self.norm_layers = ModuleList([LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.out_norm = LayerNorm(hidden_dim); self.out_proj = Linear(hidden_dim, output_dim)
    def forward(self, x, edge_index, edge_weight=None):
        x = self.input_proj(x); x = self.input_norm(x); x = self.relu(x); x = self.dropout(x)
        for gcn, norm in zip(self.gcn_layers, self.norm_layers):
            residual = x
            x = gcn(x, edge_index, edge_weight=edge_weight)
            x = norm(x); x = self.relu(x + residual); x = self.dropout(x)
        x = self.out_norm(x); self.embedding = x.detach(); x = self.out_proj(x)
        return x

class WeightedLayer(nn.Module):
    def __init__(self,h,kind):
        super().__init__(); self.kind=kind; self.lin=Linear(h,h); self.root=Linear(h,h)
        if kind=='GAT': self.att=Linear(2*h,1,bias=False)
    def forward(self,x,edge_index,edge_weight=None):
        i,j=edge_index; w=x.new_ones(i.numel()) if edge_weight is None else edge_weight.to(x.dtype)
        z=self.lin(x)
        if self.kind=='GAT':
            i=torch.cat([i,torch.arange(len(x),device=x.device)]); j=torch.cat([j,torch.arange(len(x),device=x.device)])
            w=torch.cat([w,x.new_ones(len(x))]); logits=F.leaky_relu(self.att(torch.cat([z[i],z[j]],1)).flatten(),.2)
            # Positive gated attention, including self loops.
            q=softmax(logits,i,num_nodes=len(x))*w
        else: q=w
        den=x.new_zeros(len(x)).index_add(0,i,q).clamp_min(1e-8)
        out=z.new_zeros(z.shape).index_add(0,i,z[j]*(q/den[i])[:,None])
        return out if self.kind=='GAT' else out+self.root(x)
