"""Modelos temporales ligeros (PyTorch) para secuencias (B, T, F) alineadas por el final (padding a la izquierda).

TemporalNet: proyeccion -> bloques TCN dilatados (campo receptivo ~1-2 s a 30 fps) -> Transformer encoder (2 capas)
-> atencion temporal (pooling aprendido, mas peso a los frames previos al tocado) -> cabeza de clasificacion.
Pequeno a proposito: ~200-400k parametros; con 25k clips se entrena en minutos en GPU y evita sobreajustar.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as Fn


class TCNBlock(nn.Module):
    def __init__(self, d, k=3, dilation=1, p=0.1):
        super().__init__()
        pad = (k - 1) * dilation
        self.conv1 = nn.Conv1d(d, d, k, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(d, d, k, padding=pad, dilation=dilation)
        self.norm = nn.LayerNorm(d); self.drop = nn.Dropout(p); self.pad = pad

    def forward(self, x):                       # x: (B, T, d)
        y = x.transpose(1, 2)
        y = Fn.gelu(self.conv1(y)[..., : -self.pad] if self.pad else self.conv1(y))   # causal: solo pasado
        y = self.conv2(y)[..., : -self.pad] if self.pad else self.conv2(y)
        return self.norm(x + self.drop(y.transpose(1, 2)))


class TemporalNet(nn.Module):
    """aux_heads (opcional, {nombre: n_clases}): cabezas auxiliares lineales sobre el embedding agrupado z (multi-tarea con
    etiquetas debiles, ver aux_targets.py). Se crean DESPUES del resto de modulos, asi la inicializacion de los pesos
    principales (misma semilla) es identica con o sin cabezas; sin aux_heads el state_dict no cambia."""
    def __init__(self, n_features: int, d: int = 96, n_classes: int = 2, tcn_dilations=(1, 2, 4, 8), n_tf_layers: int = 2,
                 n_heads: int = 4, dropout: float = 0.15, aux_heads: dict | None = None):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(n_features), nn.Linear(n_features, d), nn.GELU())
        self.tcn = nn.ModuleList([TCNBlock(d, 3, dl, dropout) for dl in tcn_dilations])
        enc = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, n_tf_layers, enable_nested_tensor=False)
        self.pos = nn.Parameter(torch.zeros(1, 256, d))
        self.att = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))
        self.aux_heads = {str(k): int(v) for k, v in (aux_heads or {}).items()}
        self.n_features, self.d_model = n_features, d
        if self.aux_heads:
            self.aux = nn.ModuleDict({k: nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n)) for k, n in self.aux_heads.items()})
            self.model_kw = {"aux_heads": dict(self.aux_heads)}

    def embed(self, x, mask):                   # -> (z (B, d), w (B, T))
        B, T, _ = x.shape
        # guard: una secuencia sin ningun frame valido daria NaN (softmax sobre -inf); se habilita su ultimo frame
        empty = mask.sum(1) < 0.5
        if empty.any():
            mask = mask.clone(); mask[empty, -1] = 1.0
        h = self.inp(x)
        for blk in self.tcn:
            h = blk(h)
        h = h + self.pos[:, -T:] if T <= self.pos.shape[1] else h
        h = self.tf(h, src_key_padding_mask=(mask < 0.5))
        a = self.att(h).squeeze(-1).masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(a, dim=1)             # atencion temporal: que frames pesan en la decision
        z = (w.unsqueeze(-1) * h).sum(1)
        return z, w

    def forward(self, x, mask, return_aux: bool = False):   # x (B, T, F); mask (B, T) 1 = frame valido
        z, w = self.embed(x, mask)
        logits = self.head(z)
        if return_aux:
            aux = {k: m(z) for k, m in self.aux.items()} if self.aux_heads else {}
            return logits, w, aux
        return logits, w


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
