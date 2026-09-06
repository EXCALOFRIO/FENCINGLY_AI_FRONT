"""Zoo de arquitecturas ligeras (< 400k parametros) compatibles con fencingly_v2.train:

    model = build_model(name, n_features, names=None, d=96, dropout=0.15, ...)
    logits, att = model(x, mask)        # x (B, T, F) alineado por el FINAL (padding a la izquierda); mask (B, T) 1 = valido
                                        # logits (B, n_classes); att (B, T) pesos de atencion temporal (suma 1, 0 en el padding)

Modelos:
  * temporalnet      : el del repo (fencingly_v2.models.TemporalNet), registrado si el paquete esta en el path.
  * conformer_lite   : bloques Conformer (FFN/2 -> MHSA con mascara -> modulo conv depthwise -> FFN/2), pooling por atencion.
  * two_stream       : TwoStreamInteraction: encoder compartido (siamese) por tirador sobre las columnas L_/R_ + rama de
                       pareja/contexto (dist, contacto, luces, audio) + fusion cruzada por atencion (L<->R) + Transformer.
                       Necesita `names` (nombres de columnas de dataset.to_features) para separar las columnas.
  * s4d_lite         : capas S4D (SSM diagonal, Gu et al. 2022) en PyTorch puro: kernel Vandermonde + convolucion por FFT.
  * mamba_min        : bloque Mamba minimo (S6 selectivo) con scan secuencial en PyTorch puro (T~90: viable en CPU).
  * gru              : GRU bidireccional + pooling por atencion (baseline clasico).

Convenciones compartidas con TemporalNet: guardia contra mascara vacia (habilita el ultimo frame), LayerNorm de entrada
por frame (opcional: `input_norm=False` la quita; ver agents/ssl_multitask sobre la degeneracion de IG con LN de entrada),
pooling por atencion enmascarada como salida `att`.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .models import TemporalNet, count_params


# ----------------------------------------------------------------------------------------------- utilidades comunes
def _fix_empty_mask(mask: torch.Tensor) -> torch.Tensor:
    """Una secuencia sin frames validos daria NaN en el softmax: se habilita su ultimo frame (igual que TemporalNet)."""
    empty = mask.sum(1) < 0.5
    if empty.any():
        mask = mask.clone(); mask[empty, -1] = 1.0
    return mask


class AttnPool(nn.Module):
    """Pooling temporal por atencion enmascarada: devuelve (z (B,d), w (B,T))."""
    def __init__(self, d: int):
        super().__init__()
        self.att = nn.Linear(d, 1)

    def forward(self, h, mask):
        a = self.att(h).squeeze(-1).masked_fill(mask < 0.5, -1e4)
        w = torch.softmax(a, dim=1)
        return (w.unsqueeze(-1) * h).sum(1), w


class InputProj(nn.Module):
    def __init__(self, n_features: int, d: int, input_norm: bool = True):
        super().__init__()
        layers = [nn.LayerNorm(n_features)] if input_norm else []
        layers += [nn.Linear(n_features, d), nn.GELU()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _sinusoid(T: int, d: int, device) -> torch.Tensor:
    pos = torch.arange(T, device=device).float().unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div[: (d + 1) // 2][: pe[:, 1::2].shape[1]])
    return pe


# ======================================================================================================= (a) Conformer
class ConvModule(nn.Module):
    """Modulo convolucional del Conformer: LN -> pointwise (2d) -> GLU -> depthwise k -> norm -> SiLU -> pointwise -> drop."""
    def __init__(self, d: int, k: int = 7, p: float = 0.1, causal: bool = False):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, k, padding=0, groups=d)
        self.norm = nn.GroupNorm(1, d)            # BatchNorm del original -> GroupNorm(1) (independiente del lote, mascara-friendly)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(p)
        self.k, self.causal = k, causal

    def forward(self, x, mask):                     # x (B,T,d)
        y = self.ln(x) * mask.unsqueeze(-1)         # el padding no aporta al vecindario de la conv
        y = Fn.glu(self.pw1(y.transpose(1, 2)), dim=1)
        pad = (self.k - 1, 0) if self.causal else ((self.k - 1) // 2, self.k - 1 - (self.k - 1) // 2)
        y = self.dw(Fn.pad(y, pad))
        y = self.pw2(Fn.silu(self.norm(y)))
        return self.drop(y.transpose(1, 2))


class ConformerBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, ff_mult: int = 2, k: int = 7, p: float = 0.1, causal: bool = False):
        super().__init__()
        self.ff1 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff_mult * d), nn.SiLU(), nn.Dropout(p), nn.Linear(ff_mult * d, d), nn.Dropout(p))
        self.ln_att = nn.LayerNorm(d)
        self.mha = nn.MultiheadAttention(d, n_heads, dropout=p, batch_first=True)
        self.drop = nn.Dropout(p)
        self.conv = ConvModule(d, k, p, causal)
        self.ff2 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff_mult * d), nn.SiLU(), nn.Dropout(p), nn.Linear(ff_mult * d, d), nn.Dropout(p))
        self.ln_out = nn.LayerNorm(d)

    def forward(self, x, mask):
        x = x + 0.5 * self.ff1(x)
        h = self.ln_att(x)
        a, _ = self.mha(h, h, h, key_padding_mask=(mask < 0.5), need_weights=False)
        x = x + self.drop(a)
        x = x + self.conv(x, mask)
        x = x + 0.5 * self.ff2(x)
        return self.ln_out(x)


class ConformerLite(nn.Module):
    """Conformer (Gulati et al. 2020) reducido: d=96, 2 bloques, FFN x2, conv depthwise k=7 -> ~290k parametros."""
    def __init__(self, n_features: int, d: int = 96, n_classes: int = 2, n_blocks: int = 2, n_heads: int = 4, ff_mult: int = 2,
                 kernel: int = 7, dropout: float = 0.15, causal_conv: bool = False, input_norm: bool = True, names=None, **_):
        super().__init__()
        self.inp = InputProj(n_features, d, input_norm)
        self.pos = nn.Parameter(torch.zeros(1, 256, d))
        self.blocks = nn.ModuleList([ConformerBlock(d, n_heads, ff_mult, kernel, dropout, causal_conv) for _ in range(n_blocks)])
        self.pool = AttnPool(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x, mask):
        B, T, _ = x.shape
        mask = _fix_empty_mask(mask)
        h = self.inp(x)
        if T <= self.pos.shape[1]:
            h = h + self.pos[:, -T:]                # alineado por el final, como TemporalNet
        for blk in self.blocks:
            h = blk(h, mask)
        z, w = self.pool(h, mask)
        return self.head(z), w


# ============================================================================================ (b) dos ramas + interaccion
class TCNBlockNC(nn.Module):
    """Bloque TCN residual (no causal: la ventana completa esta disponible offline) con dilatacion."""
    def __init__(self, d: int, k: int = 3, dilation: int = 1, p: float = 0.1):
        super().__init__()
        pad = (k - 1) * dilation // 2
        self.conv1 = nn.Conv1d(d, d, k, padding=pad, dilation=dilation)
        self.conv2 = nn.Conv1d(d, d, k, padding=pad, dilation=dilation)
        self.norm = nn.LayerNorm(d); self.drop = nn.Dropout(p)

    def forward(self, x, mask):
        y = (x * mask.unsqueeze(-1)).transpose(1, 2)
        y = self.conv2(Fn.gelu(self.conv1(y)))
        return self.norm(x + self.drop(y.transpose(1, 2)))


def split_columns(names: list[str]) -> tuple[list[int], list[int], list[int]]:
    """Indices de columnas del tirador izquierdo (L_*), derecho (R_*) y de pareja/contexto (el resto)."""
    L = [i for i, n in enumerate(names) if n.startswith("L_")]
    R = [i for i, n in enumerate(names) if n.startswith("R_")]
    P = [i for i, n in enumerate(names) if not (n.startswith("L_") or n.startswith("R_"))]
    if not L or not R or len(L) != len(R):
        raise ValueError(f"names no separables en L_/R_ (L={len(L)}, R={len(R)}); se necesitan los nombres de dataset.to_features")
    return L, R, P


class TwoStreamInteraction(nn.Module):
    """Dos tiradores + pareja.

    * Encoder por tirador COMPARTIDO (siamese; los rasgos ya estan en vista canonica 'mirando a +x', asi que el mismo
      encoder sirve para ambos) + embedding de lado (L/R). Opcional `share_fencer=False` para dos encoders.
    * Rama de pareja/contexto: dist, dist_v, min_wrist_dist, contact_proxy, ctx_*, audio_* (TCN estrecha).
    * Interaccion: atencion cruzada L->R y R->L (cada tirador 'mira' la secuencia del rival) + la pareja se suma a ambas.
    * Fusion: concat(hL, hR, hP) -> Linear(d) -> 1 capa Transformer -> pooling por atencion -> cabeza.
    Si no se pasa `names`, se asume el layout de features.py: 21 L_ + 21 R_ + resto (F - 42) de pareja/contexto.
    """
    def __init__(self, n_features: int, d: int = 96, n_classes: int = 2, names: list[str] | None = None, d_f: int = 64, d_p: int = 32,
                 n_heads: int = 4, dropout: float = 0.15, share_fencer: bool = True, tcn_dilations=(1, 2, 4), input_norm: bool = True, **_):
        super().__init__()
        if names is not None:
            assert len(names) == n_features, (len(names), n_features)
            L, R, P = split_columns(list(names))
        else:
            nf = 21 if n_features >= 46 else (n_features - 4) // 2
            L, R, P = list(range(nf)), list(range(nf, 2 * nf)), list(range(2 * nf, n_features))
        self.register_buffer("idx_L", torch.tensor(L, dtype=torch.long))
        self.register_buffer("idx_R", torch.tensor(R, dtype=torch.long))
        self.register_buffer("idx_P", torch.tensor(P, dtype=torch.long))
        n_f, n_p = len(L), max(len(P), 1)
        self.share = share_fencer
        mk_f = lambda: nn.ModuleDict({"inp": InputProj(n_f, d_f, input_norm),
                                      "tcn": nn.ModuleList([TCNBlockNC(d_f, 3, dl, dropout) for dl in tcn_dilations])})
        self.enc_L = mk_f(); self.enc_R = self.enc_L if share_fencer else mk_f()
        self.side = nn.Parameter(torch.zeros(2, 1, 1, d_f))        # embedding de lado
        self.enc_P = nn.ModuleDict({"inp": InputProj(n_p, d_p, input_norm),
                                    "tcn": nn.ModuleList([TCNBlockNC(d_p, 3, dl, dropout) for dl in tcn_dilations[:2]])})
        self.p_to_f = nn.Linear(d_p, d_f)
        self.x_LR = nn.MultiheadAttention(d_f, n_heads, dropout=dropout, batch_first=True)   # L consulta a R
        self.x_RL = nn.MultiheadAttention(d_f, n_heads, dropout=dropout, batch_first=True)   # R consulta a L
        self.ln_L = nn.LayerNorm(d_f); self.ln_R = nn.LayerNorm(d_f)
        self.fuse = nn.Sequential(nn.Linear(2 * d_f + d_p, d), nn.GELU(), nn.Dropout(dropout))
        self.pos = nn.Parameter(torch.zeros(1, 256, d))
        enc = nn.TransformerEncoderLayer(d, n_heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, 1, enable_nested_tensor=False)
        self.pool = AttnPool(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))

    def _enc(self, enc, x, mask, side: int | None = None):
        h = enc["inp"](x)
        if side is not None:
            h = h + self.side[side]
        for blk in enc["tcn"]:
            h = blk(h, mask)
        return h

    def forward(self, x, mask):
        B, T, _ = x.shape
        mask = _fix_empty_mask(mask); kpm = mask < 0.5
        hL = self._enc(self.enc_L, x[..., self.idx_L], mask, 0)
        hR = self._enc(self.enc_R, x[..., self.idx_R], mask, 1)
        xP = x[..., self.idx_P] if self.idx_P.numel() else torch.zeros(B, T, 1, device=x.device, dtype=x.dtype)
        hP = self._enc(self.enc_P, xP, mask)
        ctx = self.p_to_f(hP)
        qL, qR = hL + ctx, hR + ctx
        aL, _ = self.x_LR(qL, hR, hR, key_padding_mask=kpm, need_weights=False)   # que hace el rival cuando yo hago esto
        aR, _ = self.x_RL(qR, hL, hL, key_padding_mask=kpm, need_weights=False)
        hL = self.ln_L(hL + aL); hR = self.ln_R(hR + aR)
        h = self.fuse(torch.cat([hL, hR, hP], dim=-1))
        if T <= self.pos.shape[1]:
            h = h + self.pos[:, -T:]
        h = self.tf(h, src_key_padding_mask=kpm)
        z, w = self.pool(h, mask)
        return self.head(z), w


# ====================================================================================================== (c1) S4D lite
class S4DKernel(nn.Module):
    """Kernel de convolucion de un SSM diagonal (S4D-Lin, Gu et al. 2022; version minima de state-spaces/s4/models/s4/s4d.py).
    Parametros: dt por canal (log), A = -exp(log_A_real) + i*A_imag, C complejo. Discretizacion ZOH. Sin kernels CUDA."""
    def __init__(self, d: int, N: int = 32, dt_min: float = 0.001, dt_max: float = 0.1):
        super().__init__()
        H = d
        self.log_dt = nn.Parameter(torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        C = torch.randn(H, N // 2, dtype=torch.cfloat)
        self.C = nn.Parameter(torch.view_as_real(C))
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(H, N // 2)))
        self.A_imag = nn.Parameter(math.pi * torch.arange(N // 2).float().repeat(H, 1))

    def forward(self, L: int) -> torch.Tensor:                 # (H, L) kernel real
        dt = torch.exp(self.log_dt)                            # (H)
        C = torch.view_as_complex(self.C)                      # (H, N/2)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag     # (H, N/2)
        dtA = A * dt.unsqueeze(-1)                             # (H, N/2)
        K = dtA.unsqueeze(-1) * torch.arange(L, device=A.device)   # (H, N/2, L)
        C = C * (torch.exp(dtA) - 1.0) / A
        return 2 * torch.einsum("hn,hnl->hl", C, torch.exp(K)).real


class S4DLayer(nn.Module):
    """y = conv_causal(u, K) + D*u  (via FFT, O(L log L)) -> GELU -> dropout -> GLU lineal de salida; residual + LN."""
    def __init__(self, d: int, d_state: int = 32, p: float = 0.1, ff_mult: int = 2):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.kernel = S4DKernel(d, d_state)
        self.D = nn.Parameter(torch.randn(d))
        self.drop = nn.Dropout(p)
        self.out = nn.Sequential(nn.Linear(d, 2 * d), nn.GLU(dim=-1))
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff_mult * d), nn.GELU(), nn.Dropout(p), nn.Linear(ff_mult * d, d), nn.Dropout(p))

    def forward(self, x, mask):                                # x (B,T,d)
        u = (self.ln(x) * mask.unsqueeze(-1)).transpose(1, 2)  # (B,d,T); el padding (a la izquierda) entra como ceros
        L = u.shape[-1]
        k = self.kernel(L)                                     # (d, L)
        k_f = torch.fft.rfft(k, n=2 * L)                       # convolucion causal por FFT (zero-pad a 2L)
        u_f = torch.fft.rfft(u, n=2 * L)
        y = torch.fft.irfft(u_f * k_f, n=2 * L)[..., :L]
        y = y + u * self.D.unsqueeze(-1)
        y = self.out(self.drop(Fn.gelu(y)).transpose(1, 2))
        x = x + y
        return x + self.ff(x)


class S4DLite(nn.Module):
    """Pila de capas S4D (SSM diagonal) + pooling por atencion. d=96, 3 capas, N=32 -> ~230k parametros. PyTorch puro."""
    def __init__(self, n_features: int, d: int = 96, n_classes: int = 2, n_layers: int = 3, d_state: int = 32, dropout: float = 0.15,
                 input_norm: bool = True, names=None, **_):
        super().__init__()
        self.inp = InputProj(n_features, d, input_norm)
        self.layers = nn.ModuleList([S4DLayer(d, d_state, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.pool = AttnPool(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x, mask):
        mask = _fix_empty_mask(mask)
        h = self.inp(x)
        for layer in self.layers:
            h = layer(h, mask)
        z, w = self.pool(self.ln(h), mask)
        return self.head(z), w

    def ssm_param_groups(self):
        """Los parametros del kernel (A, dt) no deben llevar weight decay (recomendacion de los autores)."""
        ssm = [p for n, p in self.named_parameters() if ".kernel." in n]
        rest = [p for n, p in self.named_parameters() if ".kernel." not in n]
        return [{"params": ssm, "weight_decay": 0.0}, {"params": rest}]


# ==================================================================================================== (c2) Mamba minimo
class MambaBlockMin(nn.Module):
    """Bloque Mamba (Gu & Dao 2023) en PyTorch puro: in_proj -> conv1d causal depthwise -> SiLU -> S6 (scan selectivo
    SECUENCIAL sobre T) -> gate -> out_proj. Con T~90 el bucle son 90 pasos de operaciones (B, d_inner, N): asumible en CPU."""
    def __init__(self, d: int, expand: int = 2, d_state: int = 16, d_conv: int = 4, dt_rank: int | None = None, p: float = 0.1):
        super().__init__()
        di = expand * d; self.di, self.N = di, d_state
        self.dt_rank = dt_rank or max(1, math.ceil(d / 16))
        self.ln = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, 2 * di, bias=False)
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, di)
        dt = torch.exp(torch.rand(di) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))     # softplus^-1(dt)
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float().repeat(di, 1)))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, d, bias=False)
        self.drop = nn.Dropout(p)

    def ssm(self, u):                                           # u (B,T,di) -> (B,T,di)
        B, T, di = u.shape
        A = -torch.exp(self.A_log)                              # (di, N)
        xdbl = self.x_proj(u)                                   # (B,T,r+2N)
        dt, Bm, Cm = torch.split(xdbl, [self.dt_rank, self.N, self.N], dim=-1)
        dt = Fn.softplus(self.dt_proj(dt))                      # (B,T,di)
        dA = torch.exp(dt.unsqueeze(-1) * A)                    # (B,T,di,N)
        dBu = (dt * u).unsqueeze(-1) * Bm.unsqueeze(2)          # (B,T,di,N)
        h = torch.zeros(B, di, self.N, device=u.device, dtype=u.dtype)
        ys = []
        for t in range(T):                                      # scan secuencial (sin kernel CUDA)
            h = dA[:, t] * h + dBu[:, t]
            ys.append((h * Cm[:, t].unsqueeze(1)).sum(-1))
        y = torch.stack(ys, dim=1)
        return y + u * self.D

    def forward(self, x, mask):
        B, T, _ = x.shape
        xz = self.in_proj(self.ln(x) * mask.unsqueeze(-1))
        u, z = xz.chunk(2, dim=-1)
        u = self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2)
        u = Fn.silu(u)
        y = self.ssm(u) * Fn.silu(z)
        return x + self.drop(self.out_proj(y))


class MambaMinimal(nn.Module):
    """3 bloques Mamba (d=96, expand 2, N=16) + pooling por atencion -> ~200k parametros. Bidireccionalidad no incluida
    (el modelo es causal: el ultimo frame 'ha visto' toda la ventana; el pooling por atencion sigue enmascarado)."""
    def __init__(self, n_features: int, d: int = 96, n_classes: int = 2, n_layers: int = 3, d_state: int = 16, expand: int = 2,
                 dropout: float = 0.15, input_norm: bool = True, names=None, **_):
        super().__init__()
        self.inp = InputProj(n_features, d, input_norm)
        self.blocks = nn.ModuleList([MambaBlockMin(d, expand, d_state, p=dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.pool = AttnPool(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x, mask):
        mask = _fix_empty_mask(mask)
        h = self.inp(x)
        for blk in self.blocks:
            h = blk(h, mask)
        z, w = self.pool(self.ln(h), mask)
        return self.head(z), w


# ========================================================================================================= (d) GRU
class GRUBaseline(nn.Module):
    """LN + Linear -> GRU bidireccional -> pooling por atencion. Con padding a la IZQUIERDA y entradas a cero en el padding,
    la direccion hacia atras en los frames validos solo ve frames validos y la de ida ve un prefijo constante: no hace
    falta pack_padded_sequence."""
    def __init__(self, n_features: int, d: int = 96, n_classes: int = 2, n_layers: int = 1, dropout: float = 0.15,
                 bidirectional: bool = True, input_norm: bool = True, names=None, **_):
        super().__init__()
        self.inp = InputProj(n_features, d, input_norm)
        self.gru = nn.GRU(d, d, n_layers, batch_first=True, bidirectional=bidirectional, dropout=dropout if n_layers > 1 else 0.0)
        do = d * (2 if bidirectional else 1)
        self.proj = nn.Sequential(nn.LayerNorm(do), nn.Linear(do, d), nn.GELU())
        self.pool = AttnPool(d)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x, mask):
        mask = _fix_empty_mask(mask)
        h = self.inp(x) * mask.unsqueeze(-1)
        h, _ = self.gru(h)
        h = self.proj(h)
        z, w = self.pool(h, mask)
        return self.head(z), w


# ======================================================================================================== registro
MODEL_ZOO: dict[str, type] = {
    "conformer_lite": ConformerLite,
    "two_stream": TwoStreamInteraction,
    "s4d_lite": S4DLite,
    "mamba_min": MambaMinimal,
    "gru": GRUBaseline,
}
if TemporalNet is not None:
    MODEL_ZOO["temporalnet"] = TemporalNet

# hiperparametros especificos por arquitectura que Optuna puede muestrear (nombre -> (tipo, rango/opciones))
ARCH_SPACES: dict[str, dict] = {
    "temporalnet": {"n_tf_layers": ("int", 1, 3)},
    "conformer_lite": {"n_blocks": ("int", 1, 3), "kernel": ("cat", [5, 7, 11]), "ff_mult": ("cat", [1, 2])},
    "two_stream": {"d_f": ("cat", [32, 48, 64]), "share_fencer": ("cat", [True, False])},
    "s4d_lite": {"n_layers": ("int", 2, 4), "d_state": ("cat", [16, 32, 64])},
    "mamba_min": {"n_layers": ("int", 2, 4), "d_state": ("cat", [8, 16])},
    "gru": {"n_layers": ("int", 1, 2)},
}


def build_model(name: str, n_features: int, names: list[str] | None = None, **kw) -> nn.Module:
    """Construye un modelo del zoo. `names` solo lo usa two_stream (los demas lo ignoran). kw: d, dropout, n_classes, ..."""
    if name not in MODEL_ZOO:
        raise KeyError(f"modelo desconocido '{name}'; disponibles: {sorted(MODEL_ZOO)}")
    cls = MODEL_ZOO[name]
    if cls is TemporalNet:                        # el modelo del repo no acepta names/input_norm
        kw = {k: v for k, v in kw.items() if k in ("d", "n_classes", "tcn_dilations", "n_tf_layers", "n_heads", "dropout")}
        return cls(n_features, **kw)
    return cls(n_features, names=names, **kw)


def param_table(n_features: int = 63, names: list[str] | None = None, d: int = 96) -> dict[str, int]:
    return {n: count_params(build_model(n, n_features, names=names, d=d)) for n in MODEL_ZOO}


if __name__ == "__main__":                        # autotest rapido: formas, NaN, gradientes, mascara vacia
    torch.manual_seed(0)
    F_ = 63
    names = [f"L_f{i}" for i in range(21)] + [f"R_f{i}" for i in range(21)] + [f"pair_{i}" for i in range(4)] + [f"ctx_{i}" for i in range(17)]
    x = torch.randn(4, 90, F_); m = torch.ones(4, 90); m[0, :40] = 0; m[1, :] = 0
    for n in MODEL_ZOO:
        mdl = build_model(n, F_, names=names, d=96)
        lo, att = mdl(x, m)
        lo.sum().backward()
        gn = sum(p.grad.norm() ** 2 for p in mdl.parameters() if p.grad is not None) ** 0.5
        ok = torch.isfinite(lo).all().item() and torch.isfinite(att).all().item() and abs(att.sum(1) - 1).max().item() < 1e-4 and (att[0, :40].abs().max().item() < 1e-6)
        print(f"{n:15s} params={count_params(mdl):>8,d} logits={tuple(lo.shape)} att={tuple(att.shape)} ok={ok} grad={float(gn):.3f}")
