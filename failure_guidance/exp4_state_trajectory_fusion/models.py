"""Exp 4 — state–trajectory interaction architectures. All models take the same standardized row x of the existing pipeline:
x = [s (k: fold PCA of prefix agg6144) | sp (nsp = 0 or 256: Exp1 'SP' block = 2 cams x 4x4 grid x PCA8, standardized) | a (350 = 50 x 7, standardized per column)].
Column order [P6, SP, T] is the one used by Exp1 so that mlp_spatial reproduces Exp1-B. Output: standardized risk score (scalar)."""
from pathlib import Path
FG_ROOT = Path(__file__).resolve().parents[1]  # 저장소의 failure_guidance/ (데이터·결과 폴더도 여기 아래에 둔다)
import torch, torch.nn as nn

class _Split(nn.Module):
    def __init__(self, k, nsp): super().__init__(); self.k, self.nsp = k, nsp
    def split(self, x):
        s = x[:, :self.k]; sp = x[:, self.k:self.k + self.nsp].reshape(-1, 32, 8) if self.nsp else None; a = x[:, self.k + self.nsp:]; return s, sp, a

class ConcatMLP(nn.Module):  # base (= tc_train_v2reg.Net) and mlp_spatial (= Exp1-B): same Sequential layout, same init order
    def __init__(self, k, nsp=0, h=128):
        super().__init__(); self.f = nn.Sequential(nn.Linear(k + nsp + 350, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x): return self.f(x)[:, 0]

class TwoStream(_Split):  # 4-A
    def __init__(self, k, nsp=0, hs=64, ha=128, h=96):
        super().__init__(k, nsp); self.es = nn.Sequential(nn.Linear(k, hs), nn.ReLU(), nn.Dropout(0.2)); self.ea = nn.Sequential(nn.Linear(350, ha), nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(hs + ha, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x): s, _, a = self.split(x); return self.head(torch.cat([self.es(s), self.ea(a)], 1))[:, 0]

class GatedFusion(_Split):  # 4-B: h = sigmoid(Wg hs) * ha + Wb hs
    def __init__(self, k, nsp=0, hs=64, ha=112, h=96):
        super().__init__(k, nsp); self.es = nn.Sequential(nn.Linear(k, hs), nn.ReLU()); self.ea = nn.Sequential(nn.Linear(350, ha), nn.ReLU())
        self.g = nn.Linear(hs, ha); self.b = nn.Linear(hs, ha); self.drop = nn.Dropout(0.2); self.head = nn.Sequential(nn.Linear(ha, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x):
        s, _, a = self.split(x); hs = self.es(s); return self.head(self.drop(torch.sigmoid(self.g(hs)) * self.ea(a) + self.b(hs)))[:, 0]

class Block(nn.Module):  # pre-norm: action self-attention -> cross-attention (Q = action tokens, K/V = state tokens) -> FFN
    def __init__(self, D, nh, ff, drop=0.2):
        super().__init__(); self.n1, self.n2, self.n3, self.nm = nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D), nn.LayerNorm(D)
        self.sa = nn.MultiheadAttention(D, nh, dropout=drop, batch_first=True); self.ca = nn.MultiheadAttention(D, nh, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(D, ff), nn.ReLU(), nn.Dropout(drop), nn.Linear(ff, D)); self.drop = nn.Dropout(drop); self.attn = None; self.keep = False
    def forward(self, q, m):
        h = self.n1(q); q = q + self.drop(self.sa(h, h, h, need_weights=False)[0]); mm = self.nm(m)
        o, w = self.ca(self.n2(q), mm, mm, need_weights=self.keep, average_attn_weights=True)
        if self.keep: self.attn = w.detach()
        q = q + self.drop(o); return q + self.drop(self.ff(self.n3(q)))

class CrossAttn(_Split):
    """C1: 8 learned slots from s. C2 (nsp=256): + 32 spatial tokens. Readout: r_t = MLP(token_t); score = mean_t r_t (r_t = internal contribution, not per-step risk)."""
    def __init__(self, k, nsp=0, D=40, nh=4, ff=80, L=2, M=8):
        super().__init__(k, nsp); self.M, self.D = M, D
        self.slots = nn.Sequential(nn.Linear(k, 64), nn.ReLU(), nn.Linear(64, M * D)); self.slot_emb = nn.Parameter(torch.randn(M, D) * 0.02)
        if nsp: self.sp_in = nn.Linear(8, D); self.sp_emb = nn.Parameter(torch.randn(32, D) * 0.02)
        self.a_in = nn.Linear(7, D); self.pos = nn.Parameter(torch.randn(50, D) * 0.02)
        self.blocks = nn.ModuleList([Block(D, nh, ff) for _ in range(L)]); self.norm = nn.LayerNorm(D); self.read = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Linear(32, 1)); self.r = None
    def keep_attn(self, flag):
        for b in self.blocks: b.keep = flag
    def forward(self, x):
        s, sp, a = self.split(x); m = self.slots(s).view(-1, self.M, self.D) + self.slot_emb
        if self.nsp: m = torch.cat([m, self.sp_in(sp) + self.sp_emb], 1)
        q = self.a_in(a.reshape(-1, 50, 7)) + self.pos
        for b in self.blocks: q = b(q, m)
        r = self.read(self.norm(q))[..., 0]; self.r = r.detach(); return r.mean(1)

def build(name, k):
    if name == "tf":
        import importlib.util; sp_ = importlib.util.spec_from_file_location("exp2_models", str(FG_ROOT / "exp2_architecture/models.py"))
        m2 = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(m2); return m2.TFNet(k)
    return {"base": lambda: ConcatMLP(k), "two_stream": lambda: TwoStream(k), "gated": lambda: GatedFusion(k), "xattn_slots": lambda: CrossAttn(k),
            "xattn_spatial": lambda: CrossAttn(k, nsp=256), "mlp_spatial": lambda: ConcatMLP(k, nsp=256), "mlp_prop_spatial": lambda: ConcatMLP(k, nsp=15 + 256)}[name]()
NSP = {"xattn_spatial": 256, "mlp_spatial": 256, "mlp_prop_spatial": 256}  # mlp_prop_spatial: +15 proprio columns handled in train_exp1c.py
