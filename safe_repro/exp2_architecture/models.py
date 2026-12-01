"""Exp 2 네트워크 정의. 입력은 기존과 같은 표준화 벡터 x = [PCA(prefix) k차원, 행동 350] (기존 prep 의 (X-xm)/xs).
시퀀스 모델은 x 의 뒤 350 을 (50,7) 로 reshape 해서 쓴다(표준화는 (스텝,차원)별로 기존과 동일). 모두 출력 = 표준화된 점수 1개."""
import torch, torch.nn as nn

class MLP(nn.Module):  # 기존과 동일 (tc_train_v2reg.Net)
    def __init__(self, k, h=128):
        super().__init__(); self.f = nn.Sequential(nn.Linear(k + 350, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x): return self.f(x)[:, 0]

class TCN(nn.Module):  # 2-A: 1D conv 로 인접 스텝 관계 -> 시간 축을 13 칸으로 줄여 위치 정보 유지(평균 풀링 안 함) -> 상태와 concat -> MLP head
    def __init__(self, k, c=32, h=100):
        super().__init__(); self.k = k
        self.conv = nn.Sequential(nn.Conv1d(7, c, 5, padding=2), nn.ReLU(), nn.Conv1d(c, c, 5, stride=2, padding=2), nn.ReLU(), nn.Conv1d(c, c, 5, stride=2, padding=2), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(k + c * 13, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x):
        s, a = x[:, :self.k], x[:, self.k:].reshape(-1, 50, 7).transpose(1, 2)   # (B,k), (B,7,50)
        f = self.conv(a).flatten(1)                                               # (B,32,13) -> (B,416)
        return self.head(torch.cat([s, f], 1))[:, 0]

class GRUNet(nn.Module):  # 2-B: 상태로 초기 은닉 h0 를 만들고 50 스텝 순차 처리 -> 마지막 은닉 + 상태 concat -> MLP head
    def __init__(self, k, hg=64, h=160):
        super().__init__(); self.k = k; self.h0 = nn.Linear(k, hg); self.gru = nn.GRU(7, hg, batch_first=True)
        self.head = nn.Sequential(nn.Linear(k + hg, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, 1))
    def forward(self, x):
        s, a = x[:, :self.k], x[:, self.k:].reshape(-1, 50, 7)
        _, hT = self.gru(a, torch.tanh(self.h0(s))[None]); return self.head(torch.cat([s, hT[0]], 1))[:, 0]

class TFNet(nn.Module):  # 2-C: [상태 토큰] + 행동 토큰 50 (+ 학습형 위치 임베딩) -> Transformer encoder -> [상태 토큰 출력, 행동 토큰 평균] -> head
    def __init__(self, k, D=56, L=2, nh=4, ff=144, pe=True, drop=0.2):
        super().__init__(); self.k, self.pe = k, pe; self.st = nn.Linear(k, D); self.at = nn.Linear(7, D)
        self.pos = nn.Parameter(torch.zeros(1, 51, D)); nn.init.normal_(self.pos, std=0.02); self.typ = nn.Parameter(torch.zeros(2, D))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, nh, ff, dropout=drop, batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D); self.head = nn.Sequential(nn.Linear(2 * D, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(self, x):
        s, a = x[:, :self.k], x[:, self.k:].reshape(-1, 50, 7)
        tok = torch.cat([self.st(s)[:, None] + self.typ[0], self.at(a) + self.typ[1]], 1)            # (B,51,D)
        if self.pe: tok = tok + self.pos
        z = self.norm(self.enc(tok)); return self.head(torch.cat([z[:, 0], z[:, 1:].mean(1)], 1))[:, 0]
