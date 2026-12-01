"""base failure predictor 학습용 선형 분류기 (원본: 원 작업 폴더의 pre_improve.py 의 fit_linear, 내용 그대로).
원본 파일은 SAFE 비교용 코드 체인을 import 해서 이 저장소에는 넣지 않고 이 함수만 옮겼다."""
import torch

def fit_linear(X, y, w, wd, seed, device, epochs=300, lr=1e-2):
    import torch.nn as nn
    torch.manual_seed(seed)
    net = nn.Linear(X.shape[1], 1).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    xt = torch.from_numpy(X).float().to(device)
    yt = torch.from_numpy(y).float().to(device)[:, None]
    wt = torch.from_numpy(w).float().to(device)[:, None]
    npos = (yt * wt).sum().clamp(min=1.0); nneg = ((1 - yt) * wt).sum().clamp(min=1.0)
    cw = torch.where(yt > 0, 1.0 / npos, 1.0 / nneg) * wt
    for _ in range(epochs):
        opt.zero_grad()
        ls = torch.nn.functional.binary_cross_entropy_with_logits(net(xt), yt, reduction="none")
        ((ls * cw).sum() / cw.sum()).backward()
        opt.step()
    net.eval()
    return net
