"""설계 확인(학습 없음): 파라미터 수, 텐서 shape, 미분 가능성(autograd vs 유한차분), eval 모드 backward, 추론 시간."""
import time, torch, numpy as np
from models import MLP, TCN, GRUNet, TFNet
torch.manual_seed(0); dev = "cuda"
for k in (100, 109, 117):
    ms = {"MLP": MLP(k), "TCN(2-A)": TCN(k), "GRU(2-B)": GRUNet(k), "TF(2-C)": TFNet(k), "TF-noPE": TFNet(k, pe=False)}
    print(f"k={k} (입력 d={k+350}):", {n: sum(p.numel() for p in m.parameters()) for n, m in ms.items()})
k = 109; ms = {"MLP": MLP(k), "TCN": TCN(k), "GRU": GRUNet(k), "TF": TFNet(k), "TF-noPE": TFNet(k, pe=False)}
for n, m in ms.items():
    m = m.to(dev).double().eval(); x = torch.randn(4, k + 350, device=dev, dtype=torch.float64, requires_grad=True)
    try:
        y = m(x); y.sum().backward(); g = x.grad[0, k:].clone(); ok_eval = True
    except RuntimeError as e:
        ok_eval = str(e)[:80]; 
        with torch.backends.cudnn.flags(enabled=False): x.grad = None; y = m(x); y.sum().backward(); g = x.grad[0, k:].clone()
    d = torch.randn(350, device=dev, dtype=torch.float64); d /= d.norm(); e = 1e-5
    xp, xm = x.detach().clone(), x.detach().clone(); xp[0, k:] += e * d; xm[0, k:] -= e * d
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=False): fd = float((m(xp)[0] - m(xm)[0]) / (2 * e))
    m = m.float(); xb = torch.randn(1, k + 350, device=dev, requires_grad=True); ts = []
    for i in range(600):
        torch.cuda.synchronize(); a = time.perf_counter()
        with torch.backends.cudnn.flags(enabled=(n != "GRU")): m(xb).sum().backward()
        torch.cuda.synchronize(); ts.append(time.perf_counter() - a); xb.grad = None
    print(f"{n:8s} 출력 {tuple(y.shape)} | eval 모드 backward: {ok_eval} | autograd·방향 {float(g @ d):+.6f} vs 유한차분 {fd:+.6f} | fwd+bwd {np.median(ts[100:])*1e3:.2f} ms")
