"""
tail_diffusion_gpd.py

Score-based Diffusion + EVT (GPD tail) + Tail-weighted Hyvärinen/DSM loss
with real market data (AAPL, MSFT, SPY, AMZN by default) fetched via yfinance.

Author: <you>
---------------------------------------------------------------------------
总体思路：
- 我们建模的一维随机变量为“损失” x_t = - log return_t，使“极端亏损”对应右尾的大值；
- 主体分布：用去噪分数匹配（DSM）的 score-based 扩散模型 s_theta(x, sigma, c)，
  其中 c 是上下文（滚动窗口统计 + 资产ID嵌入），sigma 是噪声层；
- 尾部：对 x > u(c) 的超额 y = x - u(c) 拟合条件 GPD 参数 (xi(c), beta(c))，用 NLL 训练；
- “加权 Hyv”：在 DSM 损失中引入尾部权重 w(x,u)，强调靠近阈值以上的样本（score-matching 体系内实现）；
- 阈值 u(c)：通过“固定比例 POT”（训练集 98% 分位）按资产/上下文估计（本实现先按资产级分位，易稳定）；
- 形状参数 xi：限制在 [0, xi_max]，控制超重尾发散（xi_max 默认 0.8，保证 ES 存在）；
- 采样：退火 Langevin，在给定上下文 c 的条件下，从大噪声逐层去噪得到样本；
- 评估：真实 vs 生成 的 GPD 参数、VaR/ES、Hill 指数、分布距离和样式事实对比。

注意：这是一个研究原型，设计更关注“清晰可读+可扩展”，在工业使用前需进一步工程化与调参。
"""

# =========================
# 0. imports & utilities
# =========================
import os, math, time, warnings
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")


# =========================
# 1. Global config block
# =========================
@dataclass
class Config:
    # 数据与训练配置
    tickers: List[str] = None             # 要抓取的资产代码
    years: int = 3                         # 历史年数
    test_ratio: float = 0.2                # 训练/测试划分
    window: int = 64                       # 上下文窗口长度（天）
    batch_size: int = 512
    epochs: int = 10                       # 研究原型，先跑小轮数
    lr: float = 1e-3

    # 扩散（score-based, DSM）设置
    num_sigmas: int = 10                   # 噪声层数
    sigma_min: float = 0.01
    sigma_max: float = 1.0
    dsm_lambda_exponent: float = 2.0       # λ(σ) = σ^(-gamma) 常用 gamma=2

    # EVT/GPD 设置
    pot_quantile: float = 0.98             # 固定比例 POT 阈值分位（资产级）
    xi_max: float = 0.8                    # 形状参数上界，防止超重尾发散
    eps_beta: float = 1e-6                 # GPD 尺度下界
    tail_weight_k: float = 5.0             # 尾部权重的 logistic 斜率
    tail_weight_gamma: float = 0.0         # 若>0，则用 (x-u)^gamma 权重；=0 则用 logistic

    # 采样
    ald_steps_per_sigma: int = 10          # 每个噪声层的 Langevin 步数
    ald_step_scale: float = 0.1            # 步长缩放

    # 模型结构
    ctx_dim: int = 16                      # 上下文嵌入维度（从统计特征映射）
    asset_emb_dim: int = 8                 # 资产ID嵌入维度
    hidden: int = 128                      # MLP 隐层

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

cfg = Config(
    tickers=['AAPL','MSFT','SPY','AMZN']
)


# =========================
# 2. Data fetching & preprocessing
# =========================
def fetch_prices(tickers: List[str], years: int) -> pd.DataFrame:
    """
    从 yfinance 抓取多资产收盘价，合并为 DataFrame（列为ticker，行为日期）。
    """
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=years)
    px = {}
    for tk in tickers:
        df = yf.download(tk, start=start, end=end, progress=False)
        px[tk] = df['Adj Close']
    prices = pd.DataFrame(px).dropna(how='all').ffill().dropna()
    return prices

def log_returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """
    由收盘价转对数收益；我们建模的“损失”为 -return（右尾为极端亏损）。
    """
    rets = np.log(prices / prices.shift(1)).dropna()
    return rets

def rolling_stats(x: np.ndarray) -> np.ndarray:
    """
    给定窗口内的一维数组，计算统计特征：
    均值、标准差、偏度、峰度、最近5日波动（年化近似）。
    返回 shape=(5,) 的向量。
    """
    if len(x) == 0:
        return np.zeros(5, dtype=np.float32)
    mu = np.mean(x)
    sd = np.std(x) + 1e-12
    skew = stats.skew(x, bias=False) if len(x) > 2 else 0.0
    kurt = stats.kurtosis(x, fisher=True, bias=False) if len(x) > 3 else 0.0
    recent5 = x[-5:] if len(x) >= 5 else x
    vol5 = np.std(recent5) * np.sqrt(252.0)
    return np.array([mu, sd, skew, kurt, vol5], dtype=np.float32)

class TailDataset(Dataset):
    """
    构造样本：(x, context, asset_id)
    - x: 标量损失 = -log return (右尾为极端亏损)
    - context: 上下文统计特征（由过去 window 天的收益构成）
    - asset_id: 资产 code -> id，用于嵌入（捕捉截面差异）
    """
    def __init__(self, rets: pd.DataFrame, window: int, tickers: List[str], split: str, test_ratio: float):
        assert split in ('train','test')
        self.window = window
        self.tickers = tickers
        self.tk2id = {tk:i for i, tk in enumerate(tickers)}

        # 构造每条 (date, ticker) 的样本
        rows = []
        for tk in tickers:
            r = rets[tk].dropna()
            # 划分训练/测试
            n = len(r)
            n_test = int(n * test_ratio)
            if split == 'train':
                r = r.iloc[:n-n_test]
            else:
                r = r.iloc[n-n_test:]

            # 滚动窗口构造
            arr = r.values.astype(np.float32)
            for t in range(window, len(arr)):
                hist = arr[t-window:t]
                ctx = rolling_stats(hist)          # (5,)
                x = -arr[t]                        # 损失：右尾是极端亏损
                date = r.index[t]
                rows.append((date, tk, x, ctx))

        df = pd.DataFrame(rows, columns=['date','ticker','x','ctx'])
        df.sort_values(['date','ticker'], inplace=True)
        # 组装矩阵
        self.x = np.stack(df['x'].values).astype(np.float32)
        self.ctx = np.stack(df['ctx'].values).astype(np.float32)
        self.asset_id = np.array([self.tk2id[tk] for tk in df['ticker'].values], dtype=np.int64)

        # 标准化 context（防止量纲差异）
        self.scaler = StandardScaler()
        self.ctx = self.scaler.fit_transform(self.ctx) if split=='train' else self.scaler.fit_transform(self.ctx)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return (
            self.x[idx],                 # 标量损失 x
            self.ctx[idx],               # 上下文统计特征
            self.asset_id[idx]           # 资产ID
        )


# =========================
# 3. Fixed POT threshold per asset
# =========================
def compute_pot_thresholds(train_ds: TailDataset, quantile: float) -> np.ndarray:
    """
    为每个资产计算固定比例 POT 阈值 u(asset)：
    直接在训练集内对 x 的经验分位数求 u。
    返回 shape=(n_assets,) 的阈值向量。
    """
    n_assets = len(train_ds.tickers)
    u = np.zeros(n_assets, dtype=np.float32)
    # 汇总每个资产的训练 x
    xs = {i:[] for i in range(n_assets)}
    for i in range(len(train_ds)):
        x, _, aid = train_ds[i]
        xs[aid].append(x)
    for aid in range(n_assets):
        arr = np.array(xs[aid], dtype=np.float32)
        u[aid] = float(np.quantile(arr, quantile))
    return u


# =========================
# 4. Models: score network & GPD head
# =========================
class SinusoidalEmbedding(nn.Module):
    """将标量噪声层 sigma 或其 log 映射到高维嵌入（常用于扩散/Transformer 的时间嵌入）"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """
        s: (B,) 标量（我们将传入 log_sigma）
        返回： (B, dim) 的周期嵌入
        """
        half = self.dim // 2
        device = s.device
        # 频率范围
        freqs = torch.exp(torch.linspace(0, math.log(10000), half, device=device))
        args = s[:, None] * freqs[None, :]  # (B, half)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, dim)
        return emb

class ScoreNet1D(nn.Module):
    """
    一维分数网络 s_theta(x, log_sigma, context, asset_id) -> 近似 ∇_x log p_sigma(x | c)
    - x 是带噪的损失（标量），log_sigma 表示噪声层；
    - context 是滚动统计映射到 ctx_dim 的特征；
    - asset_id 通过嵌入向量表示截面效应；
    """
    def __init__(self, ctx_in_dim: int, ctx_dim: int, asset_count: int, asset_emb_dim: int, hidden: int):
        super().__init__()
        self.ctx_fc = nn.Sequential(
            nn.Linear(ctx_in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, ctx_dim),
            nn.ReLU()
        )
        self.asset_emb = nn.Embedding(asset_count, asset_emb_dim)
        self.sigma_emb = SinusoidalEmbedding(dim=32)

        # 主干 MLP：输入 [x_noised, sigma_emb, ctx_emb, asset_emb]
        in_dim = 1 + 32 + ctx_dim + asset_emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1)  # 输出标量分数
        )

    def forward(self, x_noised: torch.Tensor, log_sigma: torch.Tensor, ctx: torch.Tensor, asset_id: torch.Tensor) -> torch.Tensor:
        """
        x_noised: (B,) 带噪损失 x + sigma*eps
        log_sigma: (B,) 对应噪声层的 log 值
        ctx: (B, ctx_in_dim) 上下文统计特征
        asset_id: (B,) 资产ID

        返回：score 近似，形如 (B,)
        """
        ctx_emb = self.ctx_fc(ctx)                               # (B, ctx_dim)
        asset_emb = self.asset_emb(asset_id)                     # (B, asset_emb_dim)
        sig_emb = self.sigma_emb(log_sigma)                      # (B, 32)

        h = torch.cat([x_noised.unsqueeze(-1), sig_emb, ctx_emb, asset_emb], dim=-1)
        out = self.mlp(h).squeeze(-1)                            # (B,)
        return out

class GPDHead(nn.Module):
    """
    条件 GPD 参数网络：g_phi(c, asset_id) -> (xi, beta)
    - xi ∈ [0, xi_max] 通过 tanh 映射再正截断；
    - beta > 0 通过 softplus 映射再下界裁剪。
    """
    def __init__(self, ctx_in_dim: int, asset_count: int, asset_emb_dim: int, hidden: int, xi_max: float, eps_beta: float):
        super().__init__()
        self.asset_emb = nn.Embedding(asset_count, asset_emb_dim)
        in_dim = ctx_in_dim + asset_emb_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2)   # 输出 (xi_raw, beta_raw)
        )
        self.xi_max = xi_max
        self.eps_beta = eps_beta

    def forward(self, ctx: torch.Tensor, asset_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        ctx: (B, ctx_in_dim)
        asset_id: (B,)

        返回：xi ∈ [0, xi_max], beta > 0
        """
        emb = self.asset_emb(asset_id)
        h = torch.cat([ctx, emb], dim=-1)
        raw = self.net(h)
        xi = torch.tanh(raw[..., 0]) * self.xi_max
        xi = torch.clamp(xi, min=0.0, max=self.xi_max)           # 仅建模右尾厚尾
        beta = F.softplus(raw[..., 1]) + self.eps_beta
        return xi, beta


# =========================
# 5. Losses: DSM (with tail weight) & GPD-NLL
# =========================
def dsm_lambda(sigma: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    """
    DSM 的权重 λ(σ) = σ^{-gamma}，常见 gamma=1..2
    """
    return torch.pow(sigma, -gamma)

def tail_weight(x: torch.Tensor, u: torch.Tensor, k: float = 5.0, gamma: float = 0.0) -> torch.Tensor:
    """
    尾部权重函数 w(x,u)：
    - 若 gamma>0，采用幂式 w = ((x-u)_+)^gamma + 1
    - 否则，采用 logistic w = 1 + sigmoid(k*(x-u))
    使得 x>u 时权重大；x<=u 时权重≈1
    """
    if gamma > 0.0:
        w = torch.relu(x - u)**gamma + 1.0
    else:
        w = 1.0 + torch.sigmoid(k*(x - u))
    return w

def gpd_logpdf(y: torch.Tensor, xi: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """
    GPD 对超额 y>0 的对数密度（右尾），形状 xi>=0，尺度 beta>0。
    注意：当 xi>0 时，支持为 y>=0；当 xi=0 退化为指数分布。
    """
    # 避免数值问题
    eps = 1e-12
    z = 1.0 + (xi * y) / torch.clamp(beta, min=eps)  # 1 + xi*y/beta
    # 对无效区域（z<=0）进行强惩罚（-inf 近似）
    invalid = (z <= 0).float()
    logpdf = -torch.log(beta + eps) - (1.0/torch.clamp(xi, min=eps) + 1.0) * torch.log(z + eps)
    logpdf = logpdf - 1e6*invalid  # 强惩罚
    return logpdf

def dsm_tail_hyv_loss(
    model: ScoreNet1D,
    x: torch.Tensor,                      # (B,) 原始损失
    ctx: torch.Tensor,                    # (B, ctx_in)
    asset_id: torch.Tensor,               # (B,)
    u_asset: torch.Tensor,                # (n_assets,) 每资产 POT 阈值
    sigmas: torch.Tensor,                 # (S,) 噪声层
    gamma: float = 2.0,
    k_tail: float = 5.0,
    gamma_tail: float = 0.0
):
    """
    加权 Hyvärinen / DSM 主体损失：
    - 采样一个噪声层 sigma；
    - 构造 x_noised = x + sigma * eps；
    - 目标是让 s_theta(x_noised, log_sigma, c) ≈ - eps / sigma；
    - 在 tail 区域或接近阈值处通过 w(x,u) 放大权重。
    """
    B = x.shape[0]
    device = x.device

    # 随机选择噪声层并构造带噪数据
    idx = torch.randint(low=0, high=len(sigmas), size=(B,), device=device)
    sigma = sigmas[idx]                        # (B,)
    log_sigma = torch.log(sigma + 1e-12)
    eps = torch.randn_like(x)
    x_noised = x + sigma * eps

    # 资产级阈值 u(c)：此处按资产 ID 查表（固定比例 POT）
    u = u_asset[asset_id]                      # (B,)

    # 尾部权重
    w = tail_weight(x, u, k=k_tail, gamma=gamma_tail)   # (B,)

    # 模型分数
    s = model(x_noised, log_sigma, ctx, asset_id)       # (B,)
    target = - eps / (sigma + 1e-12)

    lam = dsm_lambda(sigma, gamma=gamma)                # (B,)
    loss = (w * lam * (s - target)**2).mean()
    return loss

def gpd_nll_loss(
    gpd_head: GPDHead,
    x: torch.Tensor,             # (B,) 原始损失
    ctx: torch.Tensor,           # (B, ctx_in)
    asset_id: torch.Tensor,      # (B,)
    u_asset: torch.Tensor        # (n_assets,) 资产级阈值
):
    """
    GPD 尾部 NLL：
    仅对 x > u(asset) 的样本起作用，构造超额 y = x - u 并计算 -log f_GPD(y; xi(c), beta(c))
    """
    u = u_asset[asset_id]                # (B,)
    mask = (x > u).float()               # (B,)
    y = torch.relu(x - u)                # 超额（负值截为0）

    xi, beta = gpd_head(ctx, asset_id)   # (B,), (B,)
    logpdf = gpd_logpdf(y, xi, beta)     # (B,)

    # 只在尾部样本上求平均；若无尾部样本，返回0避免梯度爆炸
    denom = torch.clamp(mask.sum(), min=1.0)
    nll = - (mask * logpdf).sum() / denom
    return nll


# =========================
# 6. Training & sampling
# =========================
def make_sigma_schedule(num_sigmas: int, s_min: float, s_max: float, device: str):
    """log 均匀的噪声层 σ 序列，用于 DSM 与退火 Langevin"""
    sigmas = torch.exp(torch.linspace(np.log(s_max), np.log(s_min), num_sigmas)).to(device)
    return sigmas

def train_loop(
    score_net: ScoreNet1D,
    gpd_head: GPDHead,
    train_loader: DataLoader,
    u_asset: torch.Tensor,
    sigmas: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    lam_evt: float = 0.5,
    cfg: Config = cfg
):
    score_net.train(); gpd_head.train()
    device = cfg.device

    for ep in range(1, epochs+1):
        t0 = time.time()
        ls_body, ls_evt = 0.0, 0.0
        n_batch = 0

        for xb, ctxb, aidb in train_loader:
            xb = xb.to(device); ctxb = ctxb.to(device); aidb = aidb.to(device)

            # 主体：尾部加权 DSM（加权 Hyv）
            loss_body = dsm_tail_hyv_loss(
                score_net, xb, ctxb, aidb, u_asset,
                sigmas, gamma=cfg.dsm_lambda_exponent,
                k_tail=cfg.tail_weight_k, gamma_tail=cfg.tail_weight_gamma
            )

            # 尾部：GPD NLL
            loss_evt = gpd_nll_loss(gpd_head, xb, ctxb, aidb, u_asset)

            loss = loss_body + lam_evt * loss_evt

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ls_body += float(loss_body.item())
            ls_evt  += float(loss_evt.item())
            n_batch += 1

        t1 = time.time()
        print(f"[Epoch {ep:02d}] body={ls_body/n_batch:.4f}  evt={ls_evt/n_batch:.4f}  time={t1-t0:.1f}s")

def sample_ald(
    score_net: ScoreNet1D,
    ctx: torch.Tensor,
    asset_id: torch.Tensor,
    sigmas: torch.Tensor,
    n_samples: int,
    cfg: Config = cfg
) -> torch.Tensor:
    """
    退火 Langevin 采样（Annealed Langevin Dynamics）：
    给定上下文 c 和资产 ID，逐层从大 σ 到小 σ 去噪，生成损失样本 x。
    """
    device = cfg.device
    score_net.eval()
    with torch.no_grad():
        # 初始从 N(0, s_max^2 I) 开始（也可直接从 N(0,1)）
        x = torch.randn(n_samples, device=device) * sigmas[0]

        ctx = ctx.to(device)
        aid = asset_id.to(device)

        for i, sigma in enumerate(sigmas):
            step_size = (cfg.ald_step_scale * (sigma**2)).item()
            log_sigma = torch.full((n_samples,), torch.log(sigma), device=device)

            for _ in range(cfg.ald_steps_per_sigma):
                # 梯度上升到高密度区：x <- x + η * s_theta + sqrt(2η) * z
                s = score_net(x, log_sigma, ctx, aid)
                x = x + step_size * s + math.sqrt(2.0*step_size) * torch.randn_like(x)

        return x  # 生成的损失样本（右尾=极端亏损）


# =========================
# 7. Evaluation helpers (EVT, VaR/ES, plots)
# =========================
def fit_gpd_excess(x: np.ndarray, u: float) -> Tuple[float, float]:
    """
    对超额 y=x-u, x>u 拟合 SciPy GPD（loc=0），返回 (xi, beta)。
    """
    y = x[x > u] - u
    if len(y) < 30:
        return np.nan, np.nan
    c, loc, scale = stats.genpareto.fit(y, floc=0.0)
    return float(c), float(scale)

def var_es_from_gpd(alpha: float, u: float, xi: float, beta: float, p_u: float) -> Tuple[float, float]:
    """
    基于 POT-GPD 的 VaR/ES 外推（右尾损失）。
    """
    p = 1.0 - alpha
    if xi == 0.0:
        var = u + beta * np.log(p_u/p)
        es  = var + beta
    else:
        var = u + (beta/xi) * ((p/p_u)**(-xi) - 1.0)
        if xi >= 1.0:  # ES 不存在
            es = np.inf
        else:
            es = (var - xi*u + beta) / (1.0 - xi)
    return float(var), float(es)

def evaluate_tail(real_x: np.ndarray, gen_x: np.ndarray, u: float, title: str):
    """
    比较真实 vs 生成 的 GPD 参数、VaR/ES，并画尾 QQ。
    """
    # 拟合 GPD 参数
    xi_r, beta_r = fit_gpd_excess(real_x, u)
    xi_g, beta_g = fit_gpd_excess(gen_x, u)
    p_u_r = (real_x > u).mean() + 1e-9
    p_u_g = (gen_x  > u).mean() + 1e-9

    print(f"[{title}] POT threshold u={u:.4f}")
    print(f"  Real GPD: xi={xi_r:.4f}, beta={beta_r:.4f}, pu={p_u_r:.4f}")
    print(f"  Gen  GPD: xi={xi_g:.4f}, beta={beta_g:.4f}, pu={p_u_g:.4f}")

    # 高分位 VaR/ES
    for alpha in [0.99, 0.995, 0.999]:
        vr, er = var_es_from_gpd(alpha, u, xi_r, beta_r, p_u_r)
        vg, eg = var_es_from_gpd(alpha, u, xi_g, beta_g, p_u_g)
        print(f"  alpha={alpha:.3f}  VaR_real={vr:.4f} VaR_gen={vg:.4f} | ES_real={er:.4f} ES_gen={eg:.4f}")

    # 尾 QQ 图
    real_tail = np.sort(real_x[real_x > u] - u)
    gen_tail  = np.sort(gen_x [gen_x  > u] - u)
    m = min(len(real_tail), len(gen_tail))
    if m >= 30:
        plt.figure(figsize=(5,5))
        plt.plot(real_tail[-m:], gen_tail[-m:], '.', alpha=0.5)
        m1 = max(real_tail[-m:].max(), gen_tail[-m:].max())
        plt.plot([0,m1],[0,m1],'k--',lw=1)
        plt.xlabel('Real exceedances (x-u)')
        plt.ylabel('Generated exceedances (x-u)')
        plt.title(f'Tail QQ — {title}')
        plt.tight_layout()
        plt.show()


# =========================
# 8. Main: end-to-end run
# =========================
def main(cfg: Config):
    device = cfg.device
    print("Device:", device)

    # --- 抓数据 ---
    prices = fetch_prices(cfg.tickers, cfg.years)
    rets = log_returns_from_prices(prices)   # 日对数收益
    print("Data shape:", rets.shape)

    # --- 构造数据集与加载器 ---
    train_ds = TailDataset(rets, window=cfg.window, tickers=cfg.tickers, split='train', test_ratio=cfg.test_ratio)
    test_ds  = TailDataset(rets, window=cfg.window, tickers=cfg.tickers, split='test',  test_ratio=cfg.test_ratio)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    test_loader  = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    # --- 资产级 POT 阈值 u(asset)（固定分位） ---
    u_asset_np = compute_pot_thresholds(train_ds, cfg.pot_quantile)  # shape=(n_assets,)
    print("Asset POT thresholds:", {tk: float(u_asset_np[i]) for i, tk in enumerate(cfg.tickers)})
    u_asset = torch.tensor(u_asset_np, dtype=torch.float32, device=device)

    # --- 模型与优化器 ---
    n_assets = len(cfg.tickers)
    score_net = ScoreNet1D(
        ctx_in_dim=train_ds.ctx.shape[1],
        ctx_dim=cfg.ctx_dim,
        asset_count=n_assets,
        asset_emb_dim=cfg.asset_emb_dim,
        hidden=cfg.hidden
    ).to(device)

    gpd_head = GPDHead(
        ctx_in_dim=train_ds.ctx.shape[1],
        asset_count=n_assets,
        asset_emb_dim=cfg.asset_emb_dim,
        hidden=cfg.hidden,
        xi_max=cfg.xi_max,
        eps_beta=cfg.eps_beta
    ).to(device)

    optimizer = torch.optim.Adam(list(score_net.parameters()) + list(gpd_head.parameters()), lr=cfg.lr)

    # --- 噪声层 schedule ---
    sigmas = make_sigma_schedule(cfg.num_sigmas, cfg.sigma_min, cfg.sigma_max, device)

    # --- 训练 ---
    train_loop(
        score_net, gpd_head, train_loader, u_asset, sigmas, optimizer,
        epochs=cfg.epochs, lam_evt=0.5, cfg=cfg
    )

    # --- 评估与可视化（逐资产） ---
    score_net.eval(); gpd_head.eval()
    for aid, tk in enumerate(cfg.tickers):
        # 取测试集该资产的上下文与阈值
        idxs = np.where(test_ds.asset_id == aid)[0]
        if len(idxs) == 0:
            continue
        # 构造一批上下文（随机抽样）并采样生成损失
        sel = np.random.choice(idxs, size=min(2000, len(idxs)), replace=False)
        ctx_sel = torch.tensor(test_ds.ctx[sel], dtype=torch.float32, device=device)
        aid_sel = torch.full((len(sel),), aid, dtype=torch.long, device=device)

        gen_x = sample_ald(score_net, ctx_sel, aid_sel, sigmas, n_samples=len(sel), cfg=cfg).cpu().numpy()
        # 注意：gen_x 是“损失”样本（右尾高）；真实损失：
        real_x = (-rets[tk].iloc[-len(test_ds):].values.astype(np.float32))  # 粗略取测试段长度的尾部
        # POT 阈值：
        u = u_asset_np[aid]

        evaluate_tail(real_x, gen_x, u, title=tk)

        # 样本分布对比
        plt.figure(figsize=(6,4))
        plt.hist(real_x, bins=100, density=True, alpha=0.5, label='Real loss')
        plt.hist(gen_x,  bins=100, density=True, alpha=0.5, label='Gen  loss')
        plt.axvline(u, color='r', linestyle='--', label='POT u')
        plt.legend(); plt.title(f'Density — {tk}'); plt.tight_layout(); plt.show()

if __name__ == "__main__":
    main(cfg)
