# -*- coding: utf-8 -*-
"""面板算子：全部基于"个股自身 bar 序列"（packed）语义。

数据布局：所有 bar 按 (ts_code, trade_date) 排序拼成一维数组；停牌日无 bar（与
stk_factor_pro 的行结构一致，见 SCAN.md §3.3）。窗口类算子在该布局上做 pandas
rolling，再用段内位置 pos 屏蔽跨股污染；递推类算子（EMA/SMA(X,N,M)）用
cumsum 权重法向量化，段首重置。
"""
import numpy as np
import pandas as pd


class BarPanel:
    """按 (ts_code, trade_date) 排序的 bar 集合 + 分段元信息。"""

    def __init__(self, ts_code: np.ndarray):
        codes = np.asarray(ts_code)
        self.n = len(codes)
        new_seg = np.r_[True, codes[1:] != codes[:-1]]
        self.seg_starts = np.flatnonzero(new_seg)                      # (S,) 段首下标
        self.seg_len = np.diff(np.r_[self.seg_starts, self.n])          # (S,)
        self.code_ids = np.cumsum(new_seg) - 1                          # 每 bar 的段 id
        self.pos = np.arange(self.n) - self.seg_starts[self.code_ids]   # 段内位置(从0)
        self.seg_of_bar = self.code_ids

    # ---------- 基础算子 ----------
    def ref(self, x, n):
        """REF(X,n)：段内前移 n 根（n>=0）。"""
        if n == 0:
            return x.copy()
        if n < 0:
            raise ValueError("ref 仅支持 n>=0")
        j = np.arange(self.n) - n
        ok = self.pos >= n
        out = np.full(self.n, np.nan)
        out[ok] = x[j[ok]]
        return out

    def _roll(self, x, n):
        return pd.Series(x).rolling(n, min_periods=n)

    def _masked(self, vals, n):
        vals = np.array(vals, dtype=float, copy=True)
        vals[self.pos < n - 1] = np.nan
        return vals

    def ma(self, x, n):
        return self._masked(self._roll(x, n).mean().to_numpy(), n)

    def hhv(self, x, n):
        return self._masked(self._roll(x, n).max().to_numpy(), n)

    def llv(self, x, n):
        return self._masked(self._roll(x, n).min().to_numpy(), n)

    def sum(self, x, n):
        return self._masked(self._roll(x, n).sum().to_numpy(), n)

    def std(self, x, n, ddof=1):
        return self._masked(self._roll(x, n).std(ddof=ddof).to_numpy(), n)

    def count(self, cond, n):
        return self._masked(self._roll(np.asarray(cond, dtype=float), n).sum().to_numpy(), n)

    def avedev(self, x, n):
        """TDX AVEDEV：先对齐偏差 |x - MA(x,n)|，再取 n 根滚动均值。"""
        d = np.abs(x - self.ma(x, n))
        return self._masked(self._roll(d, n).mean().to_numpy(), n)

    def avedev_same_window(self, x, n):
        """另一口径：同一窗口内 均值|x - 窗口均值|。"""
        m = self.ma(x, n)
        d = np.abs(x - m)
        return self.ma(d, n)

    def ema(self, x, alpha):
        """EMA 递推 y0=x0, y=alpha*x+(1-alpha)*y'，段首重置。

        分块加权 cumsum 实现（块内权重动态范围 e^20 以内，避免长序列
        r^-p 溢出/精度损失——朴素 cumsum 法在 pos 大时会被数值误差毁掉）。
        """
        if np.isnan(x).any():
            return self._ema_fallback(x, alpha)
        r = 1.0 - alpha
        block = max(64, min(2048, int(20.0 / -np.log(r))))
        out = np.empty_like(x)
        pc = {}
        for s, ln in zip(self.seg_starts, self.seg_len):
            out[s] = x[s]
            y0b = x[s]                    # y(j-1)，随块推进
            j, e = s + 1, s + ln
            while j < e:
                k = min(j + block, e)
                m = k - j
                if m not in pc:
                    loc = np.arange(m, dtype=float)
                    pc[m] = (loc, r ** (-loc))
                loc, wn = pc[m]
                cs = np.cumsum(wn * x[j:k])
                out[j:k] = (r ** loc) * (alpha * cs + r * y0b)
                y0b = float(out[k - 1])
                j = k
        return out

    def _ema_fallback(self, x, alpha):
        out = np.full(self.n, np.nan)
        s = pd.Series(x)
        for st, ln in zip(self.seg_starts, self.seg_len):
            seg = s.iloc[st:st + ln]
            out[st:st + ln] = seg.ewm(alpha=alpha, adjust=False).mean().to_numpy()
        return out

    def sma_nm(self, x, n, m=1.0):
        """TDX SMA(X,N,M)：alpha = M/N。"""
        return self.ema(x, m / n)

    def mad_same(self, x, n, chunk=2_000_000):
        """同窗平均绝对偏差：mean(|x_w - mean(x_w)|)，窗口 n（CCI 的原始 Lambert 定义）。

        分块 sliding_window_view 实现；窗口内含 NaN 则输出 NaN；段边界由 pos 屏蔽。
        """
        from numpy.lib.stride_tricks import sliding_window_view
        out = np.full(self.n, np.nan)
        step = max(chunk, 4 * n)
        start = 0
        while start < self.n:
            end = min(start + step, self.n)
            if end - start >= n:
                w = sliding_window_view(x[start:end], n)      # (m-n+1, n)
                if w.shape[0] > 0:
                    mu = np.nanmean(w, axis=1)
                    mad = np.nanmean(np.abs(w - mu[:, None]), axis=1)
                    tgt0 = start + n - 1
                    out[tgt0:tgt0 + len(mad)] = mad
            start = end
        out[self.pos < n - 1] = np.nan
        return out

    def dma(self, x, alpha):
        """TDX DMA(X, A)：可变 alpha 的 EMA，y = A*x + (1-A)*y'。A 为数组。"""
        out = np.full(self.n, np.nan)
        a = np.nan_to_num(np.asarray(alpha, float), nan=0.0)
        for st, ln in zip(self.seg_starts, self.seg_len):
            y = x[st]
            out[st] = y
            for i in range(st + 1, st + ln):
                y = a[i] * x[i] + (1.0 - a[i]) * y
                out[i] = y
        return out

    def cumsum(self, x):
        """段内累计（每段从 0 起，含当根）。"""
        cs = np.cumsum(x)
        base = np.where(self.seg_starts > 0, cs[self.seg_starts - 1], 0.0)
        # np.where 对空段安全；base 长度=S
        return cs - np.repeat(base, self.seg_len)

    def kama(self, x, n=10, fast=2, slow=30):
        """Kaufman 自适应均线（若需要）。含 NaN 走逐段循环。"""
        out = np.full(self.n, np.nan)
        er_num = np.abs(x - self.ref(x, n))
        er_den = self.sum(np.abs(x - self.ref(x, 1)), n)
        with np.errstate(invalid="ignore", divide="ignore"):
            er = np.where(er_den > 0, er_num / er_den, np.nan)
        sc = (er * (2.0 / (fast + 1) - 2.0 / (slow + 1)) + 2.0 / (slow + 1)) ** 2
        if np.isnan(sc).any():
            # 有 NaN（热身期），逐段递推：NaN 的 sc 视为跳过（沿用前值）
            for st, ln in zip(self.seg_starts, self.seg_len):
                y = np.nan
                for i in range(st, st + ln):
                    if np.isnan(x[i]):
                        y = np.nan
                    elif np.isnan(y):
                        y = x[i]
                    elif np.isnan(sc[i]):
                        y = y
                    else:
                        y = sc[i] * x[i] + (1 - sc[i]) * y
                    out[i] = y
            return out
        raise RuntimeError("kama fast path 未实现（此分支不应到达）")


# ---------- 元素级工具 ----------
def sign(x):
    return np.sign(x)


def nz(x, fill=0.0):
    return np.where(np.isnan(x), fill, x)
