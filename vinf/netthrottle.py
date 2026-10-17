# -*- coding: utf-8 -*-
"""全局按域名（主机）限速与退避（用户 2026-10-07 要求）：所有 job 与研究脚本共用。

规则：
- 每主机最小请求间隔（东财系默认 1 秒/请求；其余默认不限）；
- 拒连后按主机退避：东财系 3 小时（封禁期内每 3 小时至多 1 次尝试、每次 1 个请求），
  其余主机默认 10 分钟；
- 退避状态持久化 D:\\stockdb\\ops\\status\\net_state.json，并追加 ALERTS.md；
- 封禁期内 guard() 抛 DomainBlocked——调用方应跳过并记录，不得换镜像/指纹绕过。
"""
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from vinf.timeutil import now_cn, iso_cn

STATE_FILE = os.environ.get(
    "VINF_NET_STATE", r"D:\stockdb\ops\status\net_state.json")
ALERTS_FILE = os.environ.get(
    "VINF_ALERTS", r"D:\stockdb\ops\status\ALERTS.md")

# 规则按域名后缀匹配（state 按完整主机记录）
SUFFIX_MIN_INTERVAL = {"eastmoney.com": 1.0,          # 东财系 ≤1 请求/秒
                       "sinajs.cn": 1.0}               # 新浪 hq ≤1 请求/秒（ZCODE_BRIEF_AUCTION926）
SUFFIX_BACKOFF_S = {"eastmoney.com": 3 * 3600,        # 东财拒连退避 3 小时
                    "default": 600}                   # 其余 10 分钟

_lock = threading.Lock()
_state = None


def _now_cn():
    return iso_cn()                                   # aware ISO（与 ALERTS 其余行同口径）


def _load():
    global _state
    if _state is None:
        try:
            with open(STATE_FILE, encoding="utf-8") as _fh:
                _state = json.load(_fh)
        except Exception:
            _state = {}
    return _state


def _save():
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as _fh:
        json.dump(_state, _fh, ensure_ascii=False, indent=1)


def _rule(host, table):
    for suffix, v in table.items():
        if host == suffix or host.endswith("." + suffix):
            return v
    return table.get("default", 0)


class DomainBlocked(Exception):
    """主机处于拒连退避期。调用方应跳过并记录，不得绕过。"""


def guard(url):
    """请求前守卫：退避期抛 DomainBlocked；按最小间隔排队（全局锁内 sleep）。"""
    host = urllib.parse.urlparse(url).hostname or ""
    with _lock:
        st = _load()
        rec = st.get(host, {})
        until = rec.get("blocked_until", 0)
        if time.time() < until:
            raise DomainBlocked(
                f"{host} 拒连退避至 {now_cn().fromtimestamp(until):%H:%M:%S}"
                f"（每3小时至多1试，不得换镜像/指纹绕过）")
        min_iv = _rule(host, SUFFIX_MIN_INTERVAL)
        last = rec.get("last_req", 0)
        wait = min_iv - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        rec["last_req"] = time.time()
        rec["n_req"] = rec.get("n_req", 0) + 1
        st[host] = rec
        _save()
    return host


def report_failure(url_or_host, err=""):
    host = url_or_host if "." in url_or_host and "/" not in url_or_host else \
        (urllib.parse.urlparse(url_or_host).hostname or "")
    with _lock:
        st = _load()
        rec = st.get(host, {})
        backoff = _rule(host, SUFFIX_BACKOFF_S)
        rec["blocked_until"] = time.time() + backoff
        rec["last_err"] = f"{_now_cn()} {err}"[:200]
        st[host] = rec
        _save()
    _alert(f"{_now_cn()}\tnet:{host}\tblocked\t退避{backoff//60}分钟 "
           f"（{str(err)[:80]}）")
    return rec["blocked_until"]


def _alert(line):
    os.makedirs(os.path.dirname(ALERTS_FILE), exist_ok=True)
    with open(ALERTS_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _is_dns_error(e):
    """DNS 解析失败（gaierror/getaddrinfo）≠ 封禁——不记退避，由调用方重试。"""
    return "gaierror" in repr(e) or "getaddrinfo" in repr(e) or "nametoolong" in repr(e)




def _ssl_ctx():
    """SSL 上下文（REVIEW_084 五）：用 certifi CA 包解决联邦储备等站点证书
    校验失败。不关闭校验。"""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

def get(url, timeout=15, headers=None, dns_retry_s=5.0):
    """守卫版 GET：退避期抛 DomainBlocked；拒连记退避；DNS 失败同次运行内
    间隔 5 秒重试 1 次，仍失败上抛（不记退避，REVIEW_066）。"""
    guard(url)
    req = urllib.request.Request(url, headers=headers or
                                 {"User-Agent": "Mozilla/5.0 (research; vinf)"})
    _ctx = _ssl_ctx()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ctx) as r:
            return r.read()
    except urllib.error.HTTPError:
        raise                                             # 4xx/5xx 不算拒连
    except Exception as e:
        if _is_dns_error(e):
            import time as _t
            _t.sleep(dns_retry_s)
            try:                                          # DNS 重试 1 次
                with urllib.request.urlopen(
                        urllib.request.Request(url, headers=headers or
                                               {"User-Agent": "Mozilla/5.0 (research; vinf)"}),
                        timeout=timeout, context=_ctx) as r:
                    return r.read()
            except Exception as e2:
                if _is_dns_error(e2):
                    raise                                  # DNS 重试仍败：不记退避
                report_failure(url, repr(e2))
                raise
        report_failure(url, repr(e))                      # 拒连/重置：记退避
        raise


def post(url, data, timeout=15, headers=None, dns_retry_s=5.0):
    guard(url)
    req = urllib.request.Request(url, data=data, headers=headers or
                                 {"User-Agent": "Mozilla/5.0 (research; vinf)"})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx()) as r:
            return r.read()
    except urllib.error.HTTPError:
        raise
    except Exception as e:
        if _is_dns_error(e):
            import time as _t
            _t.sleep(dns_retry_s)
            try:
                with urllib.request.urlopen(
                        urllib.request.Request(url, data=data, headers=headers or
                                               {"User-Agent": "Mozilla/5.0 (research; vinf)"}),
                        timeout=timeout) as r:
                    return r.read()
            except Exception as e2:
                if _is_dns_error(e2):
                    raise
                report_failure(url, repr(e2))
                raise
        report_failure(url, repr(e))
        raise
