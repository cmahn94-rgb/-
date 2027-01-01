"""
entry_study.py — 안정 전략 '매수 조건' 비교 연구 (v5.33)
=========================================================
[왜 필요한가]
손절·목표를 아홉 가지로 바꿔도 안정 전략은 전부 마이너스였다.
그러면 파는 규칙이 아니라 '사는 조건'이 문제일 가능성이 크다.
실전 거래는 40건뿐이라, 감시 종목의 5년치 주가로 후보 조건들을 비교한다.

[중학생 설명]
똑같은 방식으로 팔되 '언제 사는지'만 바꿔서 시합을 붙인다.
'아무 때나 샀을 때'보다도 못하면, 그 조건은 도움이 안 되는 것이다.

[속지 않기 위한 장치]
  - 신호가 난 '다음 날'부터만 매매한다 (미래 정보 금지)
  - 수수료·세금을 뺀다. 같은 종목을 들고 있는 동안 나온 신호는 세지 않는다
  - 기간을 앞 60% / 뒤 40%로 나눠 '양쪽 모두' 좋아야 합격 (우연 걸러내기)
  - 지금 살아남은 큰 회사들만 시험하므로 수익률이 실제보다 좋게 나온다
    → 절대 수익률이 아니라 '아무 때나'와의 차이를 본다

매수 조건을 자동으로 바꾸지는 않는다. 결과는 참고용이다.
"""

import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from indicators import calc_bollinger_bands, calc_macd, calc_rsi
from performance_tracker import _trade_stats, simulate_trade
from signals import precompute_stoch_cci
from strategy_utils import get_benchmark_close, get_trade_costs, last_closed_date

_KST = ZoneInfo("Asia/Seoul")
_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "entry_study.json")
STUDY_VERSION = 1       # 후보 조건을 바꾸면 올린다 → 다음 실행에서 다시 계산
STUDY_EVERY_DAYS = 7    # 며칠마다 다시 계산할지
MIN_TRADES = 30         # 앞·뒤 기간 각각 이 건수는 있어야 판정한다
BASE = "아무 때나 (비교 기준)"
CURRENT = "지금 방식 (RSI 40 미만 + 점수, 근사)"


def _flat(df) -> pd.DataFrame | None:
    """yfinance의 2단 제목을 풀고 시간대·빈 줄을 정리한다."""
    if df is None or len(df) == 0:
        return None
    out = pd.DataFrame({c: df[c].squeeze() for c in ("Open", "High", "Low", "Close", "Volume")})
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    return out.dropna(subset=["Open", "High", "Low", "Close"])


def entry_rules(df: pd.DataFrame, bench=None) -> dict:
    """
    날짜마다 '오늘 종가 기준으로 매수 신호인가'를 조건별로 계산한다.
    모든 값은 그날까지의 자료만 쓴다.
    """
    c, v = df["Close"], df["Volume"]
    ma20, ma50, ma200 = (c.rolling(n).mean() for n in (20, 50, 200))
    rsi = calc_rsi(c)
    hist = calc_macd(c)[2]
    _, _, cci = precompute_stoch_cci(df, c)

    # 최근 60일 동안 지수보다 얼마나 더 올랐나
    강함 = pd.Series(0.0, index=c.index)
    if bench is not None and len(bench):
        b = bench.dropna()
        if getattr(b.index, "tz", None) is not None:
            b = pd.Series(b.values, index=b.index.tz_localize(None))
        b = b.reindex(c.index, method="ffill")
        강함 = c.pct_change(60, fill_method=None) - b.pct_change(60, fill_method=None)

    # 지금 방식: signals.py의 차트 점수를 옮긴 것.
    # 재무·수급·뉴스는 과거 자료가 없어 빠졌으므로 '근사'다.
    추세 = (c > ma20) & (ma20 > ma20.shift())
    거래량 = v > v.rolling(20).mean() * 1.3
    macd전환 = (hist > 0) & (hist.shift() <= 0)
    축 = 1 + 추세.astype(int) + 거래량.astype(int) + macd전환.astype(int) + (강함 > 0).astype(int)
    점수 = (추세.astype(int) + 거래량.astype(int) + (c <= ma20).astype(int) + macd전환.astype(int)
            + (축 >= 3).astype(int) + (cci < -100).astype(int) + (강함 > 0.10).astype(int))
    지금 = (rsi < 40) & (점수 >= 3) & (축 >= 2)

    장기상승 = (c > ma200) & (ma200 > ma200.shift(20))
    준비됨 = ma200.shift(20).notna()      # 모든 조건을 같은 기간에서 비교한다
    규칙 = {
        BASE: pd.Series(True, index=c.index),
        CURRENT: 지금,
        "지금 방식 + 200일선 위": 지금 & 장기상승,
        "상승 추세 속 눌림 (200일선 위, RSI 45 미만)": 장기상승 & (rsi < 45),
        "눌림 뒤 반등 확인 (RSI 40 회복)": 장기상승 & (rsi >= 40) & (rsi.shift() < 40),
        "강한 종목이 20일선 회복": (장기상승 & (ma50 > ma200) & (강함 > 0)
                                   & (c > ma20) & (c.shift() <= ma20.shift())),
    }
    return {k: (s & 준비됨).fillna(False).astype(bool) for k, s in 규칙.items()}


def entry_prices(df: pd.DataFrame) -> pd.Series:
    """리포트와 같은 지정가: 볼린저 하단과 (종가-ATR) 중 높은 값, 단 종가보다 5% 넘게 낮추지 않음."""
    c = df["Close"]
    prev = c.shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    하단 = calc_bollinger_bands(c)[2]
    후보 = pd.concat([하단.where((하단 > 0) & (하단 < c)), c - tr.rolling(20).mean()], axis=1).max(axis=1)
    return 후보.fillna(c).clip(lower=c * 0.95)


def backtest_rule(df: pd.DataFrame, 신호: pd.Series, 진입: pd.Series, plan: dict) -> list:
    """신호를 차례로 매매한다. 반환: [(신호 날짜, 비용 뺀 수익률 %)]"""
    거래, 다음 = [], 0
    필요 = plan["order_bars"] + plan["hold_bars"]
    자리 = {d.strftime("%Y-%m-%d"): i for i, d in enumerate(df.index)}
    for i in (k for k, s in enumerate(신호.to_numpy()) if s):
        if i < 다음:
            continue                       # 아직 앞 거래가 안 끝났다
        r = simulate_trade(df.iloc[i + 1:i + 1 + 필요], float(진입.iloc[i]), plan)
        if r["상태"] == "보유중":
            break                          # 자료 끝 → 결과를 아직 모름
        다음 = 자리[r["청산일"]]
        if r["상태"] == "청산":
            거래.append((df.index[i], r["수익률"]))
    return 거래


def run_entry_study(종목목록: list, 가격조회함수, settings: dict) -> dict:
    """감시 종목 전체로 매수 조건을 비교하고 entry_study.json에 저장한다."""
    s = settings or {}
    지수 = {}
    for m, t in (("KR", "^KS11"), ("US", "^GSPC")):
        b = _flat(가격조회함수(t, period="5y"))
        지수[m] = b["Close"] if b is not None else get_benchmark_close(s, m)

    모음, 종목수 = {}, 0
    for 종목 in 종목목록:
        m = 종목.get("market", "")
        if m not in ("KR", "US"):
            continue
        try:
            df = _flat(가격조회함수(종목["ticker"], period="5y"))
            if df is None:
                continue
            df = df[df.index <= pd.Timestamp(last_closed_date(m))]
            if len(df) < 300:
                continue
            사는비용, 파는비용 = get_trade_costs(s, m)
            plan = {"stop_pct": float(s.get("STOP_LOSS", -5)), "t1_pct": float(s.get("TARGET_1", 12)),
                    "t2_pct": float(s.get("TARGET_2", 25)), "trail_pct": float(s.get("TRAILING_STOP", 8)),
                    "hold_bars": int(round(float(s.get("MAX_HOLDING_DAYS", 30)) * 5 / 7)),
                    "order_bars": int(s.get("ENTRY_ORDER_VALID_DAYS", 3)), "split": True,
                    "buy_cost": 사는비용, "sell_cost": 파는비용}
            진입 = entry_prices(df)
            for 이름, 신호 in entry_rules(df, 지수[m]).items():
                모음.setdefault(이름, []).extend(backtest_rule(df, 신호, 진입, plan))
            종목수 += 1
        except Exception as e:
            print(f"  ⚠️ 매수 조건 비교에서 {종목.get('ticker')} 제외: {e}")

    결과 = {"생성일": datetime.now(_KST).strftime("%Y-%m-%d"), "버전": STUDY_VERSION,
            "종목수": 종목수, "조건": []}
    날짜들 = sorted(d for d, _ in 모음.get(BASE, []))
    if not 날짜들:
        return 결과                        # 자료가 없으면 저장하지 않는다 → 다음 실행에서 재시도
    경계 = 날짜들[0] + (날짜들[-1] - 날짜들[0]) * 0.6
    결과["기간"] = f"{날짜들[0]:%Y-%m} ~ {날짜들[-1]:%Y-%m}"
    결과["경계"] = f"{경계:%Y-%m}"

    for 이름, 거래 in 모음.items():
        결과["조건"].append({
            "이름": 이름, **_trade_stats([r for _, r in 거래]),
            "앞": _trade_stats([r for d, r in 거래 if d <= 경계]),
            "뒤": _trade_stats([r for d, r in 거래 if d > 경계]),
        })
    기준 = next(r for r in 결과["조건"] if r["이름"] == BASE)
    for r in 결과["조건"]:
        # 합격: 앞·뒤 기간 모두 건수가 충분하고, 플러스이며, '아무 때나'보다 좋다
        r["합격"] = r is not 기준 and all(
            r[k]["n"] >= MIN_TRADES and r[k]["평균"] > max(0, 기준[k]["평균"]) for k in ("앞", "뒤"))
    with open(_FILE, "w", encoding="utf-8") as f:
        json.dump(결과, f, ensure_ascii=False, indent=2)
    return 결과


def study_due(오늘: str | None = None) -> bool:
    """다시 계산할 때가 됐는지 (일주일이 지났거나 후보 조건이 바뀌었을 때)."""
    try:
        with open(_FILE, encoding="utf-8") as f:
            js = json.load(f)
        지난날 = (datetime.strptime(오늘 or datetime.now(_KST).strftime("%Y-%m-%d"), "%Y-%m-%d")
                  - datetime.strptime(js["생성일"], "%Y-%m-%d")).days
        return js.get("버전") != STUDY_VERSION or 지난날 >= STUDY_EVERY_DAYS
    except Exception:
        return True


def format_entry_study(결과: dict) -> str:
    """리포트에 넣을 글. 결과가 없으면 빈 문자열."""
    if not 결과.get("조건"):
        return ""
    줄 = [f"🧪 *안정 전략 매수 조건 비교* ({결과['기간']}, {결과['종목수']}종목 · 비용 차감)"]
    for r in 결과["조건"]:
        줄.append(f"  {'✅' if r['합격'] else '▫️'} {r['이름']}: 건당 {r['평균']:+.2f}% · "
                  f"승률 {r['승률']}% ({r['n']}건) | 앞 {r['앞']['평균']:+.2f}% → 뒤 {r['뒤']['평균']:+.2f}%")
    if any(r["합격"] for r in 결과["조건"]):
        줄.append(f"  ✅ = {결과['경계']} 전후 모두 플러스이고 '아무 때나'보다 좋았던 조건")
    else:
        줄.append("  합격한 조건 없음 (앞·뒤 기간 모두 플러스이고 '아무 때나'보다 좋아야 합격)")
    줄.append("  ※ 지금도 남아 있는 큰 회사들만 시험해 실제보다 좋게 나옵니다. 자동 적용 안 함")
    return "\n".join(줄) + "\n"
