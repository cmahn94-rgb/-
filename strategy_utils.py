"""
strategy_utils.py — 안정·모멘텀 두 전략이 공유하는 공용 유틸
==============================================================
[목적]
듀얼 전략(signals.py 안정 + momentum.py 모멘텀)에서 똑같이 쓰던
로직을 한 곳에 모아 중복을 없애고 '두 전략의 가정이 항상 일치'하도록 보장한다.

[중학생 설명]
같은 계산(거래비용, 벤치마크 선택, 통화기호)을 두 파일에 따로 적어두면,
한쪽만 고쳤을 때 두 전략이 서로 다른 기준으로 돌아가 버린다.
실제로 거래비용 기본값이 두 파일에서 달랐다(버그). 여기 하나로 통일한다.

[안정봇 호환]
signals.py(안정 전략)는 기존 동작을 그대로 유지하기 위해 이 모듈을
강제로 쓰지 않는다. momentum.py와 신규 코드가 이 모듈을 사용한다.
거래비용 기본값은 안정봇 기준(commission 0.001 등)으로 통일했다.
"""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np


# ── 거래비용 기본값 (안정봇 기준으로 통일) ──
# 기존 momentum.py는 commission 0.00015 등 다른 값을 써서 두 전략의
# 백테스트가 불공정하게 비교됐다 → 안정봇 값으로 일치시킴.
_DEFAULT_COMMISSION = 0.001    # 수수료 0.1%
_DEFAULT_SLIPPAGE   = 0.0005   # 슬리피지 0.05%
_DEFAULT_KR_TAX     = 0.002    # 한국 거래세 0.2% (매도 시)


def get_trade_costs(settings: dict, market: str) -> tuple[float, float]:
    """
    매수/매도 거래비용을 반환한다. (두 전략 공통 가정)

    반환: (매수비용, 매도비용)
      매수비용 = 수수료 + 슬리피지
      매도비용 = 수수료 + 슬리피지 + 거래세(한국주식만)

    [중학생 설명]
    주식을 사고팔 때 수수료·세금이 빠진다. 백테스트가 이걸 무시하면
    "서류상 수익"이 실제보다 부풀려진다. 두 전략이 같은 비용을 쓰게 한다.
    """
    commission = float(settings.get("COMMISSION", _DEFAULT_COMMISSION))
    slippage   = float(settings.get("SLIPPAGE",   _DEFAULT_SLIPPAGE))
    거래세     = _DEFAULT_KR_TAX if market == "KR" else 0.0
    매수비용 = commission + slippage
    매도비용 = commission + slippage + 거래세
    return 매수비용, 매도비용


def get_benchmark_close(settings: dict, market: str):
    """
    상대강도(RS) 계산용 벤치마크 종가 시리즈를 반환한다.

    KR → KOSPI(BENCH_KR_CLOSE), US → S&P500(BENCH_US_CLOSE),
    크립토 등 → None (벤치마크 없음, RS 미적용)

    scheduler_job이 실행 시작 시 settings에 1회 주입한 값을 꺼내 쓴다.
    (종목마다 지수를 다시 다운로드하지 않음 → 네트워크 0)
    """
    if market == "US":
        return settings.get("BENCH_US_CLOSE")
    if market == "KR":
        return settings.get("BENCH_KR_CLOSE")
    return None


def get_currency_symbol(market: str) -> str:
    """시장에 맞는 통화 기호를 반환한다. (KR/크립토원화=₩, 그 외=$)"""
    return "₩" if market in ("KR", "CRYPTO_KRW") else "$"


def safe_atr(atr, 현재가: float, ratio: float = 0.02) -> float:
    """
    ATR 값이 비정상(None·NaN·0)이면 현재가의 ratio(기본 2%)로 대체한다.

    [중학생 설명]
    ATR(평균 변동폭)은 손절·포지션 크기 계산에 쓰는데, 데이터가 부족하면
    NaN이 나올 수 있다. 그럴 때 현재가의 2%를 임시 변동폭으로 써서
    계산이 멈추지 않게 한다.
    """
    try:
        v = float(atr)
        if np.isnan(v) or v <= 0:
            return 현재가 * ratio
        return v
    except (TypeError, ValueError):
        return 현재가 * ratio


# ── [v5.31] 시장별 날짜 계산 ─────────────────────────────────────
# (시간대, 개장 시각, 마감 시각) — 마감은 데이터 반영 지연을 생각해 15분 늦게 잡는다.
_SESSIONS = {
    "KR": (ZoneInfo("Asia/Seoul"),       time(9, 0),  time(15, 45)),
    "US": (ZoneInfo("America/New_York"), time(9, 30), time(16, 15)),
}


def _local_now(market: str, now=None):
    """지금 시각을 그 시장의 현지 시각으로 바꾼다. (크립토 일봉은 UTC 기준)"""
    tz = _SESSIONS[market][0] if market in _SESSIONS else ZoneInfo("UTC")
    return (now or datetime.now(tz)).astimezone(tz)


def signal_base_date(market: str, now=None) -> str:
    """
    신호의 '기준봉일'. 채점은 이 날짜의 '다음' 일봉부터 시작한다.

    [중학생 설명]
    한국 시각 1월 1일 새벽 5시는 뉴욕에선 아직 12월 31일이다.
    한국 날짜로 기록하면 미국의 1월 1일 장이 채점에서 통째로 빠진다.
    그래서 그 시장의 현지 날짜를 쓰고, 아직 개장 전이면 하루 전으로 잡는다.
    (개장 전에 나온 신호는 오늘 장부터 살 수 있기 때문)
    """
    t = _local_now(market, now)
    if market in _SESSIONS and t.time() < _SESSIONS[market][1]:
        t -= timedelta(days=1)
    return t.strftime("%Y-%m-%d")


def last_closed_date(market: str, now=None) -> str:
    """
    장이 '완전히 끝난' 마지막 날짜. 이 날짜까지의 일봉만 채점에 쓴다.

    [중학생 설명]
    장중에는 오늘 일봉의 '종가' 칸에 지금 가격이 들어 있다. 이걸 진짜 종가로
    착각하면 잠깐 떨어진 것뿐인데 손절로 기록된다. 그래서 끝난 날만 본다.
    """
    t = _local_now(market, now)
    if market not in _SESSIONS or t.time() < _SESSIONS[market][2]:
        t -= timedelta(days=1)
    return t.strftime("%Y-%m-%d")


# ── [v5.32] 시장 국면 필터 ────────────────────────────────────────
# [중학생 설명]
# 안정 전략은 '오르는 추세 속 잠깐 내린 종목(눌림목)'을 산다.
# 그런데 시장 전체가 내려가는 중이면, 눌림목이 아니라 '계속 떨어지는 칼날'이 된다.
# 실제로 7~9월(상승장)엔 건당 +2.7%였는데 10~12월(하락장)엔 건당 -4.8%였다.
# 그래서 "지수(코스피·S&P500)가 이동평균선 위에 있나?"로 시장 날씨를 먼저 본다.
#
# [미래 정보 금지]
# 신호가 나온 날 지수 종가는 아직 확정 전일 수 있으므로(아침 실행 등),
# '그 전 거래일까지'의 종가만 보고 판단한다. 백테스트가 미래를 엿보면 안 된다.

REGIME_FILTER_RULES = {
    # 규칙 이름: (이동평균 일수, 이동평균이 올라가는 중이어야 하는지)
    "ma20":    (20,  False),
    "ma60":    (60,  False),
    "ma120":   (120, False),
    "ma60_up": (60,  True),
}
REGIME_FILTER_LABELS = {
    "off":     "필터 없음",
    "ma20":    "지수 > 20일선",
    "ma60":    "지수 > 60일선",
    "ma120":   "지수 > 120일선",
    "ma60_up": "지수 > 60일선 & 60일선 상승",
}


def index_regime_ok(bench_close, 기준일: str | None, rule: str):
    """
    기준일 '전 거래일'까지의 지수로 시장 필터 통과 여부를 판정한다.

    Args:
        bench_close: 지수 종가 Series (날짜 인덱스)
        기준일: "YYYY-MM-DD" (그 시장의 현지 날짜). None이면 가장 최근 종가 기준(오늘 판정용)
        rule: REGIME_FILTER_RULES의 키, "off"면 항상 통과

    반환: True(통과) / False(차단) / None(데이터 부족 → 판단 불가)
    """
    if rule == "off":
        return True
    if rule not in REGIME_FILTER_RULES or bench_close is None:
        return None
    try:
        import pandas as pd
        s = bench_close.dropna()
        idx = s.index
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        s = pd.Series(s.values, index=idx)
        if 기준일:
            s = s[s.index < pd.Timestamp(기준일)]      # 전 거래일까지만
        n, need_up = REGIME_FILTER_RULES[rule]
        if len(s) < n + 6:
            return None
        ma = s.rolling(n).mean()
        통과 = float(s.iloc[-1]) > float(ma.iloc[-1])
        if need_up:
            통과 = 통과 and float(ma.iloc[-1]) > float(ma.iloc[-6])   # 5거래일 전보다 상승
        return bool(통과)
    except Exception:
        return None


def regime_rule_from_settings(settings: dict) -> str:
    """
    settings.txt 숫자 설정 → 필터 규칙 이름.
      REGIME_FILTER_MA = 0(끔) / 20 / 60 / 120
      REGIME_FILTER_RISING = 1 이면 '이동평균선도 상승 중'까지 요구 (60일선에만 적용)
    (settings.txt 로더는 숫자만 읽으므로 규칙을 숫자로 받는다)
    """
    try:
        ma = int(float((settings or {}).get("REGIME_FILTER_MA", 0)))
        rising = int(float((settings or {}).get("REGIME_FILTER_RISING", 0)))
    except (TypeError, ValueError):
        return "off"
    if ma == 60 and rising:
        return "ma60_up"
    return {20: "ma20", 60: "ma60", 120: "ma120"}.get(ma, "off")


def regime_ref_date(sig: dict) -> str | None:
    """
    과거 신호를 필터로 검증할 때 쓸 기준일.

    [중학생 설명]
    v5.31부터는 현지 날짜(기준봉일)가 기록돼 그대로 쓰면 된다.
    그 전의 미국 신호는 한국 날짜라서, 새벽 신호는 뉴욕 날짜보다 하루 빠르다.
    그대로 쓰면 아직 안 끝난 장의 종가를 미리 본 셈이 되므로 하루 앞당긴다.
    """
    if sig.get("기준봉일"):
        return sig["기준봉일"]
    날짜 = sig.get("날짜")
    if 날짜 and sig.get("market") == "US":
        d = datetime.strptime(날짜, "%Y-%m-%d") - timedelta(days=1)
        return d.strftime("%Y-%m-%d")
    return 날짜


def index_move_line(settings: dict, now=None) -> str:
    """
    코스피·S&P500의 최근 하루 등락을 주가 자료로 계산한 한 줄. (v5.34)

    [중학생 설명]
    기사 속 등락률은 며칠 전 것일 수 있다. 숫자는 AI에게 맡기지 않고
    실제 지수 값으로 계산하고, 며칠 날짜의 값인지 같이 적는다.
    """
    칸 = []
    for market, 이름 in (("KR", "코스피"), ("US", "S&P500")):
        bench = get_benchmark_close(settings, market)
        s = bench.dropna() if bench is not None else []
        if len(s) < 2:
            continue
        날 = s.index[-1]
        상태 = "종가" if 날.strftime("%Y-%m-%d") <= last_closed_date(market, now) else "장중"
        등락 = (float(s.iloc[-1]) / float(s.iloc[-2]) - 1) * 100
        칸.append(f"{이름} {등락:+.2f}% ({날:%m/%d} {상태})")
    return f"📊 {' | '.join(칸)}\n" if 칸 else ""
