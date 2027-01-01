"""
market_phase.py — 시장 국면 5단계 감지 + 국면별 동적 임계값
=============================================================
[v2 수정 내역]

🔴 버그 수정:
  1) ^KS200 → ^KS11 통일 (KS200은 yfinance 불안정, bear_score와 불일치)
  2) ^VKOSPI → ^VIX 대체 (VKOSPI yfinance 지원 불안정 → vix=0 고착 방지)
  3) ma20_5d iloc[-6] → 안전한 인덱스 접근 + nan 방어 코드 추가
  4) _calc_bear_score() 중복 다운로드 제거 → 데이터 재활용으로 통합

🟡 설계 개선:
  1) KR/US 시장 분리 감지: 23:30 미국장은 S&P500 기준 국면 별도 적용
  2) 횡보 조건 완화: MA 차이 1.5%→3%, RSI 범위 40~55→38~58
  3) bear_score 1개일 때 STRONG_BULL 억제 로직 추가
  4) API 호출 횟수 5~6회 → 3회로 축소 (실행 시간 단축)
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from zoneinfo import ZoneInfo
from datetime import datetime

import numpy as np
import pandas as pd

# ④ 수정: get_price_data 사용 → bulk_download 캐시 활용
from data_loader import get_price_data as _get_price, get_vix_from_fred as _get_vix_fred


class Phase(Enum):
    STRONG_BULL = "🚀 강한상승"
    MILD_BULL   = "📈 완만한상승"
    SIDEWAYS    = "↔️ 횡보박스권"
    CORRECTION  = "📉 조정하락"
    PANIC       = "🔴 급락패닉"


PHASE_CONFIG = {
    # [중요] RSI는 게이트 전용(점수 제외) → 기본점수 최대 5점(기존 6점).
    # 국면별 임계값을 1씩 낮춰 동일한 선별력 유지.
    # 리포트 표시 임계값 = signals.py 실제 판정 임계값 (불일치 없음).
    Phase.STRONG_BULL: {"score_threshold": 1, "description": "강한 상승장 — 모멘텀 전략, 임계값 완화"},
    Phase.MILD_BULL:   {"score_threshold": 2, "description": "완만한 상승 — 추세추종 + 눌림목"},
    Phase.SIDEWAYS:    {"score_threshold": 3, "description": "횡보 박스권 — 과매도 반등 위주"},
    Phase.CORRECTION:  {"score_threshold": 4, "description": "조정·하락 — 비중 축소, 반등 신호만"},
    Phase.PANIC:       {"score_threshold": 5, "description": "급락 패닉 — 현금 확대, 극단 과매도만"},
}


@dataclass
class PhaseResult:
    phase: Phase
    score_threshold: int
    description: str
    ma20: float = 0.0
    ma60: float = 0.0
    rsi:  float = 0.0
    vix:  float = 0.0
    bear_score: int = 0
    usdkrw: float = 0.0        # USD/KRW 환율 (0이면 수집 실패)
    usdkrw_trend: str = ""     # 상승/하락/횡보
    # 추가: 미국장 국면 (23:30 실행 시 US 기준 병렬 판단)
    us_phase: Phase | None = None


def detect_market_phase(market: str = "KR", current_vix: float | None = None) -> PhaseResult:
    """
    현재 시장 국면을 감지하고 적절한 매수 임계값을 반환한다.

    [개선 내용]
    - KR 실행: KOSPI(^KS11) 기준 국면 감지
    - US (v5.31): S&P500만으로 따로 판단. 한국장 사정이 미국 종목에 섞이지 않는다.
    - VIX: scheduler_job이 미리 주입한 current_vix를 우선 사용.
           없으면 ^VIX 직접 다운로드 시도 (period="5d" 캐시 활용).
           ^VIX도 실패하면 0으로 처리.

    Args:
        current_vix: scheduler_job이 bulk_download 후 주입한 VIX 값.
                     None이면 자체 다운로드 시도.
    반환값: PhaseResult (국면 + 임계값 + 세부 지표)
    """
    from indicators import calc_rsi as _calc_rsi
    # ④ yf.download 제거 — _get_price (get_price_data) 사용

    ma20 = ma60 = rsi = vix = 0.0
    bear_score = 0
    usdkrw = 0.0          # try 블록 밖에서 초기화 (locals() 버그 방지)
    usdkrw_trend = "횡보"  # try 실패 시 기본값 보장
    phase = Phase.SIDEWAYS  # 기본값 (오류 시 보수적)
    us_phase = None

    try:
        # ── 1) 공통: VIX + S&P500 ──────────────────────────────────
        sp_df  = _get_price("^GSPC", period="1y")

        # VIX: scheduler_job이 bulk_download 후 미리 주입한 값을 우선 사용.
        # 기존 문제: period="3mo"는 bulk_download 캐시에 없어서 매번 재다운로드
        # → yfinance에서 ^VIX가 가끔 실패 → VIX=0으로 국면 판단 오작동
        # 수정: 주입된 값을 그대로 쓰고, 없으면 period="5d"(캐시 있음)로 폴백
        if current_vix is not None and current_vix > 0:
            vix = float(current_vix)
            vix_df = None
        else:
            # 1순위: yfinance ^VIX
            vix_df = _get_price("^VIX", period="5d")
            if vix_df is not None and len(vix_df) > 0:
                vix_close = vix_df["Close"].squeeze()
                vix = float(vix_close.iloc[-1]) if not pd.isna(vix_close.iloc[-1]) else 0.0
            else:
                vix_df = None
            # 2순위: FRED VIXCLS (^VIX 차단 시 폴백) — data_loader 헬퍼 재사용
            if vix == 0.0:
                _fred_vix = _get_vix_fred()
                if _fred_vix is not None and _fred_vix > 0:
                    vix = _fred_vix

        # ── [v5.31] US 전용: S&P500 + VIX만으로 판단하고 끝낸다 ──────
        if market == "US":
            if sp_df is not None and len(sp_df) >= 60:
                sp_close = sp_df["Close"].squeeze()
                sp_ma20s = sp_close.rolling(20).mean()
                ma20 = _safe_float(sp_ma20s.iloc[-1])
                ma60 = _safe_float(sp_close.rolling(60).mean().iloc[-1])
                rsi  = _safe_float(_calc_rsi(sp_close, 14).iloc[-1])
                bear_score = _calc_bear_score_from_data(sp_df, None, vix_df)
                phase = _classify(_safe_float(sp_close.iloc[-1]), ma20, ma60,
                                  _safe_float(sp_ma20s.iloc[-6]), rsi, vix, bear_score)
            else:
                print("⚠️ S&P500 데이터 부족 → 횡보 기본값 적용")
            cfg = PHASE_CONFIG[phase]
            return PhaseResult(phase=phase, score_threshold=cfg["score_threshold"],
                               description=cfg["description"], ma20=ma20, ma60=ma60,
                               rsi=rsi, vix=vix, bear_score=bear_score, us_phase=phase)

        # ── 2) KR 기준 국면 ──────────────────────────────────────
        ks_df = _get_price("^KS11", period="1y")

        if ks_df is not None and len(ks_df) >= 60:
            close = ks_df["Close"].squeeze()
            ma20  = _safe_float(close.rolling(20).mean().iloc[-1])
            ma60  = _safe_float(close.rolling(60).mean().iloc[-1])
            # [버그3 수정] iloc[-6] 대신 안전하게 최근 6일 평균의 5일 전 값 사용
            ma20_series = close.rolling(20).mean()
            ma20_5d = _safe_float(
                ma20_series.iloc[-6] if len(ma20_series) >= 6 else ma20_series.iloc[0]
            )
            current = _safe_float(close.iloc[-1])
            rsi_series = _calc_rsi(close, 14)
            rsi = _safe_float(rsi_series.iloc[-1])

            # [버그4 수정] bear_score를 이미 다운로드한 데이터로 계산 (중복 제거)
            bear_score = _calc_bear_score_from_data(sp_df, ks_df, vix_df)

            # USD/KRW 환율 수집 + bear_score 보정
            usdkrw, usdkrw_trend = _get_usdkrw()
            if usdkrw > 0:
                if usdkrw >= 1400 and usdkrw_trend == "상승":
                    bear_score += 1  # 환율 급등 = 외국인 이탈 압력
                    print(f"  ⚠️ 환율 {usdkrw:,.0f}원 상승 추세 → bear_score +1")
                elif usdkrw <= 1280 and usdkrw_trend == "하락":
                    bear_score = max(0, bear_score - 1)  # 환율 하락 = 외국인 유입
                    print(f"  ✅ 환율 {usdkrw:,.0f}원 하락 추세 → bear_score -1")

            phase = _classify(current, ma20, ma60, ma20_5d, rsi, vix, bear_score)
        else:
            print("⚠️ KOSPI 데이터 부족 → 횡보 기본값 적용")
            phase = Phase.SIDEWAYS

    except Exception as e:
        print(f"⚠️ 시장 국면 감지 오류: {e}")
        phase = Phase.SIDEWAYS

    cfg = PHASE_CONFIG[phase]
    return PhaseResult(
        phase=phase,
        score_threshold=cfg["score_threshold"],
        description=cfg["description"],
        ma20=ma20, ma60=ma60, rsi=rsi, vix=vix,
        bear_score=bear_score,
        usdkrw=usdkrw,            # 명시적 변수 참조 (locals() 제거)
        usdkrw_trend=usdkrw_trend,
        us_phase=us_phase,
    )




def _get_usdkrw() -> tuple[float, str]:
    """
    USD/KRW 환율과 추세를 수집한다.

    [중학생 설명]
    환율은 외국인 투자자가 한국 주식을 살 때 얼마나 불리한지를 보여준다.
    원화가 약해지면(환율 상승) 외국인이 한국 주식을 팔고 나가는 경향이 있다.
    반대로 원화가 강해지면(환율 하락) 외국인이 돈을 더 벌 수 있어 들어오는 경향.

    환율 기준 국면 보정:
    - 환율 1,400원 이상 + 상승 추세 → bear_score +1 (외국인 이탈 압력)
    - 환율 1,280원 이하 + 하락 추세 → bear_score -1 (외국인 유입 지지)
    - 그 외                         → bear_score 0 (중립)

    수집 순서: yfinance(KRW=X) → exchangerate-api.com (무료, 키 불필요)
    반환값: (환율 숫자, "상승"/"하락"/"횡보")
    """
    import requests

    rate = 0.0
    trend = "횡보"

    # ── 소스 1: get_price_data (캐시 활용) ───────────────
    try:
        df = _get_price("KRW=X", period="1mo")
        if df is not None and len(df) >= 5:
            close = df["Close"].squeeze()
            rate  = _safe_float(close.iloc[-1])
            # 5일 전 대비 추세 판단
            prev  = _safe_float(close.iloc[-6] if len(close) >= 6 else close.iloc[0])
            if rate > 0 and prev > 0:
                change = (rate - prev) / prev * 100
                trend = "상승" if change > 0.5 else ("하락" if change < -0.5 else "횡보")
            if rate > 100:  # 정상 범위 확인 (KRW는 1000~1500 사이)
                print(f"  💱 USD/KRW (yfinance): {rate:,.1f}원 ({trend})")
                return rate, trend
    except Exception:
        pass

    # ── 소스 2: exchangerate-api.com + 캐시 파일로 추세 계산 ──
    # ⑬ 수정: 이전 환율을 .usdkrw_cache에 저장 → 다음 호출에서 추세 계산 가능
    try:
        import os as _os_fx
        _cache_path = _os_fx.path.join(
            _os_fx.path.dirname(_os_fx.path.abspath(__file__)), ".usdkrw_cache"
        )
        resp = requests.get(
            "https://api.exchangerate-api.com/v4/latest/USD",
            timeout=8
        )
        if resp.status_code == 200:
            data = resp.json()
            rate = float(data.get("rates", {}).get("KRW", 0))
            if rate > 100:
                # 이전 환율 읽기
                prev_rate = 0.0
                try:
                    prev_rate = float(open(_cache_path).read().strip())
                except Exception:
                    pass
                # 추세 계산
                if prev_rate > 0:
                    chg = (rate - prev_rate) / prev_rate * 100
                    trend = "상승" if chg > 0.3 else ("하락" if chg < -0.3 else "횡보")
                # 현재 환율 캐시 저장
                try:
                    open(_cache_path, "w").write(str(rate))
                except Exception:
                    pass
                print(f"  💱 USD/KRW (exchangerate-api): {rate:,.1f}원 ({trend})")
                return rate, trend
    except Exception:
        pass

    print("  ⚠️ USD/KRW 환율 수집 실패 → 국면 판단에서 제외")
    return 0.0, "횡보"

def _safe_float(val) -> float:
    """NaN/None/Series를 안전하게 float으로 변환. 실패 시 0.0 반환."""
    try:
        v = float(val)
        return 0.0 if (v != v) else v  # nan 체크
    except Exception:
        return 0.0


def _classify(price, ma20, ma60, ma20_prev, rsi, vix, bear_score) -> Phase:
    """
    국면을 분류한다.

    [개선 내용]
    - bear_score=1 이어도 RSI/VIX 조건 추가 체크 (STRONG_BULL 억제)
    - 횡보 조건 완화: MA 차이 1.5%→3%, RSI 38~58 (기존 40~55)
    - 모든 인자 0.0 시 SIDEWAYS 반환 (방어)
    """
    # 모든 값이 0이면 데이터 없는 것 → 기본값
    if ma20 == 0.0 and ma60 == 0.0:
        return Phase.SIDEWAYS

    ma20_rising = (ma20 > ma20_prev * 1.001) if ma20_prev > 0 else False

    # 복합 하락 신호 2개 이상 → 패닉 또는 조정
    if bear_score >= 2:
        if rsi < 30 and vix > 25:
            return Phase.PANIC
        return Phase.CORRECTION

    # 극단적 패닉: MA60 아래 + RSI 과매도 + VIX 급등
    if price < ma60 and rsi < 30 and vix > 25:
        return Phase.PANIC

    # 조정: MA20 아래 OR MA20이 MA60 아래로 꺾임
    if price > 0 and ma20 > 0 and (price < ma20 or (ma60 > 0 and ma20 < ma60 * 0.99)):
        return Phase.CORRECTION

    # [설계1 개선] bear_score=1이면 STRONG_BULL 억제
    if bear_score >= 1:
        if price > ma20 > ma60:
            if rsi > 60 and ma20_rising:
                return Phase.MILD_BULL  # STRONG_BULL 대신 MILD_BULL
            return Phase.MILD_BULL
        return Phase.SIDEWAYS

    # [설계4 개선] 횡보: 조건 완화 (MA 차이 3%, RSI 38~58)
    if ma60 > 0 and abs(ma20 - ma60) / ma60 < 0.030 and 38 <= rsi <= 58:
        return Phase.SIDEWAYS

    # 상승 구간
    if price > ma20 > ma60:
        if rsi > 60 and ma20_rising:
            return Phase.STRONG_BULL
        return Phase.MILD_BULL

    return Phase.SIDEWAYS


def _more_conservative(phase_kr: Phase, phase_us: Phase | None) -> Phase:
    """
    KR과 US 국면 중 더 보수적인(임계값 높은) 쪽을 반환한다.

    [이유]
    미국장(23:30) 실행 시 나스닥이 폭락해도 KOSPI 기준으로만 판단하면
    MILD_BULL이 나와 미국 종목에 위험하게 진입할 수 있다.
    두 국면 중 더 엄격한 쪽을 적용해 안전성을 높인다.
    """
    if phase_us is None:
        return phase_kr
    # 임계값이 높을수록 보수적
    kr_thr = PHASE_CONFIG[phase_kr]["score_threshold"]
    us_thr = PHASE_CONFIG[phase_us]["score_threshold"]
    return phase_kr if kr_thr >= us_thr else phase_us


def _calc_bear_score_from_data(
    sp_df: pd.DataFrame | None,
    ks_df: pd.DataFrame | None,
    vix_df: pd.DataFrame | None,
) -> int:
    """
    이미 다운로드한 데이터 + 선행지표로 하락 레짐 점수를 계산한다.

    [선행지표 추가 — 수정 이유]
    MA200, KOSPI, VIX는 모두 후행 지표다.
    하락장이 시작되고 MA가 꺾인 다음에야 CORRECTION으로 바뀐다.
    이미 10~15% 빠진 뒤에 경고가 오는 문제를 개선하기 위해
    선행 지표 2가지를 추가한다:

    ① 10년물 국채금리(^TNX): 빠르게 오르면(전월 대비 +0.3%p 이상)
       기업 대출비용 상승 + 주식 밸류에이션 압박 → 선제 경고
       역사적으로 금리 급등 후 3~6개월 내 증시 조정 발생

    ② 시장 공포 지수 (^VVIX → ^VIX3M → VIX 5일 모멘텀 순 폴백):
       ^VVIX(VIX의 변동성)가 95↑ 또는 5일 평균 대비 +15% = 공포 가속
       ^VIX3M(3개월 VIX)가 25↑ = 중기 변동성 확대
       (구 ^PCCE/^PCALL Put/Call 비율은 yfinance 미존재로 제거됨)
       MA200/VIX보다 1~2주 앞서 반응하는 선행 지표
    """
    score = 0
    try:
        # S&P500: 현재가 < 200일 평균 * 0.95
        if sp_df is not None and len(sp_df) >= 200:
            sp = sp_df["Close"].squeeze()
            sp_ma200 = sp.rolling(200).mean()
            cur  = _safe_float(sp.iloc[-1])
            ma200 = _safe_float(sp_ma200.iloc[-1])
            if cur > 0 and ma200 > 0 and cur < ma200 * 0.95:
                score += 1

        # KOSPI: 현재가 < 200일 평균 * 0.95
        if ks_df is not None and len(ks_df) >= 200:
            ks = ks_df["Close"].squeeze()
            ks_ma200 = ks.rolling(200).mean()
            cur  = _safe_float(ks.iloc[-1])
            ma200 = _safe_float(ks_ma200.iloc[-1])
            if cur > 0 and ma200 > 0 and cur < ma200 * 0.95:
                score += 1

        # VIX: 현재 VIX > 30 또는 20일 평균의 1.3배 이상
        if vix_df is not None and len(vix_df) >= 20:
            vx = vix_df["Close"].squeeze()
            cur_vix = _safe_float(vx.iloc[-1])
            avg_vix = _safe_float(vx.rolling(20).mean().iloc[-1])
            if cur_vix > 0 and (cur_vix > 30 or (avg_vix > 0 and cur_vix > avg_vix * 1.3)):
                score += 1

    except Exception as e:
        print(f"⚠️ bear_score 후행지표 계산 오류: {e}")

    # ── 선행지표 ①: 10년물 국채금리 급등 ─────────────────────────
    try:
        tnx_df = _get_price("^TNX", period="3mo")
        if tnx_df is not None and len(tnx_df) >= 22:
            tnx = tnx_df["Close"].squeeze()
            현재_금리  = _safe_float(tnx.iloc[-1])
            한달전_금리 = _safe_float(tnx.iloc[-22])  # 약 1개월 전
            if 현재_금리 > 0 and 한달전_금리 > 0:
                금리_상승폭 = 현재_금리 - 한달전_금리  # %p 단위
                if 금리_상승폭 >= 0.3:  # 한 달 사이 0.3%p 이상 급등
                    score += 1
                    print(f"  ⚠️ 10Y 금리 급등 ({한달전_금리:.2f}% → {현재_금리:.2f}%, +{금리_상승폭:.2f}%p) → bear_score +1")
    except Exception as e:
        pass  # 금리 데이터 실패 시 무시 (yfinance 미지원 환경 대비)

    # ── 선행지표 ②: 시장 공포/헤지 수요 지표 ─────────────────────
    # ^PCCE(CBOE Equity Put/Call) 상장 폐지 + ^PCALL도 yfinance 미존재(매번 404).
    # → Put/Call 심볼 제거. 실제 존재하는 ^VVIX(VIX의 변동성) → ^VIX3M(3개월 VIX)만 사용.
    # 둘 다 실패하면 VIX 5일 급등 모멘텀으로 폴백.
    try:
        공포_지수_심볼 = None
        공포_df = None
        for sym in ["^VVIX", "^VIX3M"]:
            try:
                df_시도 = _get_price(sym, period="1mo")
                if df_시도 is not None and len(df_시도) >= 5:
                    공포_지수_심볼 = sym
                    공포_df = df_시도
                    break
            except Exception:
                continue

        if 공포_df is not None:
            공포 = 공포_df["Close"].squeeze()
            현재값 = _safe_float(공포.iloc[-1])
            평균값 = _safe_float(공포.rolling(5).mean().iloc[-1])
            if 공포_지수_심볼 == "^VVIX":
                발동 = 현재값 >= 95 or (평균값 > 0 and 현재값 > 평균값 * 1.15)
            else:  # ^VIX3M
                발동 = 현재값 >= 25
            if 발동:
                score += 1
                print(f"  ⚠️ 공포 지수 급등 ({공포_지수_심볼}={현재값:.2f}) → 하락 헤지 수요 증가 → bear_score +1")
        else:
            # 모든 공포 지수 실패 → VIX 5일 급등 모멘텀으로 대체
            if vix_df is not None and len(vix_df) >= 6:
                vx = vix_df["Close"].squeeze()
                vix_현재 = _safe_float(vx.iloc[-1])
                vix_5일전 = _safe_float(vx.iloc[-6])
                if vix_5일전 > 0 and vix_현재 / vix_5일전 >= 1.3:
                    score += 1
                    print(f"  ⚠️ VIX 5일 급등 ({vix_5일전:.1f}→{vix_현재:.1f}) → bear_score +1")
    except Exception:
        pass

    return score


# 하위 호환성 유지 (기존 코드가 _calc_bear_score()를 직접 호출하는 경우 대비)
def _calc_bear_score() -> int:
    """기존 호출 호환용. 새 코드에서는 _calc_bear_score_from_data() 사용."""
    sp_df  = _get_price("^GSPC", period="1y")
    ks_df  = _get_price("^KS11", period="1y")
    vix_df = _get_price("^VIX",  period="3mo")
    return _calc_bear_score_from_data(sp_df, ks_df, vix_df)


# ═══════════════════════════════════════════════════════════════
# 시장 폭(breadth) 기반 장세 판단 — 듀얼 전략 가중치 결정용
# K자 양극화 / 추세장 / 횡보 / 하락을 분류해서
# 안정·모멘텀 두 전략 중 어디에 무게를 둘지 정한다.
# ═══════════════════════════════════════════════════════════════

def classify_market_regime(분석결과목록: list, current_vix: float | None = None,
                           settings: dict | None = None) -> dict:
    """
    이미 분석한 종목들의 데이터로 '장세 유형'을 분류한다.

    [중학생 설명]
    지수만 보면 "오른다"지만, 실제로 오른 종목이 몇 개인지(breadth)를 보면
    장의 진짜 체력이 보인다. 삼성·하이닉스만 오르고 나머지가 다 빠지면
    그게 'K자 양극화'다. 이걸 자동 판별해서 어떤 전략을 쓸지 정한다.

    추가 네트워크 호출 없음 — 이미 분석한 결과 리스트만 집계한다.

    Args:
        분석결과목록: analyze_one 결과 dict들의 리스트 (당일상승률 등 포함)
        current_vix:  settings의 VIX 값

    반환:
      {
        "유형": "추세장"|"K자양극화"|"횡보장"|"하락장",
        "breadth": float,        # 상승 종목 비율 %
        "상승종목": int, "하락종목": int, "전체": int,
        "vix": float,
        "안정_가중": "주력"|"보조"|"침묵"|"현금",
        "모멘텀_가중": "주력"|"보조"|"끔",
        "한줄진단": str,
      }
    """
    vix = float(current_vix) if current_vix else 0.0

    # breadth 집계: 당일 상승/하락 종목 수
    상승, 하락, 전체 = 0, 0, 0
    급등 = 0  # +3% 이상 급등 종목 (모멘텀 후보)
    절대변동_합 = 0.0
    for r in 분석결과목록:
        if not r:
            continue
        변동 = r.get("변동률")
        if 변동 is None:
            continue
        전체 += 1
        절대변동_합 += abs(변동)
        if 변동 > 0:
            상승 += 1
        elif 변동 < 0:
            하락 += 1
        if 변동 >= 3.0:
            급등 += 1

    # 평균 절대변동률 — 횡보장 판별용 (변동이 작으면 방향성 없음)
    평균절대변동 = (절대변동_합 / 전체) if 전체 > 0 else 0

    if 전체 == 0:
        breadth = 50.0
    else:
        breadth = 상승 / 전체 * 100

    # ── 장세 분류 ──────────────────────────────────────────
    # breadth 낮음(소수만 상승) + 급등 종목 존재 = K자 양극화
    # breadth 균형 = 추세장
    # 변동 거의 없음 = 횡보
    # 하락 압도 + VIX 높음 = 하락장
    급등비율 = (급등 / 전체 * 100) if 전체 > 0 else 0

    # 평균 변동이 매우 작으면(±1% 미만) 방향 없는 횡보 우선
    if 평균절대변동 < 1.0 and 급등 == 0:
        유형 = "횡보장"
        안정, 모멘텀 = "보조", "끔"
        진단 = (f"방향성 약함(평균변동 {평균절대변동:.1f}%). "
                f"가짜 돌파 많아 모멘텀 비활성, 선별 대응.")
        return {
            "유형": 유형, "breadth": round(breadth, 1),
            "상승종목": 상승, "하락종목": 하락, "전체": 전체,
            "급등종목": 급등, "vix": round(vix, 1),
            "안정_가중": 안정, "모멘텀_가중": 모멘텀, "한줄진단": 진단,
        }

    # 장세 임계값 (settings.txt로 조정 가능, 없으면 기본값)
    # v5.20: 하드코딩 → 외부화. 성과 데이터 쌓이면 이 값들을 역보정 가능.
    _s = settings or {}
    _K_BREADTH = float(_s.get("REGIME_K_BREADTH", 35))   # K자: breadth 이 미만
    _K_VIX     = float(_s.get("REGIME_K_VIX", 18))       # K자: VIX 이 이상
    _BEAR_BREADTH = float(_s.get("REGIME_BEAR_BREADTH", 30))
    _BEAR_VIX     = float(_s.get("REGIME_BEAR_VIX", 25))
    _TREND_LOW    = float(_s.get("REGIME_TREND_BREADTH_LOW", 40))
    _TREND_HIGH   = float(_s.get("REGIME_TREND_BREADTH_HIGH", 65))
    _TREND_VIX    = float(_s.get("REGIME_TREND_VIX_MAX", 22))

    if breadth < _K_BREADTH and 급등 >= 1 and vix >= _K_VIX:
        유형 = "K자양극화"
        안정, 모멘텀 = "침묵", "주력"
        진단 = f"소수 종목 쏠림(breadth {breadth:.0f}%). 안정 침묵 정상, 모멘텀 위주 대응·손절 엄수."
    elif breadth < _BEAR_BREADTH and vix >= _BEAR_VIX:
        유형 = "하락장"
        안정, 모멘텀 = "현금", "끔"
        진단 = f"전반 약세(breadth {breadth:.0f}%, VIX {vix:.0f}). 현금 비중 확대, 역추세 매수 자제."
    elif _TREND_LOW <= breadth <= _TREND_HIGH and vix < _TREND_VIX:
        유형 = "추세장"
        안정, 모멘텀 = "주력", "보조"
        진단 = f"종목 고른 상승(breadth {breadth:.0f}%). 안정 전략 주력, 모멘텀 보조."
    elif breadth > _TREND_HIGH:
        유형 = "추세장"
        안정, 모멘텀 = "주력", "보조"
        진단 = f"광범위 강세(breadth {breadth:.0f}%). 안정 주력, 추격은 신중히."
    else:
        유형 = "횡보장"
        안정, 모멘텀 = "보조", "끔"
        진단 = f"방향성 약함(breadth {breadth:.0f}%). 가짜 돌파 많아 모멘텀 비활성, 선별 대응."

    return {
        "유형": 유형, "breadth": round(breadth, 1),
        "상승종목": 상승, "하락종목": 하락, "전체": 전체,
        "급등종목": 급등, "vix": round(vix, 1),
        "안정_가중": 안정, "모멘텀_가중": 모멘텀,
        "한줄진단": 진단,
    }
