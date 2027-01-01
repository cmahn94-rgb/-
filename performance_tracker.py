"""
performance_tracker.py — 신호 성과 추적 시스템 (하이엔드 1순위)
================================================================
[목적]
봇이 낸 신호가 '실제로 맞았는지'를 기록하고 채점한다.
백테스트(과거 시뮬레이션)와 별개로, 실전에서 발생한 신호의
사후 결과를 누적해 "이 전략의 실제 승률"을 측정한다.

[중학생 설명]
지금까진 "이 종목 사라"고 알림만 보내고 끝이었다. 그게 맞았는지 틀렸는지
아무도 안 봤다. 이제는 신호를 낼 때마다 기록해두고, 며칠 뒤 실제 주가로
"목표 도달했나? 손절됐나?"를 채점한다. 그러면 "안정 전략 실제 승률 63%"
같은 진짜 성적표가 나온다. 이게 있어야 전략을 데이터로 개선할 수 있다.

[동작]
  1. 신호 발생 시 → record_signals()로 signal_log.json에 기록
  2. 다음 실행 시 → grade_pending_signals()로 미채점 신호를 현재가로 채점
  3. 리포트에 → get_performance_summary()로 누적 성적표 표시

[v5.31 변경] 수익률은 모두 거래비용 차감 후 / 장이 끝난 일봉만 사용 /
             시장 현지 날짜(기준봉일) 다음 날부터 채점

[채점 규칙 — v5.27: 리포트가 안내한 매매 계획을 그대로 재현]
  - 체결: 진입가는 지정가. 주문 유효기간(기본 3거래일) 안에 주가가 내려와야 체결.
          시가가 진입가보다 낮게 열리면 그 시가에 체결(갭하락 반영).
  - 안정: 1차 목표(+12%)에서 절반 매도 → 나머지는 2차 목표(+25%) 또는
          고점 대비 트레일링(-8%, 최소 본전) 또는 보유기한(21거래일) 종가로 청산.
          1차 전에는 종가가 손절선(-5%) 아래면 전량 손절.
  - 모멘텀: 익절(+5%) / 종가 손절(-2.5%) / 트레일링(-3%) / 보유기한(2거래일).
  - 결과: 최종 수익률 > +0.5% 승, < -0.5% 패, 그 사이 중립.
  - 같은 종목·같은 전략이 아직 보유 중일 때 또 나온 신호는 '중복'(통계 제외).

[저장 형식] signal_log.json
  {"signals": [{id, 날짜, ticker, name, market, 전략, 진입가, 목표가, 손절가,
                보유상한일, 상태, 채점일, 결과, 수익률}, ...]}
"""

import os
import json
import math
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from strategy_utils import get_trade_costs, last_closed_date, signal_base_date

_KST = ZoneInfo("Asia/Seoul")
_LOG_FILENAME = "signal_log.json"


def _log_path() -> str:
    """signal_log.json의 절대 경로 (이 파일과 같은 폴더)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), _LOG_FILENAME)


def _load_log() -> dict:
    """로그 파일을 읽는다. 없으면 빈 구조 반환."""
    path = _log_path()
    if not os.path.exists(path):
        return {"signals": []}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "signals" not in data:
            data["signals"] = []
        return data
    except Exception:
        return {"signals": []}


def _save_log(data: dict) -> bool:
    """로그 파일을 저장한다."""
    try:
        with open(_log_path(), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


# ════════════════════════════════════════════════════════════════
# 채점 로직 버전 — 이 값이 바뀌면 이전 기록은 새 기준으로 다시 채점된다
# (가격 데이터로 처음부터 다시 계산하므로 손실 없이 재채점 가능)
# ════════════════════════════════════════════════════════════════
GRADING_VERSION = "v5.31"

# 결과 판정 기준: 이 % 이내면 '중립' (수수료·오차 수준)
_NEUTRAL_BAND = 0.5


def _f(v, default=0.0) -> float:
    """숫자로 안전 변환. None·NaN·문자열 오류는 default로."""
    try:
        x = float(v)
        if math.isnan(x):
            return default
        return x
    except (TypeError, ValueError):
        return default


def _is_num(v) -> bool:
    """정상 숫자(NaN 아님)인지."""
    try:
        return not math.isnan(float(v))
    except (TypeError, ValueError):
        return False


# ── 매매 계획(Plan) ──────────────────────────────────────────────
def build_plan(sig: dict, settings: dict | None = None) -> dict:
    """
    신호 1건의 '매매 계획'을 만든다. (리포트가 사용자에게 안내한 규칙과 동일)

    [중학생 설명]
    채점은 "리포트대로 매매했다면 얼마 벌었나?"를 재현해야 정확하다.
    그래서 리포트에 적힌 손절·1차/2차 목표·트레일링·보유기간을 그대로 꺼내 쓴다.
    예전 기록에 값이 없으면 settings.txt 기본값으로 채운다.
    """
    s = settings or {}
    진입 = _f(sig.get("진입가"))
    전략 = sig.get("전략", "안정")
    매수비용, 매도비용 = get_trade_costs(s, sig.get("market", ""))   # v5.31

    # 손절 %: 기록된 손절가가 있으면 그것을 진입가 대비 %로 환산
    손절가 = _f(sig.get("손절가"))
    if 진입 > 0 and 손절가 > 0:
        stop_pct = (손절가 / 진입 - 1) * 100
    else:
        stop_pct = _f(s.get("M_STOP" if 전략 == "모멘텀" else "STOP_LOSS"),
                      -2.5 if 전략 == "모멘텀" else -5.0)

    if 전략 == "모멘텀":
        목표가 = _f(sig.get("목표가"))
        t1 = (목표가 / 진입 - 1) * 100 if 진입 > 0 and 목표가 > 0 else _f(s.get("M_TARGET"), 5.0)
        return {
            "stop_pct": stop_pct, "t1_pct": t1, "t2_pct": None,
            "trail_pct": _f(sig.get("트레일링"), _f(s.get("M_TRAIL"), 3.0)),
            "hold_bars": int(_f(sig.get("보유거래일"), _f(s.get("M_HOLD_DAYS"), 2))),
            "order_bars": int(_f(sig.get("주문유효일"), 1)),
            "split": False, "buy_cost": 매수비용, "sell_cost": 매도비용,
        }

    # 안정 전략: 분할 매도 계획
    t1 = _f(sig.get("목표1"), _f(s.get("TARGET_1"), 12.0))
    t2 = _f(sig.get("목표2"), _f(s.get("TARGET_2"), 25.0))
    # 보유기간: 새 기록은 거래일, 예전 기록(달력일 30)은 거래일로 환산(×5/7)
    if _is_num(sig.get("보유거래일")):
        hold = int(sig["보유거래일"])
    else:
        hold = int(round(_f(sig.get("보유상한일"), _f(s.get("MAX_HOLDING_DAYS"), 30)) * 5 / 7))
    return {
        "stop_pct": stop_pct, "t1_pct": t1, "t2_pct": t2,
        "trail_pct": _f(sig.get("트레일링"), _f(s.get("TRAILING_STOP"), 8.0)),
        "hold_bars": max(1, hold),
        "order_bars": int(_f(sig.get("주문유효일"), _f(s.get("ENTRY_ORDER_VALID_DAYS"), 3))),
        "split": True, "buy_cost": 매수비용, "sell_cost": 매도비용,
    }


def _bars_after(df, 발생일_str: str, 마감일_str: str | None = None):
    """
    신호 발생일 '다음 날'부터의 일봉만 잘라 정리한다.
    - 종가가 비어있는(NaN) 줄 제거 → 장중 미완성 봉 때문에 수익률이 nan 되던 버그 차단
    - 고가/저가/시가가 없으면 종가로 대체
    - 마감일_str을 주면 그날까지만 사용 → 장중 가격을 종가로 착각하지 않는다 (v5.31)
    """
    import pandas as pd
    if df is None or len(df) == 0 or "Close" not in df.columns:
        return None
    try:
        close = df["Close"].squeeze()
        out = pd.DataFrame({"Close": close})
        for col in ("Open", "High", "Low"):
            out[col] = df[col].squeeze() if col in df.columns else close
        out = out.dropna(subset=["Close"])
        for col in ("Open", "High", "Low"):
            out[col] = out[col].fillna(out["Close"])
        idx = out.index
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_localize(None)
        발생 = datetime.strptime(발생일_str, "%Y-%m-%d").date()
        마감 = datetime.strptime(마감일_str, "%Y-%m-%d").date() if 마감일_str else None
        mask = [d.date() > 발생 and (마감 is None or d.date() <= 마감) for d in idx]
        return out[mask]
    except Exception:
        return None


def _simulate_gross(bars, 진입가: float, plan: dict) -> dict:
    """
    일봉을 하루씩 넘기며 매매 계획대로 체결·청산을 재현한다. (채점 엔진의 심장)

    반환: {"상태": "보유중"|"미체결"|"청산",
           "수익률": float|None, "청산일": "YYYY-MM-DD"|None, "사유": str}

    [중학생 설명]
    ① 지정가 체결: 주문 유효기간 안에 저가가 진입가 이하로 내려온 날 체결.
    ② 체결 후 매일: 목표(장중 고가)·손절(종가)·트레일링(종가)·보유기한 순서로 검사.
    ③ 1차 목표에서 절반 팔면, 나머지는 고점 대비 트레일링(최소 본전)으로 지킨다.
    가격 순서를 하루 단위로 따라가므로 "먼저 일어난 일"이 결과를 정한다.
    """
    def _date(i):
        d = bars.index[i]
        return d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)[:10]

    if bars is None or 진입가 <= 0:
        return {"상태": "보유중", "수익률": None, "청산일": None, "사유": "데이터없음"}
    n = len(bars)

    # ① 체결
    fill_i, fill_px = None, None
    for i in range(min(n, plan["order_bars"])):
        lo = float(bars["Low"].iloc[i])
        if lo <= 진입가:
            op = float(bars["Open"].iloc[i])
            fill_px = op if 0 < op < 진입가 else 진입가   # 갭하락이면 시가 체결
            fill_i = i
            break
    if fill_i is None:
        if n >= plan["order_bars"]:
            return {"상태": "미체결", "수익률": 0.0,
                    "청산일": _date(plan["order_bars"] - 1), "사유": "지정가 미도달"}
        return {"상태": "보유중", "수익률": None, "청산일": None, "사유": "체결대기"}

    # 목표·손절 가격은 '리포트에 적힌 진입가' 기준 (사용자가 본 숫자 그대로)
    stop_px = 진입가 * (1 + plan["stop_pct"] / 100)
    t1_px = 진입가 * (1 + plan["t1_pct"] / 100)
    t2_px = 진입가 * (1 + plan["t2_pct"] / 100) if plan.get("t2_pct") else None
    trail = plan["trail_pct"] / 100

    남은 = 1.0          # 남은 보유 비중
    실현 = 0.0          # 실현 수익 (비중 가중, 소수)
    고점 = fill_px
    보유일 = 0

    def _ret(px):
        return px / fill_px - 1

    for i in range(fill_i, n):
        hi = float(bars["High"].iloc[i])
        cl = float(bars["Close"].iloc[i])
        첫날 = (i == fill_i)
        보유일 += 1

        # 목표 검사 (체결 당일은 체결-고가 순서를 알 수 없어 건너뜀)
        if not 첫날:
            if plan["split"]:
                if 남은 == 1.0 and hi >= t1_px:
                    실현 += 0.5 * _ret(t1_px); 남은 = 0.5
                if 남은 == 0.5 and t2_px and hi >= t2_px:
                    실현 += 0.5 * _ret(t2_px)
                    return {"상태": "청산", "수익률": 실현 * 100, "청산일": _date(i), "사유": "2차목표"}
            else:
                if hi >= t1_px:
                    return {"상태": "청산", "수익률": _ret(t1_px) * 100, "청산일": _date(i), "사유": "익절"}
        고점 = max(고점, hi)

        # 손절 / 트레일링 (종가 기준)
        if 남은 == 1.0:
            trail_px = 고점 * (1 - trail) if (not plan["split"] and trail > 0) else 0
            if cl <= stop_px:
                실현 += _ret(cl)
                return {"상태": "청산", "수익률": 실현 * 100, "청산일": _date(i), "사유": "손절"}
            if trail_px and cl <= trail_px and cl > stop_px and not 첫날:
                실현 += _ret(cl)
                return {"상태": "청산", "수익률": 실현 * 100, "청산일": _date(i), "사유": "트레일링"}
        else:
            보호선 = max(fill_px, 고점 * (1 - trail))      # 1차 익절 후엔 최소 본전
            if cl <= 보호선:
                실현 += 0.5 * _ret(cl)
                return {"상태": "청산", "수익률": 실현 * 100, "청산일": _date(i), "사유": "트레일링"}

        # 보유기한
        if 보유일 >= plan["hold_bars"]:
            실현 += 남은 * _ret(cl)
            return {"상태": "청산", "수익률": 실현 * 100, "청산일": _date(i), "사유": "기한청산"}

    return {"상태": "보유중", "수익률": None, "청산일": None, "사유": "보유중"}


def simulate_trade(bars, 진입가: float, plan: dict) -> dict:
    """
    매매를 재현한 뒤 수수료·슬리피지·거래세를 뺀 '실제 손에 남는' 수익률을 돌려준다.

    [중학생 설명] (v5.31)
    100만 원어치를 사면 수수료만큼 돈이 더 들고, 팔 때는 수수료와 세금을 떼인다.
    비용을 빼지 않으면 성적표가 실제보다 좋게 나온다.
    plan에 비용이 없으면 0으로 계산한다.
    """
    r = _simulate_gross(bars, 진입가, plan)
    if r["상태"] == "청산" and _is_num(r["수익률"]):
        매수비용 = _f(plan.get("buy_cost"))
        매도비용 = _f(plan.get("sell_cost"))
        r["비용전수익률"] = r["수익률"]
        r["수익률"] = ((1 + r["수익률"] / 100) * (1 - 매도비용) / (1 + 매수비용) - 1) * 100
    return r


def _verdict(수익률: float) -> str:
    """최종 수익률 → 승/패/중립."""
    if 수익률 > _NEUTRAL_BAND:
        return "승"
    if 수익률 < -_NEUTRAL_BAND:
        return "패"
    return "중립"


# ── 기록 ─────────────────────────────────────────────────────────
def record_signals(신호목록: list, 전략: str = "안정", 국면: "str | dict" = "") -> int:
    """
    신호를 로그에 기록한다.

    중복 방지 2단계:
      ① 같은 날·같은 종목·같은 전략은 1회
      ② 같은 종목·같은 전략이 아직 '보유중'(체결대기 포함)이면 기록 안 함
         → 이미 산 종목을 또 사라는 신호를 별도 거래로 세지 않는다.
         (실제로 META·003550이 각 9번씩 중복 기록돼 승패가 부풀려졌었다)

    반환: 새로 기록한 신호 수
    """
    if not 신호목록:
        return 0

    data = _load_log()
    오늘 = datetime.now(_KST).strftime("%Y-%m-%d")
    기존키 = {f"{s['날짜']}|{s['ticker']}|{s['전략']}" for s in data["signals"]}
    보유중 = {(s["ticker"], s["전략"]) for s in data["signals"] if s.get("상태") == "보유중"}

    추가 = 0
    for sig in 신호목록:
        ticker = sig.get("ticker", "")
        if not ticker:
            continue
        if f"{오늘}|{ticker}|{전략}" in 기존키 or (ticker, 전략) in 보유중:
            continue
        rec = {
            "id":         f"{오늘}_{ticker}_{전략}",
            "날짜":       오늘,
            "기준봉일":   signal_base_date(sig.get("market", "")),   # v5.31: 현지 기준
            "ticker":     ticker,
            "name":       sig.get("name", ""),
            "market":     sig.get("market", ""),
            "전략":       전략,
            # 국면이 dict면 그 종목 시장의 국면을 적는다 (v5.31)
            "국면":       (국면.get(sig.get("market", ""), "") if isinstance(국면, dict) else 국면),
            "진입가":     round(_f(sig.get("진입가")), 4),
            "목표가":     round(_f(sig.get("목표가")), 4),
            "손절가":     round(_f(sig.get("손절가")), 4),
            "보유상한일": int(_f(sig.get("보유상한일"), 30 if 전략 == "안정" else 2)),
            "상태":       "보유중",
            "채점일":     None,
            "결과":       None,
            "수익률":     None,
        }
        # 매매 계획 필드 (있으면 저장 → 채점이 리포트와 같은 규칙을 씀)
        for k in ("목표1", "목표2", "트레일링", "보유거래일", "주문유효일"):
            if _is_num(sig.get(k)):
                rec[k] = float(sig[k])
        data["signals"].append(rec)
        기존키.add(f"{오늘}|{ticker}|{전략}")
        보유중.add((ticker, 전략))
        추가 += 1

    if 추가:
        _save_log(data)
    return 추가


# ── 채점 ─────────────────────────────────────────────────────────
def _mark_duplicates(signals: list) -> int:
    """
    같은 종목·같은 전략의 앞선 거래가 아직 진행 중일 때 나온 신호를 '중복'으로 표시.
    (과거 기록 정리용. 새 신호는 record_signals에서 애초에 막힌다)
    반환: 중복 처리 건수
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for s in signals:
        if s.get("상태") in ("보유중", "청산대기", "채점완료", "미체결", "중복"):
            groups[(s["ticker"], s["전략"])].append(s)
    n = 0
    for lst in groups.values():
        lst.sort(key=lambda x: x["날짜"])
        활성_종료 = None       # 앞선 거래가 끝나는 날 ("9999"=아직 진행중)
        for s in lst:
            if s.get("상태") == "중복":
                s["상태"] = s.pop("_원래상태", "보유중")
            if 활성_종료 is not None and s["날짜"] <= 활성_종료:
                s["_원래상태"] = s["상태"]
                s["상태"] = "중복"
                s["채점버전"] = GRADING_VERSION
                n += 1
                continue
            활성_종료 = s.get("청산일") or ("9999-12-31" if s.get("상태") == "보유중" else s["날짜"])
    return n


def grade_pending_signals(가격조회함수, settings: dict | None = None) -> dict:
    """
    미청산 신호 + 구버전 기준으로 채점된 신호를 가격 데이터로 (재)채점한다.

    Args:
        가격조회함수: get_price_data(ticker, period=...) 형태. '1y'로 조회해
                     bulk_download 캐시를 그대로 탄다(추가 다운로드 최소화).
    반환: {"채점","승","패","중립","미체결","재채점","중복","알림":[...]}
    """
    data = _load_log()
    오늘 = datetime.now(_KST).date()
    통계 = {"채점": 0, "승": 0, "패": 0, "중립": 0, "미체결": 0,
            "재채점": 0, "중복": 0, "알림": []}
    가격캐시 = {}
    변경 = False

    for sig in data["signals"]:
        재채점 = sig.get("상태") != "보유중" and sig.get("채점버전") != GRADING_VERSION
        if sig.get("상태") != "보유중" and not 재채점:
            continue

        t = sig["ticker"]
        if t not in 가격캐시:
            try:
                가격캐시[t] = 가격조회함수(t, period="1y")
            except Exception:
                가격캐시[t] = None
        bars = _bars_after(가격캐시[t], sig.get("기준봉일") or sig["날짜"],
                           last_closed_date(sig.get("market", "")))
        if bars is None:
            continue

        r = simulate_trade(bars, _f(sig.get("진입가")), build_plan(sig, settings))
        이전상태 = sig.get("상태")
        sig.pop("_원래상태", None)

        if r["상태"] == "보유중":
            if 재채점:            # 예전엔 끝난 걸로 쳤지만 새 기준으로는 아직 진행 중
                sig.update({"상태": "보유중", "결과": None, "수익률": None,
                            "채점일": None, "청산일": None})
                sig.pop("채점버전", None)
                통계["재채점"] += 1
                변경 = True
            continue

        sig["채점버전"] = GRADING_VERSION
        sig["채점일"] = 오늘.strftime("%Y-%m-%d")
        sig["청산일"] = r["청산일"]
        sig["청산사유"] = r["사유"]
        if _is_num(r.get("비용전수익률")):
            sig["비용전수익률"] = round(r["비용전수익률"], 2)
        변경 = True
        if 재채점:
            통계["재채점"] += 1

        if r["상태"] == "미체결":
            sig.update({"상태": "미체결", "결과": "미체결", "수익률": 0.0})
            통계["미체결"] += 1
            continue

        수익률 = round(r["수익률"], 2)
        결과 = _verdict(수익률)
        sig.update({"상태": "채점완료", "결과": 결과, "수익률": 수익률})
        통계["채점"] += 1
        통계[결과] += 1
        # 실시간 알림: 원래 보유중이던 신호가 최근 5일 안에 청산된 경우만
        # (재채점으로 과거 결과가 바뀐 건 알림으로 쏟아내지 않는다)
        try:
            최근 = (오늘 - datetime.strptime(r["청산일"], "%Y-%m-%d").date()).days <= 5
        except Exception:
            최근 = False
        if 이전상태 == "보유중" and 최근:
            통계["알림"].append({"name": sig.get("name") or t, "ticker": t,
                                 "전략": sig.get("전략", ""), "결과": 결과,
                                 "수익률": 수익률, "사유": r["사유"]})

    통계["중복"] = _mark_duplicates(data["signals"])
    if 변경 or 통계["중복"]:
        _save_log(data)
    return 통계


def regrade_if_outdated(가격조회함수, settings: dict | None = None) -> bool:
    """
    예전 기준으로 채점된 기록이 있으면 리포트를 쓰기 '전에' 먼저 다시 채점한다. (v5.31)

    [중학생 설명]
    채점 기준이 바뀐 첫 실행에서는 새 성적이 아직 없어서 '매수 비권장' 경고가
    빠질 수 있다. 경고 없이 매수 신호만 보이면 위험하므로 재채점을 앞당긴다.
    """
    if any(s.get("상태") == "채점완료" and s.get("채점버전") not in (None, GRADING_VERSION)
           for s in _load_log()["signals"]):
        grade_pending_signals(가격조회함수, settings)
        return True
    return False


# ── 통계 ─────────────────────────────────────────────────────────
def _trade_stats(rets: list) -> dict:
    """수익률 리스트 → 승률·평균(기대값)·손익비(PF)."""
    rets = [r for r in rets if _is_num(r)]
    승 = sum(1 for r in rets if r > _NEUTRAL_BAND)
    패 = sum(1 for r in rets if r < -_NEUTRAL_BAND)
    이익 = sum(r for r in rets if r > 0)
    손실 = -sum(r for r in rets if r < 0)
    return {
        "n": len(rets), "승": 승, "패": 패, "중립": len(rets) - 승 - 패,
        "승률": round(승 / (승 + 패) * 100, 1) if (승 + 패) else 0.0,
        "평균": round(sum(rets) / len(rets), 2) if rets else 0.0,
        "PF": round(이익 / 손실, 2) if 손실 > 0 else (99.0 if 이익 > 0 else 0.0),
    }


def _closed_trades(전략: str, data: dict | None = None) -> list:
    """현재 채점 기준으로 청산 완료된 거래 (중복·미체결 제외), 청산일 순."""
    data = data or _load_log()
    out = [s for s in data["signals"]
           if s.get("전략") == 전략 and s.get("상태") == "채점완료"
           and s.get("채점버전") == GRADING_VERSION and _is_num(s.get("수익률"))]
    out.sort(key=lambda s: s.get("청산일") or s.get("채점일") or "")
    return out


def get_performance_summary(최근일수: int = 90) -> dict:
    """
    누적 성과 통계를 전략별로 반환한다. (리포트 표시용)
    청산일 기준 최근 N일, 현재 채점 기준(GRADING_VERSION)으로 채점된 거래만 집계.
    """
    data = _load_log()
    cutoff = (datetime.now(_KST) - timedelta(days=최근일수)).strftime("%Y-%m-%d")
    결과 = {"전체_채점": 0, "보유중": 0, "미체결": 0, "중복": 0}
    for s in data["signals"]:
        상태 = s.get("상태")
        if 상태 == "보유중":
            결과["보유중"] += 1
        elif 상태 == "미체결":
            결과["미체결"] += 1
        elif 상태 == "중복":
            결과["중복"] += 1
    for 전략 in ("안정", "모멘텀"):
        trades = [s for s in _closed_trades(전략, data)
                  if (s.get("청산일") or s.get("채점일") or "") >= cutoff]
        st = _trade_stats([s["수익률"] for s in trades])
        결과[전략] = {"채점수": st["n"], "승": st["승"], "패": st["패"], "중립": st["중립"],
                      "승률": st["승률"], "평균수익률": st["평균"], "PF": st["PF"]}
        결과["전체_채점"] += st["n"]
    return 결과


def get_strategy_gate(전략: str, settings: dict | None = None) -> dict:
    """
    실전 성과 게이트 — 최근 N건 실전 기대값이 마이너스면 '관찰 모드'.

    [중학생 설명]
    백테스트가 좋아도 실전에서 계속 잃는 전략을 "매수 신호"로 보내면 안 된다.
    최근 30건(기본)의 평균 수익률이 0 미만이면, 신호는 계속 기록·채점하되
    리포트에는 '관찰용(매수 비권장)'으로 표시한다. 성과가 회복되면 자동 해제.

    반환: {"상태": "정상"|"관찰"|"데이터부족", "n", "승률", "평균", "PF", "설명"}
    """
    s = settings or {}
    if _f(s.get("PERF_GATE_ENABLED"), 1) == 0:
        return {"상태": "정상", "n": 0, "승률": 0, "평균": 0, "PF": 0, "설명": "게이트 꺼짐"}
    look = int(_f(s.get("PERF_GATE_LOOKBACK"), 30))
    min_n = int(_f(s.get("PERF_GATE_MIN_TRADES"), 20))
    trades = _closed_trades(전략)[-look:]
    st = _trade_stats([t["수익률"] for t in trades])
    if st["n"] < min_n:
        상태 = "데이터부족"
    elif st["평균"] < 0:
        상태 = "관찰"
    else:
        상태 = "정상"
    return {"상태": 상태, **{k: st[k] for k in ("n", "승률", "평균", "PF")},
            "설명": f"최근 {st['n']}건 승률 {st['승률']}% · 평균 {st['평균']:+.2f}% · PF {st['PF']}"}


def format_gate_warning(gate: dict, 전략명: str) -> str:
    """관찰 모드일 때 리포트 섹션 상단에 붙일 경고문. 정상이면 빈 문자열."""
    if gate.get("상태") != "관찰":
        return ""
    return (f"⚠️ *{전략명} 관찰 모드* — {gate['설명']}\n"
            f"   실전 기대값이 마이너스라 아래 신호는 *매수 비권장*(성과 추적용).\n"
            f"   최근 성과가 플러스로 돌아오면 자동으로 해제됩니다.\n")


def format_performance_line(summary: dict) -> str:
    """성과 요약을 리포트용 텍스트 한 블록으로 변환."""
    if summary["전체_채점"] == 0:
        return (
            "📈 *실전 성과 추적* (누적)\n"
            f"  아직 채점된 신호가 없습니다 (보유중 {summary['보유중']}건).\n"
            "  신호 발생 후 목표/손절 도달 또는 보유기한 경과 시 채점됩니다.\n"
        )
    줄 = ["📈 *실전 성과 추적* (최근 90일 청산 기준, 비용 차감 후)"]
    for 전략, 아이콘 in (("안정", "🛡️"), ("모멘텀", "⚡")):
        r = summary[전략]
        if r["채점수"] > 0:
            줄.append(
                f"  {아이콘} {전략}: 승률 {r['승률']}% "
                f"({r['승']}승 {r['패']}패 {r['중립']}중립) | "
                f"건당 평균 {r['평균수익률']:+.2f}% | 손익비 {r['PF']}"
            )
    꼬리 = f"  📌 보유중 {summary['보유중']}건"
    if summary.get("미체결"):
        꼬리 += f" | 미체결 {summary['미체결']}건(지정가 미도달)"
    if summary.get("중복"):
        꼬리 += f" | 중복신호 {summary['중복']}건(통계 제외)"
    줄.append(꼬리)
    return "\n".join(줄) + "\n"


def format_index_comparison(settings: dict, 최근일수: int = 90) -> str:
    """
    실전 거래와 '같은 기간 지수를 들고 있었을 때'를 비교한 글. (v5.35)

    [중학생 설명]
    1% 벌었어도 그동안 지수가 3% 올랐다면 진 것이다. 반대로 1% 잃었어도
    지수가 4% 내렸다면 잘 버틴 것이다. 그래서 거래마다 같은 날짜의 지수와 견준다.
    """
    import pandas as pd
    from strategy_utils import get_benchmark_close, regime_ref_date
    cutoff = (datetime.now(_KST) - timedelta(days=최근일수)).strftime("%Y-%m-%d")
    data, 줄 = _load_log(), []
    for 전략, 아이콘 in (("안정", "🛡️"), ("모멘텀", "⚡")):
        내것, 지수것 = [], []
        for t in _closed_trades(전략, data):
            bench = get_benchmark_close(settings, t.get("market", ""))
            if bench is None or not t.get("청산일") or t["청산일"] < cutoff:
                continue
            b = bench.dropna()
            if getattr(b.index, "tz", None) is not None:
                b = pd.Series(b.values, index=b.index.tz_localize(None))
            시작 = b[b.index <= pd.Timestamp(regime_ref_date(t))]
            끝 = b[b.index <= pd.Timestamp(t["청산일"])]
            if len(시작) and len(끝):
                내것.append(t["수익률"])
                지수것.append((float(끝.iloc[-1]) / float(시작.iloc[-1]) - 1) * 100)
        if 내것:
            나, 지수 = sum(내것) / len(내것), sum(지수것) / len(지수것)
            줄.append(f"  {아이콘} {전략}: 내 신호 {나:+.2f}% vs 지수 {지수:+.2f}% "
                      f"→ {'지수보다 나음' if 나 > 지수 else '지수보다 못함'} ({len(내것)}건)")
    return "  📏 같은 기간 지수와 비교 (건당 평균)\n" + "\n".join(줄) + "\n" if 줄 else ""


# ── 파라미터 비교 연구 (섀도 채점) ───────────────────────────────
def _regime_filter_study(거래: list, settings: dict) -> list:
    """
    [v5.32] '국면 필터를 켰다면?'을 과거 거래로 검증한다.

    거래: [(신호 dict, 현재 규칙 시뮬 수익률)]
    반환: [{"규칙","이름","n","승률","평균","PF","차단n","차단평균","판단불가"}]

    [중학생 설명]
    같은 신호들을 '그날 지수가 이동평균선 위였는지'로 나눈다.
    필터를 켰으면 통과분만 샀을 것이고, 차단분은 안 샀을 것이다.
    통과분의 성적이 전체보다 확실히 좋고, 차단분이 확실히 나빴다면
    필터가 '하락장 칼날 잡기'를 막아준다는 증거가 된다.
    """
    from strategy_utils import (REGIME_FILTER_RULES, REGIME_FILTER_LABELS,
                                index_regime_ok, get_benchmark_close,
                                regime_ref_date, regime_rule_from_settings)
    현재_규칙 = regime_rule_from_settings(settings)
    rows = []
    for rule in ["off"] + list(REGIME_FILTER_RULES):
        통과, 차단, 불가 = [], [], 0
        for sig, ret in 거래:
            bench = get_benchmark_close(settings, sig.get("market", ""))
            ok = index_regime_ok(bench, regime_ref_date(sig), rule)
            if ok is None:          # 지수 없음(크립토)·데이터 부족 → 통과로 취급
                불가 += 1
                ok = True
            (통과 if ok else 차단).append(ret)
        st = _trade_stats(통과)
        cb = _trade_stats(차단)
        rows.append({"규칙": rule, "이름": REGIME_FILTER_LABELS.get(rule, rule),
                     "현재": rule == 현재_규칙,
                     **st, "차단n": cb["n"], "차단평균": cb["평균"], "판단불가": 불가})
    return rows


def run_variant_study(가격조회함수, settings: dict | None = None) -> dict:
    """
    같은 신호들을 '다른 손절·목표·보유기간'으로 매매했다면 어땠을지 비교한다.

    [중학생 설명]
    손절 -5%가 너무 좁은지, 목표 +25%가 너무 먼지는 감으로 바꾸면 안 된다.
    실제로 나온 신호들을 여러 규칙으로 다시 시뮬레이션해서 숫자로 비교한다.
    자동 적용은 하지 않는다(신호 수가 적을 때 '과거에만 맞는' 설정을 고르는
    과최적화 위험). 결과는 리포트·로그에 참고로만 보여준다.
    """
    s = settings or {}
    data = _load_log()
    후보 = [x for x in data["signals"] if x.get("상태") in ("채점완료", "보유중")]
    가격캐시 = {}

    def _bars(sig):
        t = sig["ticker"]
        if t not in 가격캐시:
            try:
                가격캐시[t] = 가격조회함수(t, period="1y")
            except Exception:
                가격캐시[t] = None
        return _bars_after(가격캐시[t], sig.get("기준봉일") or sig["날짜"],
                           last_closed_date(sig.get("market", "")))

    variants = {"안정": [], "모멘텀": []}
    cur_s = (_f(s.get("STOP_LOSS"), -5), _f(s.get("TARGET_1"), 12), "분할")
    for stop in (-5, -8, -10):
        for 이름, t1, t2, split in (("분할 12/25+트레일", 12, 25, True),
                                     ("단일 +12%", 12, None, False),
                                     ("단일 +25%", 25, None, False)):
            variants["안정"].append({"이름": f"손절 {stop}% · {이름}", "stop_pct": stop,
                                    "t1_pct": t1, "t2_pct": t2, "split": split,
                                    "trail_pct": _f(s.get("TRAILING_STOP"), 8) if split else 0,
                                    "hold_bars": 21, "order_bars": 3,
                                    "현재": (stop, t1, "분할") == cur_s and split})
    for stop in (-2.5, -4):
        for tgt in (5, 8):
            for hold in (2, 5):
                variants["모멘텀"].append({"이름": f"손절 {stop}% · 익절 +{tgt}% · {hold}일",
                                          "stop_pct": stop, "t1_pct": tgt, "t2_pct": None,
                                          "split": False, "trail_pct": _f(s.get("M_TRAIL"), 3),
                                          "hold_bars": hold, "order_bars": 1,
                                          "현재": stop == _f(s.get("M_STOP"), -2.5)
                                          and tgt == _f(s.get("M_TARGET"), 5)
                                          and hold == int(_f(s.get("M_HOLD_DAYS"), 2))})

    결과 = {"생성일": datetime.now(_KST).strftime("%Y-%m-%d %H:%M"), "안정": [], "모멘텀": []}
    for 전략, vs in variants.items():
        sigs = [x for x in 후보 if x.get("전략") == 전략]
        bars_list = [(x, _bars(x)) for x in sigs]
        현재_거래 = []          # [(신호, 수익률)] — 국면 필터 검증에 재사용
        for v in vs:
            rets = []
            for x, b in bars_list:
                if b is None:
                    continue
                매수비용, 매도비용 = get_trade_costs(s, x.get("market", ""))
                r = simulate_trade(b, _f(x.get("진입가")),
                                   {**v, "buy_cost": 매수비용, "sell_cost": 매도비용})
                if r["상태"] == "청산" and _is_num(r["수익률"]):
                    rets.append(r["수익률"])
                    if v["현재"]:
                        현재_거래.append((x, r["수익률"]))
            st = _trade_stats(rets)
            결과[전략].append({"이름": v["이름"], "현재": v["현재"], **st})
        결과[전략].sort(key=lambda z: z["평균"], reverse=True)
        결과.setdefault("국면필터", {})[전략] = _regime_filter_study(현재_거래, s)

    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "variant_study.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(결과, f, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return 결과


def format_variant_study(study: dict, min_n: int = 20) -> str:
    """파라미터 비교 결과 → 로그용 표 + 리포트용 요약 한 블록."""
    if not study:
        return ""
    줄 = ["📐 *파라미터 비교* (실제 신호를 다른 규칙으로 재시뮬레이션 · 참고용)"]
    for 전략, 아이콘 in (("안정", "🛡️"), ("모멘텀", "⚡")):
        rows = [r for r in study.get(전략, []) if r["n"] >= min_n]
        if not rows:
            continue
        현재 = next((r for r in study[전략] if r["현재"]), None)
        최선 = rows[0]
        if 현재:
            줄.append(f"  {아이콘} 현재({현재['이름']}): 건당 {현재['평균']:+.2f}% · "
                      f"승률 {현재['승률']}% · PF {현재['PF']} (n={현재['n']})")
        if not 현재 or 최선["이름"] != 현재["이름"]:
            줄.append(f"     ↳ 최선 후보({최선['이름']}): 건당 {최선['평균']:+.2f}% · "
                      f"승률 {최선['승률']}% · PF {최선['PF']} (n={최선['n']})")
    # [v5.32] 국면 필터 검증 — '켰다면 손실을 얼마나 막았나'
    for 전략, 아이콘 in (("안정", "🛡️"), ("모멘텀", "⚡")):
        rows = (study.get("국면필터") or {}).get(전략) or []
        base = next((r for r in rows if r["규칙"] == "off"), None)
        cands = [r for r in rows if r["규칙"] != "off" and r["n"] >= max(10, min_n // 2)]
        if not base or not cands:
            continue
        best = max(cands, key=lambda r: r["평균"])
        머리 = f"  🚦 {아이콘} 국면 필터 검증: 필터 없음 건당 {base['평균']:+.2f}% (n={base['n']})"
        if best["평균"] > base["평균"] and best["차단평균"] < base["평균"]:
            # 통과분은 더 좋고 차단분은 더 나빴다 = 필터가 실제로 나쁜 신호를 걸렀다
            줄.append(f"{머리} → {best['이름']}이면 건당 {best['평균']:+.2f}% · PF {best['PF']} "
                      f"(n={best['n']}, 막았을 {best['차단n']}건 평균 {best['차단평균']:+.2f}%)")
        else:
            줄.append(f"{머리} → 필터 효과 없음 (어떤 필터도 성과를 개선하지 못함)")
    if len(줄) == 1:
        return ""
    줄.append("  ※ 자동 적용 안 함 — 표본이 쌓인 뒤 settings.txt에서 직접 조정")
    return "\n".join(줄) + "\n"


def record_and_grade(신호_종목_요약: list, 모멘텀_결과_맵: dict,
                     가격조회함수, settings: dict | None = None,
                     국면: "str | dict" = "") -> dict:
    """
    신호 기록 + 채점을 한 번에 처리하는 통합 헬퍼. (scheduler_job 호출용)
    반환: grade_pending_signals의 채점 통계
    """
    s = settings or {}
    안정_기록 = [{
        "ticker": x.get("ticker", ""), "name": x.get("name", ""),
        "market": x.get("market", ""),
        "진입가": x.get("진입가") or x.get("현재가", 0),
        "목표가": x.get("목표가", 0) or (x.get("현재가", 0) * 1.25),
        "손절가": x.get("손절가", 0) or (x.get("현재가", 0) * 0.95),
        "보유상한일": int(_f(s.get("MAX_HOLDING_DAYS"), 30)),
        "목표1": _f(s.get("TARGET_1"), 12.0),
        "목표2": _f(s.get("TARGET_2"), 25.0),
        "트레일링": _f(s.get("TRAILING_STOP"), 8.0),
        "보유거래일": int(round(_f(s.get("MAX_HOLDING_DAYS"), 30) * 5 / 7)),
        "주문유효일": _f(s.get("ENTRY_ORDER_VALID_DAYS"), 3),
    } for x in (신호_종목_요약 or [])]
    record_signals(안정_기록, "안정", 국면)

    모멘텀_기록 = [{
        "ticker": t, "name": r.get("name", ""), "market": r.get("market", ""),
        "진입가": r.get("진입추천가", 0),
        "목표가": r.get("익절가", 0),
        "손절가": r.get("손절가", 0),
        "보유상한일": int(_f(s.get("M_HOLD_DAYS"), 2)),
        "트레일링": _f(s.get("M_TRAIL"), 3.0),
        "보유거래일": _f(s.get("M_HOLD_DAYS"), 2),
        "주문유효일": 1,
    } for t, r in (모멘텀_결과_맵 or {}).items() if r and r.get("충족")]
    record_signals(모멘텀_기록, "모멘텀", 국면)

    try:
        _m = migrate_legacy_log()
        if _m["이관"]:
            print(f"  🗄️ 구버전 채점 기록 {_m['이관']}건을 아카이브로 분리 "
                  f"(signal_log_legacy.json) — 측정 오류 데이터라 통계 제외")
    except Exception:
        pass

    return grade_pending_signals(가격조회함수, settings)


def format_grading_alerts(채점통계: dict) -> str:
    """
    방금 목표/손절에 도달한 신호를 리포트용 알림 텍스트로 만든다. (v5.20)

    [중학생 설명]
    "3일 전 추천한 삼성전자가 목표가 도달! +12%" 같은 실시간 결과 알림.
    실제 매매에 바로 도움이 되도록, 채점되는 순간 리포트에 띄운다.
    """
    알림 = 채점통계.get("알림", [])
    if not 알림:
        return ""
    줄 = ["🔔 *신호 결과 업데이트*"]
    for a in 알림[:8]:
        아이콘 = "🎯" if a["결과"] == "승" else ("🛑" if a["결과"] == "패" else "⏹️")
        전략아이콘 = "🛡️" if a["전략"] == "안정" else "⚡"
        # v5.27: 실제 청산 사유(익절·2차목표·트레일링·손절·기한청산)를 그대로 표시
        판정 = a.get("사유") or {"승": "목표 도달", "패": "손절", "중립": "청산"}.get(a["결과"], a["결과"])
        줄.append(f"  {아이콘} {전략아이콘} {a['name']}: {판정} ({a['수익률']:+.1f}%)")
    return "\n".join(줄) + "\n"


def migrate_legacy_log() -> dict:
    """
    구버전 채점 로직으로 기록된 신호를 아카이브하고 통계에서 분리한다.

    [중학생 설명]
    v5.25까지의 채점기는 '보유기간 중 장중 최저가가 손절선을 스치면 무조건 패'로
    판정했다. 한국장에서 30일 내 장중 -5% 터치는 거의 필연이라, 나중에 반등해
    수익 중인 종목까지 전부 패로 기록됐다(실제로 0승 39패가 나왔다).
    이 기록들은 전략 성능이 아니라 측정 오류이므로, 승률 통계에 섞이면 안 된다.
    → 지우지 않고 signal_log_legacy.json으로 옮겨 보존하되, 통계에서는 제외한다.

    반환: {"이관": N, "유지": N}
    """
    data = _load_log()
    신호들 = data.get("signals", [])
    if not 신호들:
        return {"이관": 0, "유지": 0}

    legacy, keep = [], []
    for s in 신호들:
        # 채점 버전이 없는(=구버전에서 채점된) 완료 건만 이관.
        # 아직 '보유중'인 건은 새 로직으로 채점되므로 그대로 둔다.
        if s.get("상태") in ("채점완료", "미체결") and not s.get("채점버전"):
            legacy.append(s)
        else:
            keep.append(s)

    if not legacy:
        return {"이관": 0, "유지": len(keep)}

    # 아카이브 저장 (덮어쓰지 않고 누적)
    import os as _os
    legacy_path = _os.path.join(
        _os.path.dirname(_os.path.abspath(__file__)), "signal_log_legacy.json")
    try:
        with open(legacy_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        기존 = prev.get("signals", [])
    except Exception:
        기존 = []
    try:
        with open(legacy_path, "w", encoding="utf-8") as f:
            json.dump({"note": "v5.25 이전 채점 로직(장중 저가 기준)으로 기록된 신호. "
                               "측정 오류가 있어 통계에서 제외함.",
                       "signals": 기존 + legacy},
                      f, ensure_ascii=False, indent=2)
    except Exception:
        return {"이관": 0, "유지": len(신호들)}

    data["signals"] = keep
    _save_log(data)
    return {"이관": len(legacy), "유지": len(keep)}
