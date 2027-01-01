"""
test_core.py — 핵심 로직 회귀 방지 테스트 (하이엔드 3순위)
===========================================================
[목적]
지금까지 수동으로 하던 검증을 pytest로 고정한다.
리팩토링·기능 추가 시 이 테스트가 통과하면 기존 동작이 안 깨진 것.

[실행]
  pip install pytest
  pytest tests/ -v

[커버 범위]
  - 지표 계산 (RSI/ATR/상대강도)
  - 모멘텀 신호 5조건
  - 장세 분류 (K자/추세/횡보/하락)
  - RSS 파싱 (제목·요약·필터)
  - 성과 추적 (기록·채점·통계)
  - 공용 유틸 (거래비용·통화·ATR보정)
"""

import sys
import os
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
from datetime import datetime, timezone, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ═══════════════════════════════════════════════════════════
# 1. 공용 유틸 (strategy_utils)
# ═══════════════════════════════════════════════════════════
class TestStrategyUtils:
    def test_trade_costs_kr(self):
        from strategy_utils import get_trade_costs
        매수, 매도 = get_trade_costs({}, "KR")
        assert abs(매수 - 0.0015) < 1e-9
        assert abs(매도 - 0.0035) < 1e-9   # 거래세 0.002 포함

    def test_trade_costs_us(self):
        from strategy_utils import get_trade_costs
        매수, 매도 = get_trade_costs({}, "US")
        assert abs(매도 - 0.0015) < 1e-9   # 거래세 없음

    def test_currency_symbol(self):
        from strategy_utils import get_currency_symbol
        assert get_currency_symbol("KR") == "₩"
        assert get_currency_symbol("US") == "$"
        assert get_currency_symbol("CRYPTO_KRW") == "₩"

    def test_safe_atr(self):
        from strategy_utils import safe_atr
        assert safe_atr(float("nan"), 1000) == 20.0   # 2% 폴백
        assert safe_atr(None, 1000) == 20.0
        assert safe_atr(35.5, 1000) == 35.5           # 정상값 유지

    def test_benchmark_selection(self):
        from strategy_utils import get_benchmark_close
        s = {"BENCH_KR_CLOSE": pd.Series([1, 2, 3]),
             "BENCH_US_CLOSE": pd.Series([4, 5, 6])}
        assert get_benchmark_close(s, "KR").iloc[0] == 1
        assert get_benchmark_close(s, "US").iloc[0] == 4
        assert get_benchmark_close(s, "CRYPTO_KRW") is None


# ═══════════════════════════════════════════════════════════
# 2. 지표 계산 (indicators)
# ═══════════════════════════════════════════════════════════
class TestIndicators:
    def test_relative_strength_outperform(self):
        from indicators import calc_relative_strength
        종목 = pd.Series([100 * (1 + 0.30 * i / 60) for i in range(61)])
        시장 = pd.Series([100 * (1 + 0.10 * i / 60) for i in range(61)])
        r = calc_relative_strength(종목, 시장, period=60)
        assert r["아웃퍼폼"] is True
        assert r["강한_아웃퍼폼"] is True   # +20%p 초과

    def test_relative_strength_underperform(self):
        from indicators import calc_relative_strength
        종목 = pd.Series([100 * (1 + 0.05 * i / 60) for i in range(61)])
        시장 = pd.Series([100 * (1 + 0.15 * i / 60) for i in range(61)])
        r = calc_relative_strength(종목, 시장, period=60)
        assert r["아웃퍼폼"] is False

    def test_relative_strength_no_benchmark(self):
        from indicators import calc_relative_strength
        종목 = pd.Series([100] * 61)
        r = calc_relative_strength(종목, None, period=60)
        assert r["아웃퍼폼"] is False


# ═══════════════════════════════════════════════════════════
# 3. 모멘텀 신호 (momentum)
# ═══════════════════════════════════════════════════════════
class TestMomentum:
    def _breakout_df(self):
        dates = pd.date_range("2026-05-01", periods=60)
        base = np.linspace(100, 118, 60)
        base[-1] = base[-2] * 1.04           # 당일 +4%
        close = pd.Series(base, index=dates)
        volume = pd.Series([1000000] * 59 + [2800000], index=dates)  # 2.8배
        return pd.DataFrame({
            "Open": close.shift(1).fillna(close), "High": close * 1.01,
            "Low": close * 0.99, "Close": close, "Volume": volume,
        })

    def test_momentum_breakout_signal(self):
        df = self._breakout_df()
        dates = df.index
        settings = {"BENCH_KR_CLOSE": pd.Series(np.linspace(100, 105, 60), index=dates)}
        with patch("momentum.get_price_data", return_value=df):
            from momentum import calc_momentum_signal
            r = calc_momentum_signal("005930.KS", "삼성전자", "KR", settings)
        assert r is not None
        assert r["조건"]["M3_거래량"] is True
        assert r["조건"]["M4_당일강세"] is True

    def test_momentum_insufficient_data(self):
        short_df = pd.DataFrame({"Close": [100, 101], "Volume": [1, 2]})
        with patch("momentum.get_price_data", return_value=short_df):
            from momentum import calc_momentum_signal
            r = calc_momentum_signal("005930.KS", "삼성", "KR", {})
        assert r is None


# ═══════════════════════════════════════════════════════════
# 4. 장세 분류 (market_phase)
# ═══════════════════════════════════════════════════════════
class TestRegime:
    def test_k_polarization(self):
        from market_phase import classify_market_regime
        k = [{"변동률": v} for v in ([4.2, 6.1, 3.5] + [-1.2] * 15 + [-2.0] * 5)]
        r = classify_market_regime(k, current_vix=24)
        assert r["유형"] == "K자양극화"
        assert r["모멘텀_가중"] == "주력"

    def test_trend_market(self):
        from market_phase import classify_market_regime
        t = [{"변동률": v} for v in ([1.5, 2.1, 0.8, 1.2, 2.5, 0.5] * 4 + [-0.5] * 8)]
        r = classify_market_regime(t, current_vix=16)
        assert r["유형"] == "추세장"

    def test_bear_market(self):
        from market_phase import classify_market_regime
        b = [{"변동률": v} for v in ([-2.5] * 18 + [-4.0] * 5 + [0.5] * 2)]
        r = classify_market_regime(b, current_vix=30)
        assert r["유형"] == "하락장"
        assert r["모멘텀_가중"] == "끔"

    def test_custom_thresholds(self):
        from market_phase import classify_market_regime
        # 커스텀 임계값으로 K자 기준 완화
        r = classify_market_regime(
            [{"변동률": v} for v in [5.0] + [-1.0] * 10 + [1.0] * 4],
            current_vix=20, settings={"REGIME_K_BREADTH": 50})
        assert r["유형"] == "K자양극화"

    def test_sideways(self):
        from market_phase import classify_market_regime
        s = [{"변동률": v} for v in ([0.3, -0.2, 0.1, -0.4] * 6)]
        r = classify_market_regime(s, current_vix=15)
        assert r["유형"] == "횡보장"


# ═══════════════════════════════════════════════════════════
# 5. RSS 파싱 (data_loader)
# ═══════════════════════════════════════════════════════════
class TestRSS:
    def test_clean_title(self):
        from data_loader import _clean_rss_title
        assert _clean_rss_title("삼성전자 실적 발표 - 연합뉴스") == "삼성전자 실적 발표"

    def test_strip_html(self):
        from data_loader import _strip_html
        r = _strip_html('<a>삼성전자 <b>급등</b></a>&quot;호재&quot;')
        assert "<" not in r and "&quot;" not in r
        assert '"호재"' in r

    def test_rss_filters(self):
        from data_loader import _get_news_google_rss
        now = datetime.now(timezone.utc)
        어제 = (now - timedelta(days=1)).strftime("%a, %d %b %Y %H:%M:%S GMT")
        오래 = (now - timedelta(days=5)).strftime("%a, %d %b %Y %H:%M:%S GMT")
        xml = f'''<?xml version="1.0"?><rss><channel>
<item><title>삼성전자 3분기 영업이익 10조 돌파 실적 - 연합</title>
  <description>반도체 호조</description><pubDate>{어제}</pubDate><source>연합</source></item>
<item><title>특징주 삼성</title>
  <description>x</description><pubDate>{어제}</pubDate><source>A</source></item>
<item><title>삼성전자 외국인 5일 연속 순매수 지속 기록</title>
  <description>수급</description><pubDate>{오래}</pubDate><source>B</source></item>
</channel></rss>'''
        resp = MagicMock(); resp.status_code = 200; resp.content = xml.encode()
        with patch("data_loader.requests.get", return_value=resp):
            result = _get_news_google_rss("005930.KS", "삼성전자", 변동률=2.0)
        titles = [r["title"] for r in result]
        assert not any("특징주" in t for t in titles)   # 광고성 제외
        assert not any("외국인 5일" in t for t in titles)  # 오래된 제외

    def test_rss_us_ticker_excluded(self):
        from data_loader import _get_news_google_rss
        assert _get_news_google_rss("AAPL", "Apple", 0) == []


# ═══════════════════════════════════════════════════════════
# 6. 성과 추적 (performance_tracker)
# ═══════════════════════════════════════════════════════════
class TestPerformanceTracker:
    def _setup_temp(self, tmp_name):
        import performance_tracker as pt
        pt._LOG_FILENAME = tmp_name
        if os.path.exists(pt._log_path()):
            os.remove(pt._log_path())
        return pt

    def test_record_and_dedup(self):
        pt = self._setup_temp("test_pt_1.json")
        try:
            신호 = [{"ticker": "005930.KS", "name": "삼성", "market": "KR",
                    "진입가": 70000, "목표가": 78400, "손절가": 66500, "보유상한일": 30}]
            assert pt.record_signals(신호, "안정") == 1
            assert pt.record_signals(신호, "안정") == 0   # 중복 방지
        finally:
            if os.path.exists(pt._log_path()):
                os.remove(pt._log_path())

    def test_grading_alerts(self):
        from performance_tracker import format_grading_alerts
        통계 = {"채점": 1, "승": 1, "패": 0, "중립": 0, "알림": [
            {"name": "삼성", "ticker": "005930.KS", "전략": "안정",
             "결과": "승", "수익률": 12.3}]}
        alert = format_grading_alerts(통계)
        assert "목표 도달" in alert and "삼성" in alert
        assert format_grading_alerts({"알림": []}) == ""

    def test_grading(self):
        pt = self._setup_temp("test_pt_2.json")
        try:
            from zoneinfo import ZoneInfo
            KST = ZoneInfo("Asia/Seoul")
            발생 = (datetime.now(KST) - timedelta(days=5)).strftime("%Y-%m-%d")
            pt._save_log({"signals": [{
                "id": "t1", "날짜": 발생, "ticker": "005930.KS", "name": "삼성",
                "market": "KR", "전략": "안정", "진입가": 70000, "목표가": 78400,
                "손절가": 66500, "보유상한일": 30, "상태": "보유중",
                "채점일": None, "결과": None, "수익률": None,
            }]})

            def mock_price(ticker, period="3mo"):
                dates = pd.date_range(datetime.now(KST) - timedelta(days=10), periods=10, tz=KST)
                # v5.27: 신호일(5일 전) 다음 날 지정가(70000) 체결 → 1차 목표(+12%=78400)
                #        절반 익절 → 고점 대비 -8% 트레일링으로 나머지 청산 = 최종 승
                close = pd.Series([72000, 71000, 70500, 71000, 72000,
                                   73000, 69000, 80000, 76000, 72000], index=dates)
                return pd.DataFrame({"Close": close, "High": close * 1.01, "Low": close * 0.99}, index=dates)

            통계 = pt.grade_pending_signals(mock_price)
            assert 통계["채점"] == 1
            assert 통계["승"] == 1   # 목표 78400 도달
        finally:
            if os.path.exists(pt._log_path()):
                os.remove(pt._log_path())


# ═══════════════════════════════════════════════════════════
# 7. 관측성 (observability)
# ═══════════════════════════════════════════════════════════
class TestObservability:
    def test_health_tracking(self):
        from observability import HealthTracker
        h = HealthTracker()
        h.record("supply", ok=True)
        h.record("supply", ok=True)
        h.record("supply", ok=False, detail="타임아웃")
        health = h.get_source_health()
        assert health["supply"]["성공"] == 2
        assert health["supply"]["실패"] == 1
        assert health["supply"]["성공률"] == 66.7

    def test_health_summary_all_ok(self):
        from observability import HealthTracker
        h = HealthTracker()
        h.record("news", ok=True)
        assert "정상" in h.summary()


if __name__ == "__main__":
    import subprocess
    subprocess.run(["python3", "-m", "pytest", __file__, "-v"])


# ═══════════════════════════════════════════════════════════
# 8. 통합 일관성 (스코프/언팩 버그 방지 — v5.21에서 발견된 실버그 재발 방지)
# ═══════════════════════════════════════════════════════════
class TestIntegrationConsistency:
    def test_build_report_sections_return_matches_unpack(self):
        """build_report_sections의 return 개수와 호출부 언팩 개수가 일치해야 한다.
        (실제 CI에서 '모멘텀_결과_맵 is not defined' NameError가 났던 버그 방지)"""
        import ast, os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "scheduler_job.py")
        tree = ast.parse(open(path, encoding="utf-8").read())

        return_arity = None
        unpack_arity = None
        for node in ast.walk(tree):
            # 함수 내부 return 튜플 크기
            if isinstance(node, ast.FunctionDef) and node.name == "build_report_sections":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Tuple):
                        return_arity = len(sub.value.elts)
            # 호출부 언팩 크기: (a, b, ...) = build_report_sections(...)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                fn = node.value.func
                if isinstance(fn, ast.Name) and fn.id == "build_report_sections":
                    tgt = node.targets[0]
                    if isinstance(tgt, ast.Tuple):
                        unpack_arity = len(tgt.elts)

        assert return_arity is not None, "return 튜플 못 찾음"
        assert unpack_arity is not None, "언팩 호출부 못 찾음"
        assert return_arity == unpack_arity, (
            f"return {return_arity}개 vs 언팩 {unpack_arity}개 불일치")

    def test_run_analysis_no_undefined_momentum_map(self):
        """run_analysis 영역에서 쓰는 모멘텀_결과_맵이 언팩으로 정의돼 있어야 한다."""
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "scheduler_job.py")
        src = open(path, encoding="utf-8").read()
        # 언팩 라인에 모멘텀_결과_맵 포함 확인
        assert "모멘텀_결과_맵) = build_report_sections(" in src.replace("\n", "").replace(" ", "") \
            or "모멘텀_결과_맵)=build_report_sections(" in src.replace("\n", "").replace(" ", "")



# ═══════════════════════════════════════════════════════════
# 9. 워크플로우 YAML 유효성 (v5.24 — run_analysis.yml YAML 깨짐 재발 방지)
# ═══════════════════════════════════════════════════════════
class TestWorkflowYAML:
    """GitHub Actions 워크플로우 YAML이 파싱 가능한지 검증.
    (v5.21에서 run_analysis.yml에 멀티라인 문자열을 넣어 YAML이 깨지고
    워크플로우가 아예 실행 불가였던 버그 방지 — bash 멀티라인은 $'\\n' 사용)"""

    def _workflow_dir(self):
        import os
        return os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            ".github", "workflows")

    def test_all_workflows_parse(self):
        import os
        try:
            import yaml
        except ImportError:
            import pytest
            pytest.skip("pyyaml 미설치")
        wd = self._workflow_dir()
        if not os.path.isdir(wd):
            import pytest
            pytest.skip("워크플로우 폴더 없음")
        for fn in os.listdir(wd):
            if fn.endswith((".yml", ".yaml")):
                path = os.path.join(wd, fn)
                # 예외 없이 파싱되면 통과
                yaml.safe_load(open(path, encoding="utf-8"))

    def test_run_analysis_has_schedule(self):
        import os
        try:
            import yaml
        except ImportError:
            import pytest
            pytest.skip("pyyaml 미설치")
        path = os.path.join(self._workflow_dir(), "run_analysis.yml")
        if not os.path.exists(path):
            import pytest
            pytest.skip("run_analysis.yml 없음")
        d = yaml.safe_load(open(path, encoding="utf-8"))
        # YAML에서 'on'은 True로 파싱될 수 있음
        on = d.get("on", d.get(True, {}))
        assert "schedule" in on, "run_analysis에 schedule 트리거가 있어야 함"


# ═══════════════════════════════════════════════════════════
# 10. 진입가/목표/손절 정합성 (v5.25 — 손절가>진입가 모순 재발 방지)
# ═══════════════════════════════════════════════════════════
class TestEntryPriceConsistency:
    """급락으로 ATR이 폭증해도 손절 < 진입 < 목표 순서가 깨지지 않아야 한다.
    (실제 SK하이닉스 사례: ATR이 주가의 16.8% → 손절가가 진입가보다 14% 위)"""

    @staticmethod
    def _levels(현재가, atr, gap_cap=5.0, bb하단=0, T1=12, T2=25, STOP=-5):
        진입_atr = 현재가 - atr if atr > 0 else 0
        후보 = [v for v in (bb하단, 진입_atr) if 0 < v < 현재가]
        진입 = max(후보) if 후보 else 현재가
        진입 = max(진입, 현재가 * (1 - gap_cap / 100))
        return (진입, 진입 * (1 + T1 / 100),
                진입 * (1 + T2 / 100), 진입 * (1 + STOP / 100))

    def test_extreme_atr_no_contradiction(self):
        진입, t1, t2, 손절 = self._levels(1_401_000, 235_150)   # ATR 16.8%
        assert 손절 < 진입 < t1 < t2

    def test_gap_cap_applied(self):
        진입, _, _, _ = self._levels(1_401_000, 235_150, gap_cap=5.0)
        assert 진입 == 1_401_000 * 0.95   # 상한이 걸려야 함

    def test_normal_atr_unchanged(self):
        진입, _, _, 손절 = self._levels(70_000, 1_400)   # ATR 2%
        assert abs(진입 - 68_600) < 1     # 원래 로직(현재가-ATR) 유지
        assert 손절 < 진입

    def test_analyze_one_returns_entry_fields(self):
        """analyze_one 반환 dict에 진입가 필드가 있어야 리포트/성과추적이 일치한다."""
        import os
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "scheduler_job.py")
        src = open(path, encoding="utf-8").read()
        for key in ('"추천_진입가"', '"진입가_bb"', '"진입_가드"'):
            assert key in src, f"{key} 누락"


class TestUnfilledGrading:
    """지정가 미체결 신호를 승/패로 채점하면 승률이 왜곡된다 (v5.25)."""

    def test_unfilled_excluded(self):
        import os, pandas as pd
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo
        import performance_tracker as pt
        KST = ZoneInfo("Asia/Seoul")
        pt._LOG_FILENAME = "test_unfilled.json"
        if os.path.exists(pt._log_path()):
            os.remove(pt._log_path())
        try:
            발생 = (datetime.now(KST) - timedelta(days=40)).strftime("%Y-%m-%d")
            pt._save_log({"signals": [{
                "id": "nf", "날짜": 발생, "ticker": "NOFILL.KS", "name": "미체결",
                "market": "KR", "전략": "안정", "진입가": 95, "목표가": 106,
                "손절가": 90, "보유상한일": 30, "상태": "보유중",
                "채점일": None, "결과": None, "수익률": None}]})

            def mp(t, period="3mo"):
                d = pd.date_range(datetime.now(KST) - timedelta(days=35),
                                  periods=35, tz=KST)
                c = pd.Series([100 + i * 0.3 for i in range(35)], index=d)
                return pd.DataFrame({"Close": c, "High": c * 1.005,
                                     "Low": c * 0.995}, index=d)

            통계 = pt.grade_pending_signals(mp)
            assert 통계.get("미체결", 0) == 1
            assert 통계["승"] == 0 and 통계["패"] == 0
        finally:
            if os.path.exists(pt._log_path()):
                os.remove(pt._log_path())


# ═══════════════════════════════════════════════════════════
# 11. 채점기 정확성 (v5.26 — 승률 0% 사태 재발 방지)
# ═══════════════════════════════════════════════════════════
class TestGradingAccuracy:
    """장중 저가가 손절선을 스쳤다는 이유만으로 '패' 처리하면
    한국장에서 승률이 구조적으로 0%가 된다 (실제 0승 39패 발생).
    손절은 종가 기준, 목표는 장중 고가 기준, 판정은 '먼저 온 쪽'."""

    def _grade(self, 종가들, 저가배수=0.995, 경과=35,
               진입=100, 목표=112, 손절=95, 상한=30):
        import os, pandas as pd
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo
        import performance_tracker as pt
        KST = ZoneInfo("Asia/Seoul")
        pt._LOG_FILENAME = "test_grading_acc.json"
        if os.path.exists(pt._log_path()):
            os.remove(pt._log_path())
        try:
            발생 = (datetime.now(KST) - timedelta(days=경과)).strftime("%Y-%m-%d")
            pt._save_log({"signals": [{
                "id": "x", "날짜": 발생, "ticker": "T.KS", "name": "t",
                "market": "KR", "전략": "안정", "진입가": 진입, "목표가": 목표,
                "손절가": 손절, "보유상한일": 상한, "상태": "보유중",
                "채점일": None, "결과": None, "수익률": None}]})

            def mp(t, period="3mo"):
                d = pd.date_range(datetime.now(KST) - timedelta(days=len(종가들)),
                                  periods=len(종가들), tz=KST)
                c = pd.Series(종가들, index=d)
                return pd.DataFrame({"Close": c, "High": c * 1.005,
                                     "Low": c * 저가배수}, index=d)

            pt.grade_pending_signals(mp)
            return pt._load_log()["signals"][0]
        finally:
            if os.path.exists(pt._log_path()):
                os.remove(pt._log_path())

    def test_intraday_dip_not_counted_as_loss(self):
        """장중 -6% 스침 + 종가는 손절선 위 + 이후 회복 → 패가 아니어야 한다."""
        s = self._grade([100, 98, 96, 97, 100, 104, 107, 109, 110, 110] + [110] * 15,
                        저가배수=0.94)
        assert s["결과"] == "승"

    def test_real_decline_is_loss(self):
        """종가가 손절선 아래로 내려가면 정상적으로 패."""
        s = self._grade([100, 97, 94, 92, 90, 89, 88, 88, 88, 88] + [88] * 15)
        assert s["결과"] == "패"

    def test_target_hit_is_win(self):
        s = self._grade([100, 98, 101, 105, 109, 113, 115, 115, 115, 115] + [115] * 15,
                        경과=25)
        assert s["결과"] == "승"

    def test_pending_not_graded_early(self):
        """보유 기간이 남았고 목표·손절 미도달이면 성급히 채점하지 않는다."""
        # 신호 후 5거래일: 진입가(100) 체결 → 목표·손절 미도달 → 21일 보유기한 전
        s = self._grade([103] * 10 + [100, 99, 101, 102, 103], 경과=5)
        assert s["상태"] == "보유중"

    def test_grading_version_tagged(self):
        s = self._grade([100, 98, 101, 105, 109, 113, 115] + [115] * 15, 경과=25)
        assert s.get("채점버전")


class TestLegacyMigration:
    """구버전 채점 기록은 통계에서 분리하되 보존해야 한다 (v5.26)."""

    def test_migration_separates_and_preserves(self, monkeypatch, tmp_path):
        import os, json
        import performance_tracker as pt
        # 임시 폴더에서 실행 (v5.32: 예전엔 진짜 signal_log_legacy.json을 지웠다)
        monkeypatch.setattr(pt, "__file__", str(tmp_path / "performance_tracker.py"))
        monkeypatch.setattr(pt, "_LOG_FILENAME", "test_migration.json")
        legacy_p = os.path.join(
            os.path.dirname(os.path.abspath(pt.__file__)), "signal_log_legacy.json")
        for p in (pt._log_path(), legacy_p):
            if os.path.exists(p):
                os.remove(p)
        try:
            sigs = [{"id": f"a{i}", "날짜": "2026-07-01", "ticker": f"T{i}.KS",
                     "name": "t", "market": "KR", "전략": "안정", "진입가": 100,
                     "목표가": 112, "손절가": 95, "보유상한일": 30,
                     "상태": "채점완료", "채점일": "2026-08-01",
                     "결과": "패", "수익률": -5.0} for i in range(5)]
            sigs.append({"id": "h", "날짜": "2026-08-02", "ticker": "H.KS",
                         "name": "h", "market": "KR", "전략": "안정", "진입가": 100,
                         "목표가": 112, "손절가": 95, "보유상한일": 30,
                         "상태": "보유중", "채점일": None,
                         "결과": None, "수익률": None})
            pt._save_log({"signals": sigs})

            r = pt.migrate_legacy_log()
            assert r["이관"] == 5 and r["유지"] == 1
            # 통계에서 제외됐는지
            summary = pt.get_performance_summary()
            assert summary["전체_채점"] == 0 and summary["보유중"] == 1
            # 아카이브에 보존됐는지
            arch = json.load(open(legacy_p, encoding="utf-8"))
            assert len(arch["signals"]) == 5
        finally:
            for p in (pt._log_path(), legacy_p):
                if os.path.exists(p):
                    os.remove(p)


# ═══════════════════════════════════════════════════════════
# 12. v5.27 채점 엔진 (리포트 매매계획 재현 · 중복 · 게이트 · NaN)
# ═══════════════════════════════════════════════════════════
def _bars(closes, opens=None, low_mult=0.995, high_mult=1.005):
    import pandas as pd
    idx = pd.date_range("2026-10-01", periods=len(closes))
    c = pd.Series(closes, index=idx, dtype=float)
    o = pd.Series(opens if opens else closes, index=idx, dtype=float)
    return pd.DataFrame({"Open": o, "High": c * high_mult, "Low": c * low_mult, "Close": c})


class TestSimulateTrade:
    PLAN = {"stop_pct": -5, "t1_pct": 12, "t2_pct": 25, "trail_pct": 8,
            "hold_bars": 21, "order_bars": 3, "split": True}

    def test_split_exit_t1_then_trailing(self):
        from performance_tracker import simulate_trade
        # 체결 100 → 113(1차 절반 +12%) → 고점 113.6 대비 -8%(104.5) 이탈 시 나머지 청산
        r = simulate_trade(_bars([100, 105, 113, 110, 104]), 100, self.PLAN)
        assert r["상태"] == "청산" and r["사유"] == "트레일링"
        assert abs(r["수익률"] - (0.5 * 12 + 0.5 * 4)) < 0.01

    def test_breakeven_floor_after_t1(self):
        from performance_tracker import simulate_trade
        # 1차 익절 후 본전(100) 아래로 떨어지면 나머지는 본전 근처에서 정리 → 승
        r = simulate_trade(_bars([100, 113, 99]), 100, self.PLAN)
        assert r["수익률"] > 0

    def test_t2_full_exit(self):
        from performance_tracker import simulate_trade
        r = simulate_trade(_bars([100, 113, 120, 126]), 100, self.PLAN)
        assert r["사유"] == "2차목표" and abs(r["수익률"] - 18.5) < 0.01

    def test_gap_down_fill_at_open(self):
        from performance_tracker import simulate_trade
        # 시가 95로 갭하락 → 진입가 100이 아니라 95에 체결
        r = simulate_trade(_bars([96, 100] + [100] * 25, opens=[95, 100] + [100] * 25),
                           100, self.PLAN)
        assert r["사유"] == "기한청산" and r["수익률"] > 5

    def test_order_expires(self):
        from performance_tracker import simulate_trade
        r = simulate_trade(_bars([105, 106, 107, 99]), 100, self.PLAN)
        assert r["상태"] == "미체결"   # 3거래일 안에 안 내려옴 (4일째 하락은 무효)

    def test_momentum_single_target(self):
        from performance_tracker import simulate_trade
        plan = {"stop_pct": -2.5, "t1_pct": 5, "t2_pct": None, "trail_pct": 3,
                "hold_bars": 2, "order_bars": 1, "split": False}
        assert simulate_trade(_bars([100, 106]), 100, plan)["사유"] == "익절"
        assert simulate_trade(_bars([100, 97]), 100, plan)["사유"] == "손절"

    def test_nan_rows_dropped(self):
        """마지막 봉 종가가 NaN(장중 미완성)이어도 수익률이 nan이 되면 안 된다."""
        import math, pandas as pd
        from performance_tracker import _bars_after
        df = _bars([100] * 25 + [float("nan")])
        b = _bars_after(df, "2026-09-30")
        assert not b["Close"].isna().any()


class TestDuplicatesAndGate:
    def _setup(self, name):
        import os
        import performance_tracker as pt
        pt._LOG_FILENAME = name
        if os.path.exists(pt._log_path()):
            os.remove(pt._log_path())
        return pt

    def _cleanup(self, pt):
        import os
        if os.path.exists(pt._log_path()):
            os.remove(pt._log_path())

    def test_record_skips_while_holding(self):
        pt = self._setup("t_dup_rec.json")
        try:
            pt._save_log({"signals": [{"id": "a", "날짜": "2026-11-01", "ticker": "META",
                          "전략": "안정", "상태": "보유중"}]})
            n = pt.record_signals([{"ticker": "META", "진입가": 1, "목표가": 2, "손절가": 0.9}], "안정")
            assert n == 0     # 이미 보유중 → 새 거래로 기록하지 않음
        finally:
            self._cleanup(pt)

    def test_mark_duplicates_history(self):
        import performance_tracker as pt
        sigs = [
            {"ticker": "A", "전략": "안정", "날짜": "2026-10-01", "상태": "채점완료", "청산일": "2026-10-20"},
            {"ticker": "A", "전략": "안정", "날짜": "2026-10-05", "상태": "채점완료", "청산일": "2026-10-21"},
            {"ticker": "A", "전략": "안정", "날짜": "2026-10-25", "상태": "채점완료", "청산일": "2026-11-05"},
        ]
        assert pt._mark_duplicates(sigs) == 1
        assert [s["상태"] for s in sigs] == ["채점완료", "중복", "채점완료"]

    def test_gate_observation_mode(self):
        pt = self._setup("t_gate.json")
        try:
            sigs = [{"id": f"x{i}", "날짜": "2026-10-01", "ticker": f"T{i}", "전략": "모멘텀",
                     "상태": "채점완료", "채점버전": pt.GRADING_VERSION,
                     "청산일": f"2026-10-{i % 28 + 1:02d}", "수익률": -3.0 if i % 4 else 4.0}
                    for i in range(30)]
            pt._save_log({"signals": sigs})
            g = pt.get_strategy_gate("모멘텀", {})
            assert g["상태"] == "관찰" and g["평균"] < 0
            assert "관찰 모드" in pt.format_gate_warning(g, "모멘텀 전략")
            assert pt.get_strategy_gate("모멘텀", {"PERF_GATE_ENABLED": 0})["상태"] == "정상"
        finally:
            self._cleanup(pt)

    def test_gate_insufficient_data(self):
        pt = self._setup("t_gate2.json")
        try:
            pt._save_log({"signals": []})
            assert pt.get_strategy_gate("안정", {})["상태"] == "데이터부족"
        finally:
            self._cleanup(pt)

    def test_summary_ignores_nan(self):
        pt = self._setup("t_nan.json")
        try:
            pt._save_log({"signals": [
                {"id": "a", "날짜": "2099-01-01", "ticker": "A", "전략": "안정", "상태": "채점완료",
                 "채점버전": pt.GRADING_VERSION, "청산일": "2099-01-02", "수익률": 10.0, "결과": "승"},
                {"id": "b", "날짜": "2099-01-01", "ticker": "B", "전략": "안정", "상태": "채점완료",
                 "채점버전": pt.GRADING_VERSION, "청산일": "2099-01-02", "수익률": float("nan"), "결과": "중립"},
            ]})
            s = pt.get_performance_summary(최근일수=36500)
            assert s["안정"]["평균수익률"] == 10.0    # NaN 때문에 평균이 nan 되던 버그 방지
        finally:
            self._cleanup(pt)


class TestRegradeOldVersion:
    def test_v526_records_regraded(self):
        """구 채점기준(v5.26) 기록은 가격 데이터로 새 기준에 맞게 재채점된다."""
        import os, pandas as pd
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo
        import performance_tracker as pt
        KST = ZoneInfo("Asia/Seoul")
        pt._LOG_FILENAME = "t_regrade.json"
        try:
            발생 = (datetime.now(KST) - timedelta(days=40)).strftime("%Y-%m-%d")
            pt._save_log({"signals": [{
                "id": "x", "날짜": 발생, "ticker": "T", "name": "t", "market": "KR",
                "전략": "안정", "진입가": 100, "목표가": 125, "손절가": 95,
                "보유상한일": 30, "상태": "채점완료", "결과": "패", "수익률": -6.0,
                "채점일": "2026-11-01", "채점버전": "v5.26"}]})

            def mp(t, period="1y"):
                d = pd.date_range(datetime.now(KST) - timedelta(days=35), periods=30, tz=KST)
                c = pd.Series([100, 105, 113, 115, 116] + [116] * 25, index=d)
                return pd.DataFrame({"Close": c, "High": c * 1.005, "Low": c * 0.995}, index=d)

            st = pt.grade_pending_signals(mp, {})
            s = pt._load_log()["signals"][0]
            assert st["재채점"] == 1 and s["채점버전"] == pt.GRADING_VERSION
            assert s["결과"] == "승"           # 1차 익절 + 기한청산
            assert st["알림"] == []             # 재채점은 알림 폭탄을 만들지 않음
        finally:
            if os.path.exists(pt._log_path()):
                os.remove(pt._log_path())


# ═══════════════════════════════════════════════════════════
# 13. v5.28 AI 계층 — 모델 자동 선택·생각량 제어·실패 가시화·AI 뉴스
# ═══════════════════════════════════════════════════════════
class _Resp:
    def __init__(self, status=200, js=None, text=""):
        self.status_code, self._js = status, js
        self.text = text or (json.dumps(js) if js is not None else "")
    def json(self):
        return self._js

import json  # noqa: E402  (_Resp에서 사용)


def _reset_ai(monkeypatch, groq=True, gemini=True):
    import ai_analyst as ai
    for p in ai.AI_STATUS:
        ai.AI_STATUS[p] = {"ok": 0, "fail": 0, "last_err": "", "model": None}
    ai._DEAD_MODELS.clear(); ai._AVAILABLE.clear(); ai._ANNOUNCED = True
    ai._SEARCH_UNSUPPORTED.clear()
    for k in ("AI_GROQ_MODELS", "AI_GEMINI_MODELS", "AI_SEARCH_MODELS"):
        monkeypatch.delenv(k, raising=False)
    if groq: monkeypatch.setenv("GROQ_API_KEY", "g")
    else: monkeypatch.delenv("GROQ_API_KEY", raising=False)
    if gemini: monkeypatch.setenv("GEMINI_API_KEY", "m")
    else: monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(ai, "load_dotenv", lambda *a, **k: None)
    return ai


class TestAIModelSelection:
    def test_picks_first_available_and_skips_retired(self, monkeypatch):
        """종료된 llama는 목록에 없으므로 건너뛰고 gpt-oss-120b를 고른다."""
        ai = _reset_ai(monkeypatch)
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(
            200, {"data": [{"id": "openai/gpt-oss-120b"}, {"id": "openai/gpt-oss-20b"}]}))
        sent = {}
        def post(url, json=None, **k):
            sent.update(json); return _Resp(200, {"choices": [{"message": {"content": "좋음"}}]})
        monkeypatch.setattr(ai.requests, "post", post)
        assert ai._call_groq("hi", 300) == "좋음"
        assert sent["model"] == "openai/gpt-oss-120b"
        assert sent["reasoning_effort"] == "low"             # 생각량 제어
        assert sent["max_completion_tokens"] >= 1024          # 생각 토큰 여유 (Groq TPM 고려)

    def test_model_gone_falls_to_next(self, monkeypatch):
        ai = _reset_ai(monkeypatch)
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))   # 목록 조회 실패
        calls = []
        def post(url, json=None, **k):
            calls.append(json["model"])
            if json["model"] == "openai/gpt-oss-120b":
                return _Resp(404, text='{"error":{"code":"model_not_found"}}')
            return _Resp(200, {"choices": [{"message": {"content": "ok"}}]})
        monkeypatch.setattr(ai.requests, "post", post)
        assert ai._call_groq("hi") == "ok"
        assert calls[0] == "openai/gpt-oss-120b" and len(calls) == 2
        assert "openai/gpt-oss-120b" in ai._DEAD_MODELS

    def test_env_override(self, monkeypatch):
        ai = _reset_ai(monkeypatch)
        monkeypatch.setenv("AI_GROQ_MODELS", "my/model-a, my/model-b")
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        assert ai._candidates("groq", ai._prefs("AI_GROQ_MODELS", ai._GROQ_PREFS_DEFAULT)) \
            == ["my/model-a", "my/model-b"]


class TestGeminiThinking:
    def test_thinking_config_and_thought_parts_dropped(self, monkeypatch):
        ai = _reset_ai(monkeypatch, groq=False)
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(
            200, {"models": [{"name": "models/gemini-3.8-flash",
                              "supportedGenerationMethods": ["generateContent"]}]}))
        sent = {}
        def post(url, json=None, **k):
            sent.update(json)
            return _Resp(200, {"candidates": [{"content": {"parts": [
                {"text": "생각중...", "thought": True}, {"text": "최종 답"}]}}]})
        monkeypatch.setattr(ai.requests, "post", post)
        assert ai._call_ai("sys", "user") == "최종 답"
        assert sent["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
        assert sent["generationConfig"]["maxOutputTokens"] >= 2048

    def test_empty_max_tokens_tries_next_model(self, monkeypatch):
        ai = _reset_ai(monkeypatch, groq=False)
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        def post(url, json=None, **k):
            if "gemini-3.8-flash" in url:
                return _Resp(200, {"candidates": [{"finishReason": "MAX_TOKENS",
                                                   "content": {"parts": []}}]})
            return _Resp(200, {"candidates": [{"content": {"parts": [{"text": "답"}]}}]})
        monkeypatch.setattr(ai.requests, "post", post)
        assert ai._call_gemini_direct("s", "u") == "답"

    def test_search_returns_sources_and_uses_25_first(self, monkeypatch):
        ai = _reset_ai(monkeypatch, groq=False)
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        urls = []
        def post(url, json=None, **k):
            urls.append(url)
            assert json["tools"] == [{"google_search": {}}]
            assert json["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
            return _Resp(200, {"candidates": [{"content": {"parts": [{"text": "검색답"}]},
                "groundingMetadata": {"groundingChunks": [{"web": {"title": "T", "uri": "U"}}]}}]})
        monkeypatch.setattr(ai.requests, "post", post)
        text, src = ai.call_gemini_search("q")
        assert text == "검색답" and src == [("T", "U")]
        assert "gemini-2.5-flash-lite" in urls[0]


class TestAIFailureVisibility:
    def test_status_line_when_all_fail(self, monkeypatch):
        ai = _reset_ai(monkeypatch)
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        monkeypatch.setattr(ai.requests, "post", lambda *a, **k: _Resp(404, text="model_not_found"))
        assert ai._call_ai("s", "u") == ""
        line = ai.get_ai_status_line()
        assert "AI 해설 생략" in line and "모델 종료" in line

    def test_no_status_line_when_ok(self, monkeypatch):
        ai = _reset_ai(monkeypatch)
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        monkeypatch.setattr(ai.requests, "post", lambda *a, **k: _Resp(
            200, {"choices": [{"message": {"content": "ok"}}]}))
        ai._call_ai("s", "u")
        assert ai.get_ai_status_line() == ""

    def test_health_recorded(self, monkeypatch):
        import observability as obs
        ai = _reset_ai(monkeypatch)
        obs.health._counts.clear()
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        monkeypatch.setattr(ai.requests, "post", lambda *a, **k: _Resp(
            200, {"choices": [{"message": {"content": "ok"}}]}))
        ai._call_ai("s", "u")
        assert obs.health.get_source_health()["AI-Groq"]["성공"] == 1


class TestAINews:
    HEADS = [
        {"title": "코스피 1.2% 상승 마감…반도체 강세", "publisher": "연합뉴스", "date": "01/04 15:40",
         "link": "https://news.google.com/a"},
        {"title": "삼성전자 3% 올라 코스피 상승 견인", "publisher": "한국경제", "date": "01/04 15:42"},
        {"title": "미 국채 금리 급등에 증시 부담", "publisher": "매일경제", "date": "01/04 14:00"},
        {"title": "Oil jumps 4% on Iran tension", "publisher": "Reuters", "date": "01/04 13:00"}]

    def _brief(self, monkeypatch, 이슈, 검사, heads=None, 번역=""):
        """1번째 AI 호출 = 이슈 고르기, 2번째 = 사실 확인."""
        ai = _reset_ai(monkeypatch)
        import data_loader
        답 = iter([이슈, 검사])
        self.질문 = []
        def fake(s, u, max_tokens=300):
            self.질문.append(u)
            return json.dumps(next(답), ensure_ascii=False)
        monkeypatch.setattr(ai, "_call_ai", fake)
        monkeypatch.setattr(ai, "translate_to_korean_one_line", lambda x: 번역)
        monkeypatch.setattr(data_loader, "get_market_headlines",
                            lambda q, lang, n: (self.HEADS if heads is None else heads) if lang == "ko" else [])
        monkeypatch.setattr(ai, "call_gemini_search", lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("기사가 있으면 검색 AI를 부르면 안 됨")))
        return ai.get_market_news_briefing()

    def test_verified_issue_shows_source(self, monkeypatch):
        out = self._brief(monkeypatch,
                          [{"ids": [1, 2], "title": "반도체 강세에 코스피 상승", "sentiment": "호재",
                            "summary": "코스피가 1.2% 올라 마감했다"}], [{"id": 1, "ok": True}])
        assert "*반도체 강세에 코스피 상승* [호재]" in out and "1.2%" in out
        assert "연합뉴스 01/04 15:40 외 1곳" in out and "[원문](https://news.google.com/a)" in out
        assert "코스피 1.2% 상승 마감" in self.질문[0]      # 실제 제목이 근거로 전달됨

    def test_invented_number_falls_back_to_headline(self, monkeypatch):
        out = self._brief(monkeypatch,
                          [{"ids": [1], "title": "코스피 급등", "sentiment": "호재", "summary": "7.7% 올랐다"},
                           {"ids": [3], "title": "금리 급등 부담", "sentiment": "악재", "summary": ""}],
                          [{"id": 1, "ok": True}, {"id": 2, "ok": True}])
        assert "7.7" not in out and "코스피 1.2% 상승 마감…반도체 강세 [제목만]" in out
        assert "*금리 급등 부담* [악재]" in out

    def test_checker_rejects_or_is_silent(self, monkeypatch):
        """사실 확인 AI가 거절하거나 답이 없으면 요약을 쓰지 않는다."""
        이슈 = [{"ids": [3], "title": "국채 금리 하락에 증시 안도", "sentiment": "호재", "summary": ""}]
        for 검사 in ([{"id": 1, "ok": False}], []):
            out = self._brief(monkeypatch, 이슈, 검사)
            assert "안도" not in out and "미 국채 금리 급등에 증시 부담 [제목만]" in out

    def test_unknown_article_number_is_dropped(self, monkeypatch):
        out = self._brief(monkeypatch, [{"ids": [99], "title": "지어낸 이슈", "summary": ""}], [])
        assert "지어낸" not in out and "코스피 1.2% 상승 마감" in out     # 최신 제목으로 대체
        assert "Oil jumps" not in out

    def test_english_headline_translation_checked(self, monkeypatch):
        이슈 = [{"ids": [4], "title": "Oil jumps", "sentiment": "악재", "summary": ""}]
        assert "유가 4% 급등" in self._brief(monkeypatch, 이슈, [], 번역="이란 긴장에 유가 4% 급등")
        assert self._brief(monkeypatch, 이슈, [], 번역="유가 9% 급등") == ""   # 숫자가 바뀐 번역은 버림

    def test_no_headlines_uses_labeled_search_without_numbers(self, monkeypatch):
        ai = _reset_ai(monkeypatch)
        import data_loader
        monkeypatch.setattr(data_loader, "get_market_headlines", lambda *a, **k: [])
        monkeypatch.setattr(ai, "call_gemini_search", lambda *a, **k: (json.dumps([
            {"title": "금리 인상 우려", "summary": "증시가 부담을 받았다"},
            {"title": "나스닥 급락", "summary": "나스닥이 3.1% 내렸다"}], ensure_ascii=False), []))
        out = ai.get_market_news_briefing()
        assert "대조 못 함" in out and "금리 인상 우려" in out and "나스닥" not in out
        monkeypatch.setattr(ai, "call_gemini_search", lambda *a, **k: ("", []))
        assert ai.get_market_news_briefing() == ""

    def test_koreanize_rejects_changed_numbers(self, monkeypatch):
        ai = _reset_ai(monkeypatch)
        영 = [{"title": "Oil jumps 4% today", "summary": ""}]
        for 번역, 기대 in (("유가 4% 급등", 1), ("유가 9% 급등", 0)):
            monkeypatch.setattr(ai, "_call_ai", lambda *a, t=번역, **k: json.dumps(
                [{"title": t, "stocks": "", "summary": ""}], ensure_ascii=False))
            assert len(ai._koreanize_briefing(영)) == 기대

    def test_index_line_uses_prices(self):
        from strategy_utils import index_move_line
        s = pd.Series([100.0, 102.0, 101.0], index=pd.to_datetime(["2026-12-30", "2026-12-31", "2027-01-04"]))
        줄 = index_move_line({"BENCH_KR_CLOSE": s, "BENCH_US_CLOSE": s.iloc[:2]}, _kst(2027, 1, 4, 11, 0))
        assert "코스피 -0.98% (01/04 장중)" in 줄 and "S&P500 +2.00% (12/31 종가)" in 줄
        assert index_move_line({}) == ""

    def test_source_link_in_html(self):
        from report_generator import _inline_md
        assert '<a href="https://n.com/a?x=1&amp;y=2"' in _inline_md("출처 · [원문](https://n.com/a?x=1&y=2)")
        assert "<a" not in _inline_md("[악재] (참고)")

    def test_cut_at_word_boundary(self):
        from ai_analyst import _cut
        assert _cut("Treasury yields climb", 20) == "Treasury yields…"
        assert _cut("짧은 제목", 20) == "짧은 제목" and _cut(None, 5) == ""

    def test_curate_batch_chunks_and_parses(self, monkeypatch):
        ai = _reset_ai(monkeypatch)
        calls = []
        def fake_ai(sys_p, user, max_tokens=300):
            calls.append(user)
            keys = [k for k in ("A", "B", "C", "D") if f"[{k}]" in user]
            return json.dumps({k: {"핵심": f"{k} 핵심", "뉴스": [
                {"text": f"{k} 뉴스", "sentiment": "호재"}, {"text": "x", "sentiment": "이상값"}]}
                for k in keys}, ensure_ascii=False)
        monkeypatch.setattr(ai, "_call_ai", fake_ai)
        items = [{"key": k, "name": k, "변동률": 1.0, "headlines": ["h1", "h2"]} for k in "ABCD"]
        out = ai.curate_stock_news_batch(items)
        assert len(calls) == 2                          # 3종목씩 묶음
        assert out["D"]["핵심"] == "D 핵심"
        assert out["A"]["뉴스"][1]["sentiment"] == "중립"  # 이상값은 중립으로

    def test_search_stock_news_parses(self, monkeypatch):
        ai = _reset_ai(monkeypatch)
        monkeypatch.setattr(ai, "call_gemini_search", lambda *a, **k: (
            '```json\n[{"text":"수주 공시","date":"2026-12-05"},{"text":"실적 발표"}]\n```', []))
        assert ai.search_stock_news("삼성", "005930.KS", 6.0) == ["수주 공시", "실적 발표"]

    def test_bulk_news_no_longer_calls_ai_search(self, monkeypatch):
        """100여 종목 일괄 수집에서는 AI 검색을 쓰지 않는다 (무료 한도 보호)."""
        import data_loader
        monkeypatch.setattr(data_loader, "_get_news_gemini_grounding",
                            lambda *a, **k: (_ for _ in ()).throw(AssertionError("호출 금지")))
        for f in ("_get_news_alphavantage", "_get_news_google_rss", "_get_news_gnews",
                  "_get_news_newsapi", "_get_news_yfinance"):
            monkeypatch.setattr(data_loader, f, lambda *a, **k: [])
        assert data_loader.get_news("005930.KS", "삼성전자", 9.0) == []


class TestSearchFallbackChain:
    """v5.29: 무료 키 검색 미지원은 고장이 아니라 '미지원' — Groq 브라우저 검색으로 넘어간다."""
    LIMIT0 = '{"error":{"code":429,"message":"You exceeded your current quota ... limit: 0, model: gemini-3.6-flash"}}'

    def test_gemini_free_block_then_groq_browser(self, monkeypatch):
        import observability as obs
        ai = _reset_ai(monkeypatch)
        obs.health._counts.clear()
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        def post(url, json=None, **k):
            if "generativelanguage" in url:
                return _Resp(429, text=self.LIMIT0)
            assert json["tools"] == [{"type": "browser_search"}]
            return _Resp(200, {"choices": [{"message": {"content": "코스피 상승 마감",
                "executed_tools": [{"search_results": {"results": [
                    {"title": "기사", "url": "https://x"}]}}]}}]})
        monkeypatch.setattr(ai.requests, "post", post)
        text, src = ai.call_gemini_search("q")
        assert text == "코스피 상승 마감" and src == [("기사", "https://x")]
        assert "gemini" in ai._SEARCH_UNSUPPORTED
        assert ai.AI_STATUS["search"]["fail"] == 0           # 미지원은 실패로 안 셈
        assert "AI-검색" in obs.health.get_source_health()
        assert obs.health.get_source_health()["AI-검색"]["실패"] == 0

    def test_both_unsupported_no_failure_no_retry(self, monkeypatch):
        import observability as obs
        ai = _reset_ai(monkeypatch)
        obs.health._counts.clear()
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        calls = []
        def post(url, json=None, **k):
            calls.append(url)
            if "generativelanguage" in url:
                return _Resp(429, text=self.LIMIT0)
            return _Resp(400, text='{"error":{"message":"browser_search tool is not available on the free plan"}}')
        monkeypatch.setattr(ai.requests, "post", post)
        assert ai.call_gemini_search("q") == ("", [])
        n = len(calls)
        assert ai.call_gemini_search("q2") == ("", [])
        assert len(calls) == n                               # 미지원 판정 후엔 재시도 안 함
        assert "미지원" in ai.search_status()
        assert "AI-검색" not in obs.health.get_source_health()   # 3일 연속 실패 경고 대상 아님

    def test_real_quota_exhaustion_is_failure(self, monkeypatch):
        ai = _reset_ai(monkeypatch, groq=False)
        monkeypatch.setattr(ai.time, "sleep", lambda s: None)   # 재시도 대기 생략
        monkeypatch.setattr(ai.requests, "get", lambda *a, **k: _Resp(500))
        monkeypatch.setattr(ai.requests, "post", lambda *a, **k: _Resp(
            429, text='{"error":{"message":"Resource exhausted, limit: 500 per day"}}'))
        assert ai.call_gemini_search("q") == ("", [])
        assert ai.AI_STATUS["search"]["fail"] >= 1
        assert "실패" in ai.search_status()


# ═══════════════════════════════════════════════════════════
# v5.31 거래비용 · 시장별 날짜 · 시장별 국면
# ═══════════════════════════════════════════════════════════
def _kst(y, m, d, h, mi=0):
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime(y, m, d, h, mi, tzinfo=ZoneInfo("Asia/Seoul"))


class TestV531:
    def test_costs_deducted(self):
        from performance_tracker import build_plan, simulate_trade
        sig = {"진입가": 100, "목표가": 105, "손절가": 97.5, "전략": "모멘텀", "market": "KR"}
        r = simulate_trade(_bars([100, 106]), 100, build_plan(sig, {}))
        assert abs(r["비용전수익률"] - 5) < 0.01
        assert abs(r["수익률"] - ((1.05 * (1 - 0.0035) / 1.0015 - 1) * 100)) < 0.01

    def test_us_signal_after_midnight_kst(self):
        from strategy_utils import signal_base_date
        # 한국 1/6 05:52 = 뉴욕 1/5 15:52(장중) → 1/6 미국장부터 채점
        assert signal_base_date("US", _kst(2027, 1, 6, 5, 52)) == "2027-01-05"
        # 한국 1/6 14:00 = 뉴욕 1/6 00:00(개장 전) → 1/6 미국장부터 채점
        assert signal_base_date("US", _kst(2027, 1, 6, 14, 0)) == "2027-01-05"

    def test_kr_signal_before_and_during_session(self):
        from strategy_utils import signal_base_date
        assert signal_base_date("KR", _kst(2027, 1, 6, 5, 52)) == "2027-01-05"
        assert signal_base_date("KR", _kst(2027, 1, 6, 13, 0)) == "2027-01-06"

    def test_last_closed_date(self):
        from strategy_utils import last_closed_date
        assert last_closed_date("KR", _kst(2027, 1, 6, 13, 0)) == "2027-01-05"
        assert last_closed_date("KR", _kst(2027, 1, 6, 16, 0)) == "2027-01-06"
        assert last_closed_date("US", _kst(2027, 1, 6, 0, 16)) == "2027-01-04"
        assert last_closed_date("US", _kst(2027, 7, 6, 5, 30)) == "2027-07-05"   # 서머타임
        assert last_closed_date("CRYPTO", _kst(2027, 1, 6, 13, 0)) == "2027-01-05"

    def test_unfinished_bar_excluded(self):
        from performance_tracker import _bars_after
        b = _bars_after(_bars([100, 101, 90]), "2026-09-30", "2026-10-02")
        assert list(b["Close"]) == [100, 101]

    def test_phase_is_per_market(self, monkeypatch):
        import numpy as np, pandas as pd
        import market_phase as mp
        idx = pd.date_range("2026-01-01", periods=250)
        up = pd.DataFrame({"Close": np.linspace(100, 200, 250)}, index=idx)
        down = pd.DataFrame({"Close": np.linspace(200, 100, 250)}, index=idx)
        monkeypatch.setattr(mp, "_get_price",
                            lambda t, period="1y": {"^GSPC": up, "^KS11": down}.get(t))
        monkeypatch.setattr(mp, "_get_vix_fred", lambda: 15.0)
        monkeypatch.setattr(mp, "_get_usdkrw", lambda: (1300.0, "횡보"))
        kr, us = mp.detect_market_phase("KR"), mp.detect_market_phase("US")
        assert kr.score_threshold > us.score_threshold
        assert us.phase in (mp.Phase.STRONG_BULL, mp.Phase.MILD_BULL)

    def test_analyze_one_uses_own_market_threshold(self, monkeypatch):
        import scheduler_job as sj
        받은값 = {}
        monkeypatch.setattr(sj, "get_price_data", lambda *a, **k: None)
        monkeypatch.setattr(sj, "calc_signals",
                            lambda t, n, m, s: 받은값.update({m: s["BUY_SCORE_THRESHOLD"]}))
        import data_quality
        monkeypatch.setattr(data_quality, "check_price_data",
                            lambda *a, **k: {"심각도": "정상", "문제": ""})
        원본 = {"BUY_SCORE_THRESHOLD": 4, "THRESHOLD_BY_MARKET": {"KR": 4, "US": 2}}
        for m in ("KR", "US"):
            sj.analyze_one({"ticker": "T", "name": "t", "market": m}, 원본)
        assert 받은값 == {"KR": 4, "US": 2}
        assert 원본["BUY_SCORE_THRESHOLD"] == 4

    def test_portfolio_hidden_by_default(self):
        from config import load_settings
        assert float(load_settings().get("SHOW_PORTFOLIO", 0)) == 0

    def test_regrade_before_report_only_when_outdated(self, monkeypatch):
        import performance_tracker as pt
        호출 = []
        monkeypatch.setattr(pt, "grade_pending_signals", lambda *a: 호출.append(1))
        for 버전, 기대 in (("v5.27", True), (pt.GRADING_VERSION, False)):
            monkeypatch.setattr(pt, "_load_log", lambda v=버전: {
                "signals": [{"상태": "채점완료", "채점버전": v}]})
            assert pt.regrade_if_outdated(None, {}) is 기대
        assert len(호출) == 1


# ═══════════════════════════════════════════════════════════
# v5.32 시장 국면 필터 — 판정·미래정보 금지·검증 연구
# ═══════════════════════════════════════════════════════════
def _idx_series(vals, start="2026-01-01"):
    import pandas as pd
    return pd.Series(vals, index=pd.bdate_range(start, periods=len(vals)), dtype=float)


class TestRegimeFilter:
    def test_uptrend_passes_downtrend_blocks(self):
        from strategy_utils import index_regime_ok
        up = _idx_series([100 + i for i in range(150)])
        down = _idx_series([250 - i for i in range(150)])
        기준 = str(up.index[-1].date())
        for rule in ("ma20", "ma60", "ma120", "ma60_up"):
            assert index_regime_ok(up, 기준, rule) is True
            assert index_regime_ok(down, 기준, rule) is False

    def test_no_lookahead(self):
        """신호 당일 급등으로 이평선을 넘어도, 전 거래일 기준이면 차단이어야 한다."""
        from strategy_utils import index_regime_ok
        vals = [200 - i * 0.5 for i in range(100)] + [400]   # 마지막 날(신호일)만 폭등
        s = _idx_series(vals)
        신호일 = str(s.index[-1].date())
        assert index_regime_ok(s, 신호일, "ma20") is False    # 전날까지만 봄
        assert index_regime_ok(s, None, "ma20") is True       # 당일 포함하면 통과(대조군)

    def test_insufficient_and_off(self):
        from strategy_utils import index_regime_ok
        s = _idx_series([100] * 30)
        assert index_regime_ok(s, None, "ma120") is None
        assert index_regime_ok(None, None, "ma60") is None
        assert index_regime_ok(None, None, "off") is True

    def test_rule_from_settings(self):
        from strategy_utils import regime_rule_from_settings as r
        assert r({}) == "off" and r({"REGIME_FILTER_MA": 0}) == "off"
        assert r({"REGIME_FILTER_MA": 60}) == "ma60"
        assert r({"REGIME_FILTER_MA": 60, "REGIME_FILTER_RISING": 1}) == "ma60_up"
        assert r({"REGIME_FILTER_MA": 120.0}) == "ma120"
        assert r({"REGIME_FILTER_MA": 33}) == "off"


class TestRegimeFilterStudy:
    def test_study_splits_by_market_regime(self):
        """상승장 신호(이익)와 하락장 신호(손실)를 필터가 정확히 가르는지."""
        import performance_tracker as pt
        idx = _idx_series([100 + i for i in range(130)] + [230 - i * 2 for i in range(60)])
        settings = {"BENCH_KR_CLOSE": idx}
        상승일 = str(idx.index[125].date())
        하락일 = str(idx.index[185].date())
        거래 = ([({"market": "KR", "날짜": 상승일}, 5.0)] * 6 +
               [({"market": "KR", "날짜": 하락일}, -6.0)] * 6 +
               [({"market": "CRYPTO_KRW", "날짜": 하락일}, 1.0)])
        rows = {r["규칙"]: r for r in pt._regime_filter_study(거래, settings)}
        assert rows["off"]["n"] == 13 and rows["off"]["현재"] is True
        assert rows["ma60"]["n"] == 7 and rows["ma60"]["차단n"] == 6
        assert rows["ma60"]["평균"] > 0 > rows["ma60"]["차단평균"]
        assert rows["ma60"]["판단불가"] == 1          # 크립토는 지수 없음 → 통과 처리

    def test_variant_study_contains_filter_and_report_line(self, monkeypatch, tmp_path):
        import os, pandas as pd
        import performance_tracker as pt
        monkeypatch.setattr(pt, "_LOG_FILENAME", str(tmp_path / "log.json"))
        monkeypatch.setattr(pt, "last_closed_date", lambda m: "2027-12-31")
        monkeypatch.setattr(pt.os.path, "dirname", lambda p: str(tmp_path))
        idx = _idx_series([100 + i for i in range(200)], start="2026-03-02")
        sigs = []
        for i in range(30):
            d = str(idx.index[140 + i].date())
            sigs.append({"id": f"s{i}", "날짜": d, "ticker": f"T{i}", "name": "t", "market": "KR",
                         "전략": "안정", "진입가": 100, "목표가": 125, "손절가": 95,
                         "상태": "채점완료", "채점버전": pt.GRADING_VERSION, "수익률": 1.0})
        pt._save_log({"signals": sigs})

        def mp(t, period="1y"):
            d = pd.bdate_range("2026-03-02", periods=260)   # 모든 신호가 보유기한까지 가도록 넉넉히
            c = pd.Series([100.0] * 260, index=d)
            c.iloc[150:] = 113.0
            # 저가를 낮게 둬서 모든 지정가(100)가 체결되게 함 (113 구간에서도)
            return pd.DataFrame({"Open": c, "High": c * 1.001, "Low": c * 0.85, "Close": c})

        study = pt.run_variant_study(mp, {"BENCH_KR_CLOSE": idx})
        assert "국면필터" in study and len(study["국면필터"]["안정"]) == 5
        txt = pt.format_variant_study(study, min_n=10)
        assert "국면 필터 검증" in txt

    def test_old_us_signal_date_is_shifted(self):
        """한국 날짜로 적힌 옛 미국 신호는 하루 앞당겨 미래 종가를 못 보게 한다."""
        from strategy_utils import regime_ref_date as f
        assert f({"market": "US", "날짜": "2026-12-16"}) == "2026-12-15"
        assert f({"market": "KR", "날짜": "2026-12-16"}) == "2026-12-16"
        assert f({"market": "US", "날짜": "2027-01-06", "기준봉일": "2027-01-05"}) == "2027-01-05"


# ═══════════════════════════════════════════════════════════
# v5.32 예약 실행 문지기 (slot_gate)
# ═══════════════════════════════════════════════════════════
class TestSlotGate:
    # 2027-01-04는 월요일
    def test_early_waits_until_slot(self):
        from slot_gate import decide
        slot, 날짜, 초 = decide(_kst(2027, 1, 4, 7, 0), {})
        assert (slot, 날짜) == ("morning", "2027-01-04") and 7200 <= 초 <= 7201

    def test_too_early_gives_up(self):
        from slot_gate import decide
        assert decide(_kst(2027, 1, 4, 5, 0), {}) is None

    def test_late_runs_original_slot(self):
        from slot_gate import decide
        assert decide(_kst(2027, 1, 4, 13, 30), {}) == ("morning", "2027-01-04", 0)
        # 자정을 넘긴 밤 시간대는 전날 것
        assert decide(_kst(2027, 1, 5, 2, 0), {}) == ("night", "2027-01-04", 0)

    def test_night_starts_at_half_past_midnight(self):
        from slot_gate import decide
        done = {"morning": "2027-01-04", "afternoon": "2027-01-04"}
        slot, 날짜, 초 = decide(_kst(2027, 1, 4, 23, 30), done)
        assert (slot, 날짜) == ("night", "2027-01-04") and 3600 <= 초 <= 3601

    def test_done_slot_is_skipped(self):
        from slot_gate import decide
        done = {"morning": "2027-01-04"}
        assert decide(_kst(2027, 1, 4, 10, 0), done) is None
        assert decide(_kst(2027, 1, 4, 13, 30), done)[0] == "afternoon"   # 다음 시간대 대기
        assert decide(_kst(2027, 1, 5, 9, 0), done) == ("morning", "2027-01-05", 0)

    def test_weekend(self):
        from slot_gate import decide
        assert decide(_kst(2027, 1, 2, 9, 30), {}) is None                   # 토요일
        assert decide(_kst(2027, 1, 3, 23, 40), {}) is None                  # 일요일 밤
        assert decide(_kst(2027, 1, 9, 1, 0), {})[:2] == ("night", "2027-01-08")   # 금요일 밤 → 토 새벽

    def test_private_repo_never_waits(self):
        from slot_gate import decide
        assert decide(_kst(2027, 1, 4, 8, 50), {}, 0) is None

    def test_mark_and_check(self, monkeypatch, tmp_path):
        import slot_gate as sg
        monkeypatch.setattr(sg, "_STATE_FILE", str(tmp_path / "s.json"))
        out = tmp_path / "out"
        monkeypatch.setenv("GITHUB_OUTPUT", str(out))
        sg.main(["--check", "morning", "2027-01-04"])
        sg.mark_done("morning", "2027-01-04")
        sg.main(["--check", "morning", "2027-01-04"])
        sg.main(["--check", "", ""])                                         # 직접 누른 실행
        assert out.read_text().split() == ["run=true", "run=false", "run=true"]

    def test_week_simulation_sends_each_slot_once(self):
        """매시간 깨우기가 0~9시간 제멋대로 늦어도 평일 15번을 정확히 한 번씩 보낸다."""
        import random
        from slot_gate import decide
        for seed in range(30):
            rng = random.Random(seed)
            도착 = sorted(_kst(2027, 1, 3, 15, 17) + timedelta(hours=h, minutes=rng.randint(0, 540))
                          for h in range(0, 24 * 6))
            state, 보냄, 끝 = {}, [], None
            for t in 도착:
                t = max(t, 끝) if 끝 else t          # 앞 실행이 끝날 때까지 줄 서기
                d = decide(t, state)
                if d:
                    slot, 날짜, 초 = d
                    state[slot] = 날짜
                    보냄.append((날짜, slot))
                    끝 = t + timedelta(seconds=초, minutes=6)
            assert len(보냄) == len(set(보냄)) == 15


# ═══════════════════════════════════════════════════════════
# v5.33 매수 조건 비교 (entry_study)
# ═══════════════════════════════════════════════════════════
def _walk(seed, n=900, drift=0.0005):
    r = np.random.default_rng(seed)
    d = pd.bdate_range("2023-06-01", periods=n)
    c = pd.Series(100 * np.cumprod(1 + r.normal(drift, 0.018, n)), index=d)
    o = c.shift().fillna(100)
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.006,
                         "Low": np.minimum(o, c) * 0.994, "Close": c,
                         "Volume": r.integers(1000, 5000, n).astype(float)})


class TestEntryStudy:
    PLAN = {"stop_pct": -5, "t1_pct": 12, "t2_pct": 25, "trail_pct": 8, "hold_bars": 21,
            "order_bars": 3, "split": True, "buy_cost": 0.0015, "sell_cost": 0.0015}

    def test_rules_do_not_see_future(self):
        """뒤쪽 자료를 잘라내도 그 전날까지의 신호와 진입가는 같아야 한다."""
        from entry_study import entry_prices, entry_rules
        df, b = _walk(1), _walk(2)["Close"]
        전체, 일부 = entry_rules(df, b), entry_rules(df.iloc[:600], b.iloc[:600])
        assert len(전체) == 6
        for k in 전체:
            pd.testing.assert_series_equal(전체[k].iloc[:600], 일부[k], check_freq=False)
        from entry_study import momentum_rules
        전체, 일부 = momentum_rules(df, b, {}), momentum_rules(df.iloc[:600], b.iloc[:600], {})
        assert len(전체) == 5
        for k in 전체:
            pd.testing.assert_series_equal(전체[k].iloc[:600], 일부[k], check_freq=False)
        pd.testing.assert_series_equal(entry_prices(df).iloc[:600], entry_prices(df.iloc[:600]),
                                       check_freq=False)

    def test_trades_do_not_overlap_and_start_next_day(self):
        from entry_study import backtest_rule
        d = pd.bdate_range("2026-01-01", periods=60)
        c = pd.Series(100.0, index=d)
        c.iloc[10:] = 94.0                       # 11번째 날에 종가 손절
        df = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c})
        신호 = pd.Series(False, index=d)
        신호.iloc[[5, 7, 9]] = True              # 7·9일은 보유 중 → 세지 않는다
        거래 = backtest_rule(df, 신호, pd.Series(100.0, index=d), self.PLAN)
        assert len(거래) == 1 and 거래[0][0] == d[5] and -6.5 < 거래[0][1] < -6
        지수 = pd.Series(range(100, 160), index=d, dtype=float)      # 5일째 105 → 10일째 110
        assert abs(backtest_rule(df, 신호, None, self.PLAN, 지수)[0][2] - 100 * 5 / 105) < 1e-9

    def test_next_open_buys_what_limit_misses(self):
        """바로 오르는 종목은 낮은 지정가로는 못 사지만 시가로는 산다."""
        from entry_study import backtest_rule
        d = pd.bdate_range("2026-01-01", periods=60)
        c = pd.Series(np.linspace(100, 160, 60), index=d)
        df = pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c})
        신호 = pd.Series([True] + [False] * 59, index=d)
        assert backtest_rule(df, 신호, c * 0.97, self.PLAN) == []
        assert backtest_rule(df, 신호, None, {**self.PLAN, "order_bars": 1})[0][1] > 10

    def test_momentum_rule_matches_live_signal(self, monkeypatch):
        """연구용 계산이 실제 모멘텀 신호(momentum.py)와 같은 날 켜져야 한다."""
        import momentum
        from entry_study import M_CURRENT, momentum_rules
        df, b = _walk(8, drift=0.001), _walk(28)["Close"]
        df.loc[df.index[::3], "Volume"] *= 4
        s = {"M_DAY_GAIN": 0.5, "M_RS_THRESHOLD": 0.5, "M_VOL_MULT": 1.2}
        신호 = momentum_rules(df, b, s)[M_CURRENT]
        켜짐 = 0
        for i in range(400, 900):
            monkeypatch.setattr(momentum, "get_price_data", lambda *a, i=i, **k: df.iloc[:i + 1])
            실제 = momentum.calc_momentum_signal("T", "t", "US", {**s, "BENCH_US_CLOSE": b.iloc[:i + 1]})
            assert 실제["충족"] == bool(신호.iloc[i])
            켜짐 += 실제["충족"]
        assert 켜짐 >= 20

    def test_study_end_to_end(self, monkeypatch, tmp_path):
        import entry_study as es
        monkeypatch.setattr(es, "_FILE", str(tmp_path / "e.json"))
        monkeypatch.setattr(es, "last_closed_date", lambda m: "2027-12-31")
        assert es.study_due() is True
        종목 = [{"ticker": f"T{i}", "name": "t", "market": "US"} for i in range(12)]
        종목[0]["market"] = "KR"
        결과 = es.run_entry_study(종목, lambda t, period: _walk(sum(map(ord, t))), {})
        assert 결과["종목수"] == 12 and len(결과["묶음"]) == 4
        for g in 결과["묶음"]:
            assert g["조건"][0]["이름"] == es.BASE and not g["조건"][0]["합격"]
            assert all(r["n"] == r["앞"]["n"] + r["뒤"]["n"] for r in g["조건"])
        글 = es.format_entry_study(결과)
        assert "모멘텀 · 국내" in 글 and "다음 날 시가" in 글 and "지수 대비" in 글
        assert es.study_due(결과["생성일"]) is False
        assert es.study_due("2099-01-01") is True

    def test_no_data_is_not_saved(self, monkeypatch, tmp_path):
        import entry_study as es
        monkeypatch.setattr(es, "_FILE", str(tmp_path / "e.json"))
        결과 = es.run_entry_study([{"ticker": "T", "market": "US"}], lambda t, period: None, {})
        assert es.format_entry_study(결과) == "" and es.study_due() is True

    def test_index_must_be_beaten_to_pass(self):
        import entry_study as es
        d = pd.bdate_range("2026-01-01", periods=100)
        def 표(지수):
            return es._summarize({es.BASE: [(x, 0.1, 지수) for x in d],
                                  "후보": [(x, 1.0, 지수) for x in d]}, d[50])
        빈글 = es.format_entry_study({"기간": "", "종목수": 1, "묶음": [
            {"제목": "x", "조건": es._summarize({es.BASE: [(d[0], 0.1, None)], "후보": []}, d[50])}]})
        assert "후보: 거래 없음" in 빈글
        assert 표(0.5)[1]["합격"] is True and 표(2.0)[1]["합격"] is False

    def test_live_index_comparison(self, monkeypatch):
        import performance_tracker as pt
        오늘 = pd.Timestamp(datetime.now(timezone(timedelta(hours=9))).date())
        d = pd.date_range(end=오늘, periods=10)
        monkeypatch.setattr(pt, "_load_log", lambda: {"signals": [{
            "전략": "모멘텀", "market": "KR", "상태": "채점완료", "채점버전": pt.GRADING_VERSION,
            "날짜": str(d[0].date()), "청산일": str(d[9].date()), "수익률": 1.0}]})
        글 = pt.format_index_comparison({"BENCH_KR_CLOSE": pd.Series(np.linspace(100, 103, 10), index=d)})
        assert "내 신호 +1.00% vs 지수 +3.00%" in 글 and "지수보다 못함" in 글
        assert pt.format_index_comparison({}) == ""
