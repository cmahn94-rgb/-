"""
ai_analyst.py — AI 시장 해석·뉴스 모듈 (Groq 1순위 / Gemini 폴백 / Gemini 검색)
=============================================================================
이 파일이 하는 일:
  1) get_market_news_briefing()        — 오늘 시장 핵심 이슈 3개 (실제 기사 제목 → AI 요약 → 대조)
  2) get_ai_market_commentary()        — 시장 코멘트 생성
  3) get_ai_signal_reasons_batch()     — 종목별 신호 이유 한 줄
  4) translate_to_korean_one_line_batch() — 영어 뉴스 번역
  5) search_stock_news()               — [v5.28] 신호 종목 뉴스를 AI가 구글 검색으로 수집
  6) curate_stock_news_batch()         — [v5.28] 뉴스 후보를 AI가 골라 한국어·호재/악재·핵심 정리

[v5.28 핵심 변경: 모델 자동 선택 + 생각량 제어 + 실패 가시화]
  - 기존: llama-3.3-70b(2026-08-16 종료)와 gemini-2.5-flash(퇴역 단계)를 코드에
    하나씩 박아둬서, 모델이 꺼지자 AI 기능이 몇 달간 경고 없이 사라졌다.
  - 변경: 선호 모델 목록을 두고, 실행마다 '사용 가능 모델 목록'을 조회해
    살아있는 첫 모델을 쓴다. 404(모델 종료)면 다음 모델로 자동 전환.
    현재 기본: Groq openai/gpt-oss-120b → Gemini gemini-3.8-flash
              검색은 무료 티어에서 되는 gemini-2.5-flash-lite 우선.
  - 새 모델은 '생각하는 모델'이라 생각 토큰도 출력 한도에서 깎인다.
    생각량을 low로 고정하고 출력 한도를 넉넉히(2048+) 줘서 빈 답·잘린 답을 막는다.
  - 호출 결과를 AI_STATUS와 observability 헬스에 기록 → 전부 실패하면
    리포트에 안내, 3일 연속 실패하면 텔레그램 경고.

[필요 환경변수]
  GROQ_API_KEY    — 1순위 (https://console.groq.com, 무료)
  GEMINI_API_KEY  — 폴백 + 구글 검색 (https://aistudio.google.com)
  (선택) AI_GROQ_MODELS / AI_GEMINI_MODELS / AI_SEARCH_MODELS — 쉼표로 선호 모델 덮어쓰기
"""

import os
import re
import json
import time
import requests
from dotenv import load_dotenv


_GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_GROQ_API_URL   = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"

# ════════════════════════════════════════════════════════════════
# [v5.28] 모델 선호 목록 + 자동 선택
# ════════════════════════════════════════════════════════════════
# [중학생 설명]
# AI 회사들은 몇 달마다 옛 모델을 꺼버린다. 예전엔 모델 이름을 코드에
# 한 개만 적어둬서, 그 모델이 꺼지면 AI 기능이 몇 달씩 조용히 죽어 있었다
# (실제로 llama-3.3-70b는 2026-08-16 종료, gemini-2.5-flash도 퇴역 단계).
# 이제는 '좋아하는 순서대로' 여러 개를 적어두고, 실행할 때마다 회사에
# "지금 쓸 수 있는 모델 목록"을 물어봐서 살아있는 것 중 첫 번째를 쓴다.
# 목록을 바꾸고 싶으면 GitHub Secrets/환경변수로 덮어쓸 수 있다:
#   AI_GROQ_MODELS="모델1,모델2"  AI_GEMINI_MODELS="..."  AI_SEARCH_MODELS="..."
_GROQ_PREFS_DEFAULT = [
    "openai/gpt-oss-120b",      # Groq 공식 권장 대체 (무료: 1,000회/일)
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
]
_GEMINI_TEXT_PREFS_DEFAULT = [  # 문장 생성용 (무료 티어 최신 Flash 순)
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]
_GEMINI_SEARCH_PREFS_DEFAULT = [  # 구글 검색 연동용
    # 무료 티어에서 검색 연동이 되는 건 2.5 계열뿐 (3.x 검색은 유료 전용).
    # 유료 키라면 아래 3.x가 이어서 시도된다.
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]

# 하위 호환용 별칭 (다른 파일이 이름을 참조할 수 있음)
_GEMINI_MODEL = _GEMINI_TEXT_PREFS_DEFAULT[0]
_MODEL        = _GEMINI_MODEL
_GROQ_MODEL   = _GROQ_PREFS_DEFAULT[0]

# 배치 최대 크기
BATCH_SIZE = 10

# Gemini 재시도 설정 (429·503 일시 오류용)
MAX_RETRIES = 1
BASE_DELAY  = 1

# 생각(reasoning) 토큰까지 포함한 출력 한도의 최소값.
# 새 모델은 생각 토큰도 출력 한도에서 깎이므로, 예전처럼 300으로 두면
# 생각만 하다 빈 답·잘린 답이 나온다(리포트 뉴스가 문장 중간에 끊기던 원인).
_MIN_OUTPUT_TOKENS = 2048


def _prefs(env_key: str, default: list) -> list:
    """환경변수(쉼표 구분)가 있으면 그 순서, 없으면 기본 선호 목록."""
    v = os.getenv(env_key, "").strip()
    return [m.strip() for m in v.split(",") if m.strip()] if v else list(default)


# ── 실행 중 AI 상태 (헬스 체크·리포트 안내용) ─────────────────
# provider별 성공/실패 횟수, 마지막 오류, 실제로 쓴 모델
AI_STATUS: dict = {
    p: {"ok": 0, "fail": 0, "last_err": "", "model": None}
    for p in ("groq", "gemini", "search")
}
_DEAD_MODELS: set = set()          # 이번 실행에서 404 등으로 죽은 것으로 확인된 모델
_AVAILABLE: dict = {}              # provider → 사용 가능 모델 id 집합 (None=조회 실패)
_ANNOUNCED = False                 # 선택된 모델을 로그에 1회만 출력


def _record(provider: str, ok: bool, model: str = "", err: str = ""):
    """AI 호출 결과를 상태표와 observability 헬스에 기록한다."""
    s = AI_STATUS[provider]
    if ok:
        s["ok"] += 1
        s["model"] = model
    else:
        s["fail"] += 1
        if err:
            s["last_err"] = f"{model}: {err}"[:120]
    try:
        from observability import health
        name = {"groq": "AI-Groq", "gemini": "AI-Gemini", "search": "AI-검색"}[provider]
        health.record(name, ok=ok, detail="" if ok else f"{model} {err}"[:80])
    except Exception:
        pass


def _list_available(provider: str) -> set | None:
    """
    회사 API에 '지금 쓸 수 있는 모델 목록'을 물어본다. (실행당 1회, 캐시)
    실패하면 None → 선호 목록을 그대로 순서대로 시도한다.
    """
    if provider in _AVAILABLE:
        return _AVAILABLE[provider]
    ids = None
    try:
        if provider == "groq":
            key = os.getenv("GROQ_API_KEY", "")
            if key:
                r = requests.get(_GROQ_MODELS_URL, timeout=10,
                                 headers={"Authorization": f"Bearer {key}"})
                if r.status_code == 200:
                    ids = {m.get("id") for m in r.json().get("data", []) if m.get("id")}
        else:
            key = os.getenv("GEMINI_API_KEY", "")
            if key:
                ids, token = set(), ""
                for _ in range(5):   # 페이지 넘김 (최대 5페이지)
                    params = {"pageSize": 1000}
                    if token:
                        params["pageToken"] = token
                    r = requests.get(_GEMINI_API_URL, params=params, timeout=10,
                                     headers={"x-goog-api-key": key})
                    if r.status_code != 200:
                        ids = None
                        break
                    j = r.json()
                    for m in j.get("models", []):
                        if "generateContent" in (m.get("supportedGenerationMethods") or []):
                            ids.add(m.get("name", "").replace("models/", ""))
                    token = j.get("nextPageToken", "")
                    if not token:
                        break
    except Exception:
        ids = None
    _AVAILABLE[provider] = ids if ids else None
    return _AVAILABLE[provider]


def _candidates(provider: str, prefs: list) -> list:
    """선호 목록 중 '살아있는' 모델만 순서대로. 목록 조회 실패 시 선호 목록 그대로."""
    avail = _list_available("groq" if provider == "groq" else "gemini")
    out = [m for m in prefs if m not in _DEAD_MODELS and (avail is None or m in avail)]
    if not out and avail is not None:
        # 선호 모델이 하나도 목록에 없으면(이름 변경 등) 경고 후 선호 목록 그대로 시도
        print(f"  ⚠️ [{provider}] 선호 모델이 사용 가능 목록에 없음 — 선호 목록으로 시도")
        out = [m for m in prefs if m not in _DEAD_MODELS]
    return out


def announce_models():
    """이번 실행에서 실제로 쓸 모델을 로그에 1회 출력 (운영자가 바로 확인)."""
    global _ANNOUNCED
    if _ANNOUNCED:
        return
    _ANNOUNCED = True
    g = _candidates("groq", _prefs("AI_GROQ_MODELS", _GROQ_PREFS_DEFAULT)) if os.getenv("GROQ_API_KEY") else []
    t = _candidates("gemini", _prefs("AI_GEMINI_MODELS", _GEMINI_TEXT_PREFS_DEFAULT)) if os.getenv("GEMINI_API_KEY") else []
    s = _candidates("search", _prefs("AI_SEARCH_MODELS", _GEMINI_SEARCH_PREFS_DEFAULT)) if os.getenv("GEMINI_API_KEY") else []
    print(f"  🤖 AI 모델 선택: Groq={g[0] if g else '없음'} | "
          f"Gemini={t[0] if t else '없음'} | "
          f"검색=Gemini({', '.join(s[:2]) if s else '없음'}) → Groq 브라우저 검색 → RSS 대체")


def _is_model_gone(status: int, body: str) -> bool:
    """모델이 종료·미존재라서 실패한 건지 (→ 다음 모델로 넘어가야 함)."""
    b = (body or "").lower()
    return status == 404 or "model_not_found" in b or "decommissioned" in b \
        or "not found" in b or "is not supported" in b or "deprecated" in b


# ─────────────────────────────────────────
# Groq API (1순위)
# ─────────────────────────────────────────

def _call_groq(prompt: str, max_tokens: int = 500) -> str:
    """
    Groq API로 텍스트를 생성한다. (1순위)

    [중학생 설명]
    Groq는 무료 AI API다(gpt-oss-120b 기준 분당 30회·하루 1,000회).
    새 모델은 '생각하는 모델'이라, 생각을 짧게(low) 하라고 지시하고
    출력 한도를 넉넉히 줘야 빈 답이 안 나온다.
    """
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        return ""
    announce_models()

    for model in _candidates("groq", _prefs("AI_GROQ_MODELS", _GROQ_PREFS_DEFAULT)):
        body = {
            "model":       model,
            "messages":    [{"role": "user", "content": prompt}],
            # Groq 무료 한도는 분당 8천 토큰(요청한 출력 한도도 계산될 수 있음) →
            # 생각량 low 전제로 Gemini보다 작게 잡는다 (최소 1024)
            "max_completion_tokens": max(1024, max_tokens * 2),
            "temperature": 0.3,
        }
        if model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
            body["include_reasoning"] = False
        elif model.startswith("qwen/"):
            body["reasoning_effort"] = "none"
        for attempt in range(2):
            try:
                resp = requests.post(
                    _GROQ_API_URL, json=body, timeout=30,
                    headers={"Authorization": f"Bearer {api_key}",
                             "Content-Type": "application/json"},
                )
            except Exception as e:
                _record("groq", False, model, type(e).__name__)
                return ""
            if resp.status_code == 200:
                try:
                    text = resp.json()["choices"][0]["message"].get("content") or ""
                except Exception:
                    text = ""
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                if text:
                    _record("groq", True, model)
                    return text
                _record("groq", False, model, "빈 응답")
                break
            err = resp.text[:200]
            if resp.status_code == 400 and attempt == 0 and \
                    ("reasoning" in err.lower() or "include_reasoning" in err.lower()):
                # 생각량 파라미터를 지원하지 않는 모델 → 빼고 한 번 더
                body.pop("reasoning_effort", None)
                body.pop("include_reasoning", None)
                continue
            if _is_model_gone(resp.status_code, err):
                _DEAD_MODELS.add(model)
                _record("groq", False, model, f"HTTP {resp.status_code} 모델 종료/없음")
                break                  # 다음 모델로
            _record("groq", False, model, f"HTTP {resp.status_code}")
            return ""                  # 429(한도)·5xx → Gemini 폴백에 맡김
    return ""


# ─────────────────────────────────────────
# Gemini API (2순위 + 구글 검색)
# ─────────────────────────────────────────

def _gemini_generate(model: str, user_content: str, system_prompt: str = "",
                     max_tokens: int = 300, search: bool = False):
    """
    Gemini 한 모델에 1회 요청. 반환: (status, 텍스트, candidate dict, 오류문자열)

    생각량: Gemini 3.x는 thinkingLevel=low, 2.5는 thinkingBudget=0.
    지원하지 않는다고 400이 오면 생각 설정을 빼고 다시 시도한다.
    """
    api_key = os.getenv("GEMINI_API_KEY", "")
    gen = {"maxOutputTokens": max(_MIN_OUTPUT_TOKENS, max_tokens * 4)}
    if model.startswith("gemini-3") or model.startswith("gemini-4"):
        gen["thinkingConfig"] = {"thinkingLevel": "low"}
    elif model.startswith("gemini-2.5"):
        gen["thinkingConfig"] = {"thinkingBudget": 0}
    payload = {"contents": [{"role": "user", "parts": [{"text": user_content}]}],
               "generationConfig": gen}
    if system_prompt:
        payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
    if search:
        payload["tools"] = [{"google_search": {}}]
    url = f"{_GEMINI_API_URL}/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "content-type": "application/json"}

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=40)
        except Exception as e:
            return 0, "", {}, type(e).__name__
        if resp.status_code == 400 and "thinking" in resp.text.lower() and "thinkingConfig" in gen:
            gen.pop("thinkingConfig", None)       # 생각 설정 미지원 모델 → 빼고 재시도
            continue
        if resp.status_code in (429, 503) and attempt < MAX_RETRIES \
                and not _is_free_tier_block(resp.status_code, resp.text):
            # 일시적 한도·과부하만 잠깐 기다렸다 재시도 ('무료 키 미지원'은 기다려도 소용없음)
            time.sleep(BASE_DELAY * (2 ** attempt))
            continue
        if resp.status_code != 200:
            return resp.status_code, "", {}, resp.text[:200]
        try:
            cand = (resp.json().get("candidates") or [{}])[0]
        except Exception:
            return 200, "", {}, "JSON 파싱 실패"
        parts = (cand.get("content") or {}).get("parts") or []
        # thought=True 파트(생각 과정)는 버리고 실제 답만
        text = " ".join(p.get("text", "") for p in parts
                        if isinstance(p.get("text"), str) and not p.get("thought")).strip()
        if not text:
            return 200, "", cand, f"빈 응답(finish={cand.get('finishReason')})"
        return 200, text, cand, ""
    return 0, "", {}, "재시도 초과"


def _call_gemini_direct(system_prompt: str, user_content: str, max_output_tokens: int = 300) -> str:
    """Gemini 문장 생성 (선호 목록 순서로 살아있는 모델 시도)."""
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        return ""
    announce_models()
    for model in _candidates("gemini", _prefs("AI_GEMINI_MODELS", _GEMINI_TEXT_PREFS_DEFAULT)):
        status, text, _, err = _gemini_generate(model, user_content, system_prompt,
                                                max_output_tokens)
        if text:
            _record("gemini", True, model)
            return text
        if _is_model_gone(status, err):
            _DEAD_MODELS.add(model)
            _record("gemini", False, model, f"HTTP {status} 모델 종료/없음")
            continue
        _record("gemini", False, model, f"HTTP {status} {err[:60]}")
        if status in (429, 403):
            return ""          # 한도·권한 문제는 다른 모델도 같은 결과일 가능성 큼
        # 빈 응답 등은 다음 모델 시도
    return ""


# 이번 실행에서 '무료 키로는 검색 미지원'으로 판정된 경로 → 다시 시도하지 않음
_SEARCH_UNSUPPORTED: dict = {}     # {"gemini": 이유, "groq": 이유}


def _is_free_tier_block(status: int, body: str) -> bool:
    """
    '한도를 다 썼다'가 아니라 '무료 키에는 이 기능이 아예 없다'는 거절인지.

    [중학생 설명]
    Gemini 3.x의 구글 검색은 무료 키에서 한도가 0으로 잡혀 있어서 429가 온다.
    이건 고장이 아니라 '요금제상 안 되는 기능'이다. 이런 걸 실패로 세면
    매일 '3일 연속 실패' 경고가 울리므로 따로 '미지원'으로 분류한다.
    """
    b = (body or "").lower()
    if status == 429 and ("limit: 0" in b or "limit:0" in b or "free_tier" in b
                          or "free tier" in b):
        return True
    return status in (400, 403) and any(k in b for k in (
        "billing", "not available", "not supported for", "paid", "plan does not",
        "upgrade", "tool", "browser_search"))


def _note_unsupported(provider: str, model: str, status: int):
    AI_STATUS["search"].setdefault("미지원", [])
    AI_STATUS["search"]["미지원"].append(f"{provider}:{model} HTTP {status}")


def _gemini_search(prompt: str, max_tokens: int):
    """Gemini 구글 검색 연동. 반환 (텍스트, 출처) 또는 ("", [])."""
    if not os.getenv("GEMINI_API_KEY") or "gemini" in _SEARCH_UNSUPPORTED:
        return "", []
    미지원만 = True
    for model in _candidates("search", _prefs("AI_SEARCH_MODELS", _GEMINI_SEARCH_PREFS_DEFAULT)):
        status, text, cand, err = _gemini_generate(model, prompt, "", max_tokens, search=True)
        if text:
            chunks = (cand.get("groundingMetadata") or {}).get("groundingChunks") or []
            src = [(c["web"].get("title", ""), c["web"].get("uri", ""))
                   for c in chunks if c.get("web")]
            _record("search", True, f"gemini:{model}")
            return text, src
        if _is_model_gone(status, err):
            _DEAD_MODELS.add(model)
            _note_unsupported("gemini", model, status)
            continue
        if _is_free_tier_block(status, err):
            _note_unsupported("gemini", model, status)       # 고장 아님 → 실패로 안 셈
            continue
        미지원만 = False
        _record("search", False, f"gemini:{model}", f"HTTP {status} {err[:60]}")
    if 미지원만:
        _SEARCH_UNSUPPORTED["gemini"] = "무료 키 검색 미지원(또는 모델 종료)"
        print("  ℹ️ Gemini 구글 검색: 무료 키로는 미지원 → Groq 브라우저 검색 시도")
    return "", []


def _groq_browser_search(prompt: str, max_tokens: int):
    """
    Groq gpt-oss 내장 '브라우저 검색'. 반환 (텍스트, 출처) 또는 ("", []).
    (무료 키에서 되는지는 요금제에 따라 다름 → 거절되면 미지원으로 분류)
    """
    key = os.getenv("GROQ_API_KEY", "")
    if not key or "groq" in _SEARCH_UNSUPPORTED:
        return "", []
    avail = _list_available("groq")
    models = [m for m in ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
              if m not in _DEAD_MODELS and (avail is None or m in avail)]
    미지원만 = True
    for model in models:
        body = {"model": model,
                "messages": [{"role": "user", "content": prompt}],
                "tools": [{"type": "browser_search"}], "tool_choice": "required",
                "reasoning_effort": "low",
                "max_completion_tokens": max(2048, max_tokens * 3),
                "temperature": 0.3}
        try:
            r = requests.post(_GROQ_API_URL, json=body, timeout=60,
                              headers={"Authorization": f"Bearer {key}",
                                       "Content-Type": "application/json"})
        except Exception as e:
            미지원만 = False
            _record("search", False, f"groq:{model}", type(e).__name__)
            continue
        if r.status_code == 200:
            try:
                msg = r.json()["choices"][0]["message"]
            except Exception:
                msg = {}
            text = re.sub(r"<think>.*?</think>", "", msg.get("content") or "", flags=re.S).strip()
            src = []
            for t in msg.get("executed_tools") or []:
                for res in ((t.get("search_results") or {}).get("results") or []):
                    if res.get("url"):
                        src.append((res.get("title", ""), res["url"]))
            if text:
                _record("search", True, f"groq:{model}")
                return text, src
            미지원만 = False
            _record("search", False, f"groq:{model}", "빈 응답")
            continue
        if _is_model_gone(r.status_code, r.text) or _is_free_tier_block(r.status_code, r.text):
            _note_unsupported("groq", model, r.status_code)
            continue
        미지원만 = False
        _record("search", False, f"groq:{model}", f"HTTP {r.status_code} {r.text[:60]}")
        break                   # 429(분당 한도) 등 → 20b도 같은 한도라 중단
    if 미지원만 and models:
        _SEARCH_UNSUPPORTED["groq"] = "무료 키 브라우저 검색 미지원"
        print("  ℹ️ Groq 브라우저 검색: 무료 키로는 미지원 → RSS 헤드라인 + AI 정리로 대체")
    return "", []


def call_gemini_search(prompt: str, max_tokens: int = 600) -> tuple[str, list]:
    """
    실시간 웹 검색 + 요약. (이름은 하위 호환용 — v5.29부터 여러 회사를 순서대로 시도)

      1) Gemini 구글 검색 연동
      2) Groq gpt-oss 내장 브라우저 검색
      3) 둘 다 안 되면 ("", []) → 호출한 쪽이 RSS 실제 헤드라인 + AI 정리로 대체

    반환: (답변 텍스트, [(출처 제목, URL), ...])

    [중학생 설명]
    검색은 무료 요금제에서 막히는 경우가 많다. 그래서 되는 곳을 차례로 두드리고,
    '요금제상 안 되는 것'은 고장으로 치지 않는다(괜한 경고 방지).
    어디에서도 검색이 안 되면 진짜 기사 제목을 모아 AI가 정리하는 길로 간다.
    """
    load_dotenv()
    announce_models()
    for fn in (_gemini_search, _groq_browser_search):
        text, src = fn(prompt, max_tokens)
        if text:
            return text, src
    return "", []


def search_status() -> str:
    """검색 상태 한 줄 (check_keys·로그용)."""
    s = AI_STATUS["search"]
    if s["ok"]:
        return f"작동 — {s['model']}"
    if _SEARCH_UNSUPPORTED and not s["fail"]:
        return "무료 키로는 미지원 (" + ", ".join(
            f"{k}: {v}" for k, v in _SEARCH_UNSUPPORTED.items()) + ")"
    return f"실패 — {s['last_err'] or '원인 미상'}"


def _call_ai(system_prompt: str, user_content: str, max_tokens: int = 300) -> str:
    """
    AI API 통합 진입점. Groq 1순위 → Gemini 폴백.
    두 회사 모두 모델 자동 선택 + 생각량 제어가 적용된다.
    """
    full_prompt = system_prompt + "\n\n" + user_content
    result = _call_groq(full_prompt, max_tokens=max_tokens)
    if result:
        return result
    return _call_gemini_direct(system_prompt, user_content, max_output_tokens=max_tokens)


def get_ai_status_line() -> str:
    """
    이번 실행에서 AI가 전부 실패했으면 리포트에 넣을 안내 1줄. 정상이면 빈 문자열.

    [중학생 설명]
    예전엔 AI가 실패하면 해당 줄이 그냥 사라져서 '원래 없는 건지, 고장인지'
    알 수 없었다. 이제는 전부 실패한 날 그 사실과 이유를 리포트에 적는다.
    """
    g, m = AI_STATUS["groq"], AI_STATUS["gemini"]
    tried = g["ok"] + g["fail"] + m["ok"] + m["fail"]
    if tried == 0 or g["ok"] + m["ok"] > 0:
        return ""
    이유 = " / ".join(x for x in (g["last_err"], m["last_err"]) if x) or "원인 미상"
    return (f"⚠️ *AI 해설 생략* — 이번 실행에서 AI 호출이 모두 실패했습니다.\n"
            f"   ({이유[:150]})\n"
            f"   신호·점수 계산은 AI와 무관하게 정상 동작합니다.\n")


# 번역 결과 캐시: 같은 문장은 API 재호출 없이 재사용
_TRANSLATION_CACHE: dict[str, str] = {}


def _call_gemini(system_prompt: str, user_content: str, max_output_tokens: int = 300) -> str:
    """
    AI API 호출 래퍼 (하위 호환용).
    내부적으로 _call_ai(Groq 1순위 → Gemini 폴백)를 사용한다.

    [v4 변경]
    기존: Gemini 직접 호출 → 429 재시도 낭비 → Groq 폴백
    변경: _call_ai()를 통해 Groq를 먼저 시도 → 속도 향상
    외부에서 _call_gemini()를 호출하는 코드는 수정 없이 그대로 동작한다.
    """
    return _call_ai(system_prompt, user_content, max_tokens=max_output_tokens)


# ─────────────────────────────────────────
# AI 시장 코멘트 생성
# ─────────────────────────────────────────


# ─────────────────────────────────────────
# 시장 주요 뉴스 브리핑 (알림 최상단 표시)
# ─────────────────────────────────────────

def _is_foreign(text: str) -> bool:
    """한국어로 옮겨야 할 글인지. 회사 이름 정도(Nvidia 등)가 섞인 한국어는 괜찮다."""
    영문 = len(re.findall(r"[A-Za-z]", text))
    한글 = len(re.findall(r"[가-힣]", text))
    return 영문 >= 4 and 영문 > 한글 * 2


def _cut(text, n: int) -> str:
    """n글자가 넘으면 단어 중간이 아니라 띄어쓰기에서 자르고 …를 붙인다."""
    text = " ".join(re.sub(r"[*`]", "", str(text or "")).split())   # 굵게 표시 기호와 섞이지 않게
    if len(text) <= n:
        return text
    앞 = text[:n]
    if " " in 앞[n // 2:]:
        앞 = 앞[:앞.rfind(" ")]
    return 앞.rstrip(" ,·") + "…"


def _koreanize_briefing(items: list) -> list:
    """
    영어로 온 브리핑을 한국어로 옮긴다. 이미 한국어면 그대로, 번역에 실패하면 빈 리스트. (v5.33.2)

    [중학생 설명]
    AI에게 "한국어로 써"라고 해도 영어 기사를 읽으면 영어로 답할 때가 있다.
    그래서 답을 받은 뒤에 한 번 더 확인한다. 번역하면서 숫자가 달라지면 버린다.
    """
    items = [x for x in items if isinstance(x, dict) and str(x.get("title") or "").strip()][:3]
    칸들 = ("title", "stocks", "summary")
    if not any(_is_foreign(str(x.get(k) or "")) for x in items for k in ("title", "summary")):
        return items
    원문 = [{k: str(x.get(k) or "") for k in 칸들} for x in items]
    번역 = _parse_json_any(_call_ai(
        "너는 금융 뉴스 번역가다. 뜻과 숫자를 바꾸지 말고 자연스러운 한국어로 옮긴다.",
        "아래 JSON 배열의 값을 모두 한국어로 옮겨라. 숫자·부호·개수·순서는 그대로 두고, "
        "title은 25자 이내, summary는 50자 이내의 완성된 문장으로 써라. "
        "같은 모양의 JSON 배열로만 답해:\n" + json.dumps(원문, ensure_ascii=False),
        max_tokens=700))
    if len(번역) != len(items):
        return []
    결과 = []
    for 원, 새, x in zip(원문, 번역, items):
        if not isinstance(새, dict):
            return []
        새글 = {k: str(새.get(k) or "") for k in 칸들}
        if not 새글["title"] or _is_foreign(새글["title"]) or _is_foreign(새글["summary"]) \
                or not _numbers(" ".join(새글.values())) <= _numbers(" ".join(원.values())):
            return []
        결과.append({**x, **새글})
    return 결과


def _numbers(text: str) -> set:
    """글에 나온 숫자 모음. 1,327과 1327은 같은 숫자로 본다."""
    return set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d)", "", text)))


_감성_아이콘 = {"호재": "🟢", "악재": "🔴", "중립": "⚪"}


def _pick_issues(heads: list, 시장: str, 오늘: str) -> list:
    """AI에게 기사 '번호'를 고르게 한다. 번호가 없거나 틀린 이슈는 버린다."""
    목록 = "\n".join(f"{i}. [{h.get('date', '')}] {h['title']} ({h.get('publisher', '')})"
                     for i, h in enumerate(heads, 1))
    raw = _call_ai(
        "너는 증권사 시황 애널리스트다. 주어진 기사 제목에 적힌 사실만 쓴다. "
        "제목에 없는 원인·전망·수치·종목을 덧붙이지 마라.",
        f"오늘({오늘}) {시장} 관련 기사 제목들:\n{목록}\n\n"
        "같은 사건은 하나로 묶고, 시장 영향이 크고 여러 언론사가 다룬 순서로 이슈 3개를 골라라. "
        "모든 글은 한국어로 쓰고, 숫자는 제목에 있는 그대로 옮기고 단위를 바꾸지 마라. "
        "아래 JSON 배열로만 답해. ids는 근거가 된 기사 번호다(같은 사건만, 최대 3개). "
        '[{"ids":[1,4],"title":"이슈 제목(25자 이내)","sentiment":"호재|악재|중립",'
        '"summary":"한 문장 요약(50자 이내)"}]',
        max_tokens=600)
    이슈, 쓴번호 = [], set()
    for x in _parse_json_any(raw):
        if not isinstance(x, dict) or not isinstance(x.get("ids"), list):
            continue
        ids = [i for i in x["ids"] if type(i) is int and 1 <= i <= len(heads) and i not in 쓴번호][:3]
        if not ids or not str(x.get("title") or "").strip():
            continue
        쓴번호.update(ids)
        이슈.append({"근거": [heads[i - 1] for i in ids], "title": str(x["title"]).strip(),
                     "summary": str(x.get("summary") or "").strip(),
                     "sentiment": x.get("sentiment") if x.get("sentiment") in _감성_아이콘 else "중립"})
    return 이슈[:3]


def _verify_issues(이슈: list) -> list:
    """
    AI가 쓴 글을 근거 기사 제목과 대조해 True/False 목록을 돌려준다. (v5.34)

    [중학생 설명]
    시험 답안을 두 번 채점하는 것과 같다.
      1차(코드): 영어가 남았거나, 기사에 없는 숫자가 있으면 탈락
      2차(AI): 따로 부른 AI가 오르내림이 뒤집혔거나 없는 말을 보탰는지 검사
    2차 답을 못 받으면 확인이 안 된 것이므로 모두 탈락으로 친다.
    """
    합격 = []
    for x in 이슈:
        글 = f"{x['title']} {x['summary']}"
        근거 = " ".join(h["title"] for h in x["근거"])
        합격.append(not _is_foreign(x["title"]) and not _is_foreign(x["summary"])
                    and _numbers(글) <= _numbers(근거))
    if not any(합격):
        return 합격
    문제지 = "\n\n".join(
        f"[{i}]\n기사 제목: " + " / ".join(h["title"] for h in x["근거"])
        + f"\n요약: {x['title']} — {x['summary']} ({x['sentiment']})"
        for i, x in enumerate(이슈, 1))
    답 = _parse_json_any(_call_ai(
        "너는 깐깐한 사실 확인 담당자다. 조금이라도 의심스러우면 false로 답한다.",
        "각 요약이 기사 제목만으로 뒷받침되는지 검사해라. 다음 중 하나라도 있으면 false: "
        "오름·내림이 반대다 / 제목에 없는 원인·전망·회사·나라가 있다 / 추측을 사실처럼 썼다 / "
        "서로 다른 사건을 하나로 섞었다 / 호재·악재가 제목 내용과 반대다.\n\n"
        + 문제지 + '\n\nJSON 배열로만 답해: [{"id":1,"ok":true}]',
        max_tokens=300))
    통과 = {d.get("id") for d in 답 if isinstance(d, dict) and d.get("ok") is True}
    return [ok and i in 통과 for i, ok in enumerate(합격, 1)]


def _headline_only(h: dict) -> dict | None:
    """요약을 못 믿을 때 기사 제목만 보여준다. 영어 제목은 번역하되 숫자가 달라지면 버린다."""
    제목 = h["title"]
    if _is_foreign(제목):
        번역 = translate_to_korean_one_line(제목)
        if not 번역 or _is_foreign(번역) or not _numbers(번역) <= _numbers(제목):
            return None
        제목 = 번역
    return {"근거": [h], "title": 제목, "summary": "", "sentiment": None}


def _source_line(근거: list) -> str:
    """'출처: 연합뉴스 01/04 08:50 외 1곳 · 원문' 한 줄."""
    h = 근거[0]
    다른곳 = len({x.get("publisher") for x in 근거} - {h.get("publisher")})
    글 = " ".join(x for x in ("출처:", h.get("publisher") or "구글 뉴스", h.get("date", "")) if x)
    if 다른곳:
        글 += f" 외 {다른곳}곳"
    if str(h.get("link", "")).startswith("https://"):
        글 += f" · [원문]({h['link']})"
    return 글


def _format_issues(이슈: list) -> str:
    """확인을 마친 이슈 → 리포트 글."""
    if not 이슈:
        return ""
    줄 = ["📰 *시장 주요 이슈* (기사 제목과 대조)"]
    for n, x in enumerate(이슈, 1):
        if x["sentiment"] is None:
            줄.append(f"  {n}. ⚪ {_cut(x['title'], 80)} [제목만]")
        else:
            줄.append(f"  {n}. {_감성_아이콘[x['sentiment']]} *{_cut(x['title'], 40)}* [{x['sentiment']}]")
        if x["summary"]:
            줄.append(f"     {_cut(x['summary'], 90)}")
        줄.append(f"     {_source_line(x['근거'])}")
    return "\n".join(줄) + "\n"


def _search_briefing(시장: str, 오늘: str) -> str:
    """
    기사 목록을 못 받았을 때만 쓰는 예비 방법: AI가 직접 검색.
    무엇을 읽었는지 대조할 수 없으므로 숫자가 든 이슈는 버리고, 확인 안 됨을 표시한다.
    """
    text, _src = call_gemini_search(
        f"{오늘} 기준 {시장}에서 투자자가 알아야 할 가장 중요한 이슈 3가지를 실제 최근 기사로 찾아라. "
        "모든 값은 한국어로, 숫자 없이 써라. 아래 JSON 배열로만 답해. "
        '[{"title":"이슈 제목(25자 이내)","summary":"한 문장 요약(50자 이내)"}]', max_tokens=700)
    줄 = []
    for x in _koreanize_briefing(_parse_json_any(text)):
        제목, 요약 = str(x["title"]), str(x.get("summary") or "")
        if re.search(r"\d\s*(?:%|％|퍼센트|포인트|원|달러)", f"{제목} {요약}"):
            continue
        줄.append(f"  {len(줄) + 1}. ⚪ *{_cut(제목, 40)}*")
        if 요약:
            줄.append(f"     {_cut(요약, 90)}")
    if not 줄:
        return ""
    return "📰 *시장 주요 이슈* (⚠️ AI 검색 · 기사와 대조 못 함)\n" + "\n".join(줄) + "\n"


def get_market_news_briefing(market_time: str = "KST") -> str:
    """
    오늘 시장의 핵심 이슈 3가지를 리포트 최상단 브리핑으로 만든다. (v5.34 재설계)

    [중학생 설명]
    예전엔 AI가 혼자 검색하고 읽고 요약해서, 잘못 읽어도 확인할 방법이 없었다.
    이제는 봇이 진짜 기사 제목을 먼저 모으고, AI는 그중 번호를 고르고 요약만 한다.
    그 요약을 기사 제목과 대조해서, 통과 못 하면 요약 대신 기사 제목을 그대로 보여준다.
    지수 등락률은 AI가 쓰지 않는다. 주가 자료로 직접 계산한다(index_move_line).

    반환값: 브리핑 문자열 (실패 시 빈 문자열)
    """
    import datetime
    from zoneinfo import ZoneInfo
    now = datetime.datetime.now(ZoneInfo("Asia/Seoul"))
    오늘, 밤 = f"{now:%Y-%m-%d}", now.hour >= 22 or now.hour < 6
    시장 = "미국 주식시장" if 밤 else "한국 주식시장"
    try:
        from data_loader import get_market_headlines
        heads = get_market_headlines("코스피 OR 코스닥 OR 증시", "ko", 12)
        if 밤 or now.hour >= 16:
            heads = heads + get_market_headlines("stock market OR Nasdaq OR S&P 500", "en", 8)
    except Exception:
        heads = []
    if len(heads) < 3:
        return _search_briefing(시장, 오늘)

    이슈 = _pick_issues(heads, 시장, 오늘)
    합격 = _verify_issues(이슈)
    print(f"  📰 시장 이슈: {len(이슈)}건 중 {sum(합격)}건 대조 통과 (기사 {len(heads)}건)")
    결과 = [x if ok else _headline_only(x["근거"][0]) for x, ok in zip(이슈, 합격)]
    if not 이슈:                       # AI가 답을 못 했으면 최신 한국어 기사 제목 3개
        결과 = [_headline_only(h) for h in heads if not _is_foreign(h["title"])][:3]
    return _format_issues([x for x in 결과 if x])


def get_ai_market_commentary(
    하락_레짐: bool,
    크립토_하락_레짐: bool,
    경고_목록: list,
    신호_종목_요약: list,
) -> str:
    """
    시장 레짐 상태와 신호 종목 목록을 바탕으로
    실용적인 한국어 시장 코멘트를 생성한다.

    [중학생 설명]
    "지금 시장 상황이 이러이러하고, 이런 종목들이 신호가 떴어"
    라고 AI에게 알려주면, AI가 2~3줄로 요약 코멘트를 만들어준다.

    반환값: 2~3줄 문자열 (실패 시 빈 문자열)
    """
    if not 신호_종목_요약 and not 하락_레짐:
        return ""   # 신호도 없고 하락장도 아니면 AI 호출 생략

    system = (
        "당신은 퀀트 헤지펀드의 수석 애널리스트입니다. "
        "한국어로 간결하고 실용적인 시장 코멘트를 2~3줄로 작성합니다. "
        "투자 권유가 아닌 데이터 기반 관찰 의견만 제시합니다. "
        "이모지는 사용하지 않습니다."
    )

    regime_desc = []
    if 하락_레짐:
        regime_desc.append(f"대세 하락장 ({', '.join(경고_목록)})")
    if 크립토_하락_레짐:
        regime_desc.append("크립토 하락 레짐")
    if not regime_desc:
        regime_desc.append("중립")

    종목_desc = ""
    if 신호_종목_요약:
        items = [f"{s['name']}(점수:{s['점수']}, RSI:{s['rsi']:.1f})" for s in 신호_종목_요약[:5]]
        종목_desc = f"매수 신호 종목: {', '.join(items)}"

    user_msg = (
        f"현재 시장 레짐: {', '.join(regime_desc)}\n"
        f"{종목_desc}\n\n"
        "위 데이터를 바탕으로 오늘 시장의 핵심 관찰 포인트를 2~3줄로 요약해 주세요."
    )

    result = _call_gemini(system, user_msg, max_output_tokens=250)
    if result:
        return f"\n*AI 시장 해석*\n{result}\n"
    return ""


# ─────────────────────────────────────────
# 번역 (단건)
# ─────────────────────────────────────────

def translate_to_korean_one_line(text: str) -> str:
    """
    영어(또는 비한국어) 문장을 한국어 한 줄로 짧게 번역한다.
    API 키가 없으면 빈 문자열 반환(=번역 생략)
    """
    if not text or not isinstance(text, str):
        return ""

    key = text.strip()
    if not key:
        return ""
    if key in _TRANSLATION_CACHE:
        return _TRANSLATION_CACHE[key]

    system = (
        "당신은 금융 뉴스 번역가입니다. "
        "입력 문장을 한국어로 자연스럽게 번역하되, 1줄(짧게)로 요약 번역합니다. "
        "불필요한 수식어는 줄이고 핵심만 남깁니다. "
        "이모지는 사용하지 않습니다."
    )
    user_msg = f"영문 뉴스 요약:\n{text}\n\n한국어 한 줄 번역:"
    result = _call_gemini(system, user_msg, max_output_tokens=120)
    _TRANSLATION_CACHE[key] = result   # 빈 문자열도 캐시해서 폭주 방지
    return result


# ─────────────────────────────────────────
# 번역 배치 (10개씩 끊어서 처리)
# ─────────────────────────────────────────

def translate_to_korean_one_line_batch(texts: list[str]) -> list[str]:
    """
    여러 문장을 10개씩 나눠서 Gemini에게 한국어 번역을 요청한다.

    [중학생 설명]
    예전엔 100개 문장을 한꺼번에 보냈다가 "너무 많다"며 거절당했다.
    이제는 10개씩 끊어서 보내고, 중간에 짧게 쉬어가면서(0.5초 대기)
    서버에 과부하가 걸리지 않게 한다.
    마치 편의점에서 한 번에 100개 계산하지 않고 10개씩 나눠서 계산하는 것.

    반환값: 입력과 동일한 길이의 번역 결과 리스트
    """
    if not texts:
        return []

    normalized = [(t or "").strip() for t in texts]
    out = [""] * len(normalized)

    # 캐시 히트 먼저 채우기 (캐시에 있는 건 API 호출 불필요)
    to_translate = []
    index_map    = []
    for i, t in enumerate(normalized):
        if not t:
            continue
        if t in _TRANSLATION_CACHE:
            out[i] = _TRANSLATION_CACHE[t]
        else:
            to_translate.append(t)
            index_map.append(i)

    if not to_translate:
        return out

    # ── 10개씩 배치로 나눠서 처리 ────────────────────────────
    system = (
        "당신은 금융 뉴스 번역가입니다. "
        "입력 문장들을 각각 한국어로 자연스럽게 번역하되, 각 항목은 1줄(짧게)로 요약 번역합니다. "
        "불필요한 수식어는 줄이고 핵심만 남깁니다. "
        "출력은 반드시 JSON 배열 형식으로만 반환합니다. "
        "배열 길이는 입력과 반드시 같아야 합니다. "
        "이모지는 사용하지 않습니다."
    )

    # 전체 결과를 담을 임시 리스트
    all_translated = [""] * len(to_translate)

    # BATCH_SIZE(10)개씩 슬라이싱
    for batch_start in range(0, len(to_translate), BATCH_SIZE):
        batch_texts = to_translate[batch_start: batch_start + BATCH_SIZE]

        user_msg = (
            "아래 JSON 배열의 각 문자열을 같은 순서로 한국어 한 줄 번역해서, JSON 배열로만 답하세요.\n"
            f"{json.dumps(batch_texts, ensure_ascii=False)}"
        )

        raw = _call_gemini(system, user_msg, max_output_tokens=400)

        parsed = _parse_json_list(raw, expected_len=len(batch_texts))

        for j, (t, ko) in enumerate(zip(batch_texts, parsed)):
            ko_text = ko.strip() if isinstance(ko, str) else ""
            _TRANSLATION_CACHE[t] = ko_text
            all_translated[batch_start + j] = ko_text

        # 배치 사이 3초 대기 → Gemini 무료 분당 15회 한도 대응
        if batch_start + BATCH_SIZE < len(to_translate):
            time.sleep(1.5)

    # 원래 인덱스 위치에 결과 채우기
    for t, orig_idx in zip(to_translate, index_map):
        out[orig_idx] = _TRANSLATION_CACHE.get(t, "")

    return out


# ─────────────────────────────────────────
# 매수 신호 이유 배치 생성 (10개씩 끊어서 처리)
# ─────────────────────────────────────────

def get_ai_signal_reasons_batch(items: list[dict]) -> dict[str, str]:
    """
    여러 종목의 '매수 신호 이유(한 문장)'를 10개씩 나눠서 Gemini에게 요청한다.

    [중학생 설명]
    "왜 이 종목이 매수 신호가 났어?"를 AI에게 물어보는 함수.
    예전엔 50개 종목을 한꺼번에 물어봐서 "너무 많다(429)"는 오류가 났다.
    이제는 10개씩 끊어서 묻고, 중간에 0.5초 쉰다.

    items 예시:
      [{"ticker":"AAPL","name":"애플","rsi":38.2,"score":4, ...}, ...]
    반환: {ticker: 이유 문자열}
    """
    if not items:
        return {}

    system = (
        "당신은 퀀트 트레이더입니다. "
        "각 종목에 대해 '왜 매수 신호가 나왔는지'를 한국어 한 문장(40자 이내)으로 작성합니다. "
        "출력은 반드시 JSON 객체로만 반환합니다. "
        "키는 ticker, 값은 이유 문자열입니다. "
        "이모지는 사용하지 않습니다."
    )

    result_map: dict[str, str] = {}

    # ── 10개씩 배치로 나눠서 처리 ────────────────────────────
    for batch_start in range(0, len(items), BATCH_SIZE):
        batch = items[batch_start: batch_start + BATCH_SIZE]

        user_msg = (
            "아래 JSON 배열의 각 항목을 보고, ticker별 이유를 JSON 객체로만 답하세요.\n"
            f"{json.dumps(batch, ensure_ascii=False)}"
        )

        raw = _call_gemini(system, user_msg, max_output_tokens=500)
        parsed = _parse_json_dict(raw)

        for k, v in parsed.items():
            if isinstance(k, str) and isinstance(v, str) and k.strip():
                result_map[k.strip()] = v.strip()

        # 배치 사이 3초 대기 → Gemini 무료 분당 15회 한도 대응
        if batch_start + BATCH_SIZE < len(items):
            time.sleep(1.5)

    return result_map


# ─────────────────────────────────────────
# 단건 신호 이유 (하위 호환용)
# ─────────────────────────────────────────

def get_ai_signal_reason(ticker: str, name: str, 지표: dict) -> str:
    """
    단일 종목의 기술지표를 분석해 매수 신호 이유를 한 문장으로 반환한다.
    (배치 함수가 없을 때를 위한 단건 호출용)
    """
    system = (
        "당신은 퀀트 트레이더입니다. "
        "기술지표 데이터를 보고 매수 신호 이유를 한 문장(40자 이내)으로 설명합니다. "
        "예: 'RSI 과매도 + MACD 반등으로 단기 반등 가능성'"
    )
    user_msg = (
        f"종목: {name} ({ticker})\n"
        f"RSI: {지표.get('rsi', 0):.1f}\n"
        f"점수: {지표.get('점수', 0)}/6\n"
        f"MA 정배열: {'예' if 지표.get('ma_정배열') else '아니오'}\n"
        f"MACD 음→양 전환: {'예' if 지표.get('macd_전환') else '아니오'}\n"
        f"거래량 증가: {'예' if 지표.get('거래량_증가') else '아니오'}\n"
        f"변동성 돌파: {'예' if 지표.get('변동성돌파') else '아니오'}\n\n"
        "매수 신호 이유를 한 문장으로 설명해 주세요."
    )
    return _call_gemini(system, user_msg, max_output_tokens=80)


# ─────────────────────────────────────────
# 내부 헬퍼: JSON 파싱 안전 처리
# ─────────────────────────────────────────

def _parse_json_list(raw: str, expected_len: int) -> list:
    """
    Gemini 응답 문자열에서 JSON 배열을 안전하게 파싱한다.

    [중학생 설명]
    AI 응답이 항상 깔끔한 JSON으로 오지 않을 수 있다.
    ```json ... ``` 같은 코드블록으로 감싸서 오거나,
    앞뒤에 설명 문장이 붙을 수도 있다.
    이 함수는 그런 경우에도 JSON 부분만 골라내서 파싱한다.
    파싱에 실패하면 빈 문자열 리스트를 반환한다.
    """
    if not raw:
        return [""] * expected_len

    parsed = None
    try:
        parsed = json.loads(raw)
    except Exception:
        try:
            start = raw.find("[")
            end   = raw.rfind("]")
            if start != -1 and end != -1 and end > start:
                parsed = json.loads(raw[start:end + 1])
        except Exception:
            parsed = None

    if not isinstance(parsed, list) or len(parsed) != expected_len:
        return [""] * expected_len

    return parsed


def _parse_json_dict(raw: str) -> dict:
    """
    Gemini 응답 문자열에서 JSON 객체를 안전하게 파싱한다.
    파싱 실패 시 빈 딕셔너리 반환.
    """
    if not raw:
        return {}

    parsed = None
    try:
        parsed = json.loads(raw)
    except Exception:
        try:
            start = raw.find("{")
            end   = raw.rfind("}")
            if start != -1 and end != -1 and end > start:
                parsed = json.loads(raw[start:end + 1])
        except Exception:
            parsed = None

    if not isinstance(parsed, dict):
        return {}

    return parsed


def _parse_json_any(raw: str) -> list:
    """AI 응답에서 JSON 배열을 개수 상관없이 꺼낸다 (실패 시 빈 리스트)."""
    if not raw:
        return []
    raw = raw.replace("```json", "").replace("```", "")
    for s, e in (("[", "]"),):
        i, j = raw.find(s), raw.rfind(e)
        if i != -1 and j > i:
            try:
                v = json.loads(raw[i:j + 1])
                return v if isinstance(v, list) else []
            except Exception:
                return []
    return []


# ════════════════════════════════════════════════════════════════
# [v5.28] AI 뉴스 수집·정리 (매수 신호 종목 전용)
# ════════════════════════════════════════════════════════════════

def search_stock_news(name: str, ticker: str, 변동률: float = 0.0) -> list[str]:
    """
    AI 구글 검색으로 종목의 최근 핵심 뉴스를 직접 찾아온다.

    [중학생 설명]
    RSS·뉴스 API가 아무것도 못 찾았거나, 오늘 크게 움직인 종목은
    AI에게 직접 검색을 시킨다. 무료 검색 한도가 있으므로 리포트에
    실제로 나오는 매수 신호 종목에만, 실행당 몇 건까지만 쓴다.

    반환: 한국어 뉴스 한 줄 리스트 (최대 3개, 실패 시 빈 리스트)
    """
    from datetime import datetime
    from zoneinfo import ZoneInfo
    오늘 = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d")
    움직임 = (f"오늘 {변동률:+.1f}% {'급등' if 변동률 > 0 else '급락'}했다. 그 이유를 우선 찾아라. "
              if abs(변동률) >= 4.5 else "")
    prompt = (
        f"{오늘} 기준 최근 3일 이내 {name}({ticker}) 관련 주가에 영향을 줄 만한 실제 뉴스를 "
        f"검색해서 최대 3건 정리해줘. {움직임}"
        "실적·수주·공시·규제·업황 같은 사건 위주로, 기사에 없는 내용은 쓰지 마. "
        '아래 JSON 배열로만 답해: [{"text":"한국어 한 줄 요약(60자 이내)","date":"YYYY-MM-DD"}]'
    )
    text, _src = call_gemini_search(prompt, max_tokens=600)
    out = []
    for it in _parse_json_any(text):
        if isinstance(it, dict) and str(it.get("text", "")).strip():
            글 = str(it["text"]).strip()
            if _is_foreign(글):
                글 = translate_to_korean_one_line(글) or 글
            out.append(글[:120])
    return out[:3]


def curate_stock_news_batch(items: list[dict], chunk: int = 3) -> dict:
    """
    종목별로 모은 뉴스 후보를 AI가 골라 정리한다.

    Args:
        items: [{"key": ticker, "name", "변동률", "headlines": [제목/요약 문자열, ...]}]
    반환: {ticker: {"핵심": 한 줄, "뉴스": [{"text": 한국어 한 줄, "sentiment": 호재/악재/중립}]}}

    [중학생 설명]
    뉴스 수집기는 관련 없는 기사·광고·중복도 섞어서 가져온다.
    AI가 ① 이 회사와 진짜 관련 있고 주가에 영향 줄 기사만 최대 3개 고르고
    ② 영어면 한국어로 옮기고 ③ 호재/악재를 판단하고 ④ "왜 중요한지" 한 줄로
    묶는다. 주어진 기사 안의 사실만 쓰게 해서 지어내기를 막는다.
    Groq 무료 한도(분당 8천 토큰)를 넘지 않게 3종목씩 나눠 보낸다.
    """
    결과: dict = {}
    items = [x for x in items if x.get("headlines")]
    for i in range(0, len(items), chunk):
        묶음 = items[i:i + chunk]
        본문 = []
        for x in 묶음:
            heads = "\n".join(f"   - {h[:160]}" for h in x["headlines"][:8])
            본문.append(f"[{x['key']}] {x['name']} (오늘 변동 {x.get('변동률', 0):+.1f}%)\n{heads}")
        raw = _call_ai(
            "너는 주식 뉴스 편집자다. 주어진 기사 목록 안의 사실만 사용하고, "
            "없는 사실·수치를 절대 지어내지 마라.",
            "아래 종목별 뉴스 후보를 정리해라.\n\n" + "\n\n".join(본문) + "\n\n"
            "규칙: (1) 해당 회사와 직접 관련 있고 주가에 영향 줄 만한 기사만 최대 3개 "
            "(2) 각 기사를 한국어 한 줄(60자 이내)로 (3) sentiment는 그 회사 주주 입장의 "
            "호재/악재/중립 (4) 핵심은 지금 이 종목에서 가장 중요한 포인트 한 문장(50자 이내), "
            "관련 기사가 없으면 뉴스는 빈 배열·핵심은 빈 문자열.\n"
            'JSON 객체로만 답해: {"<종목코드>": {"핵심": "...", '
            '"뉴스": [{"text": "...", "sentiment": "호재"}]}}',
            max_tokens=900,
        )
        parsed = _parse_json_dict(raw)
        for x in 묶음:
            v = parsed.get(x["key"])
            if not isinstance(v, dict):
                continue
            뉴스 = []
            for n in v.get("뉴스") or []:
                if isinstance(n, dict) and str(n.get("text", "")).strip():
                    s = n.get("sentiment", "중립")
                    뉴스.append({"text": str(n["text"]).strip()[:120],
                                 "sentiment": s if s in ("호재", "악재", "중립") else "중립"})
            결과[x["key"]] = {"핵심": str(v.get("핵심") or "").strip()[:100], "뉴스": 뉴스[:3]}
    return 결과
