"""
slot_gate.py — 예약 실행 '문지기' (v5.32)
==========================================
[왜 필요한가]
GitHub 예약(cron)은 정시를 보장하지 않는다. 실제 기록을 재보니
09:00 예약은 4~5시간, 15:30 예약은 7~9시간, 23:30 예약은 5~7시간씩 늦었다.

[중학생 설명]
알람시계 하나가 자꾸 늦게 울리면, 알람을 한 시간마다 맞춰두면 된다.
  - 예정 시각보다 일찍 깨면 → 그 시각까지 기다렸다가 시작
  - 예정 시각이 지났는데 아직 안 보냈으면 → 바로 시작
  - 이미 보낸 시간대면 → 그냥 다시 잔다 (중복 알림 방지)
'어느 시간대를 보냈는지'는 run_state.json에 적어둔다.

[사용] (run_analysis.yml이 호출)
  python slot_gate.py                         → 판단하고, 필요하면 기다린다
  python slot_gate.py --check morning 날짜    → 시작 직전 '이미 보냈나' 재확인
"""

import json
import os
import sys
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

_KST = ZoneInfo("Asia/Seoul")
_STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_state.json")

# 시간대 이름: (시작 시, 시작 분, 시작 후 몇 분까지는 늦게라도 보낼지)
SLOTS = {
    "morning":   (9, 0, 330),      # 09:00 → 늦어도 14:30 전까지
    "afternoon": (15, 30, 330),    # 15:30 → 늦어도 21:00 전까지
    # 24시 30분 = 다음 날 00:30. 날짜는 전날 것으로 센다 (월요일 밤 = 화요일 00:30)
    # 겨울엔 23:30이 미국 장이 막 열리는 시각이라 거래량이 없어서 1시간 늦췄다 (v5.33)
    "night":     (24, 30, 330),    # 00:30 → 늦어도 06:00 전까지
}

# 예정 시각보다 이만큼(분) 일찍 깬 것까지만 기다린다. 더 이르면 다음 시도에 맡긴다.
MAX_WAIT_MIN = 175


def load_state() -> dict:
    """{"morning": "2027-01-04", ...} 마지막으로 보낸 날짜. 없거나 깨졌으면 빈 dict."""
    try:
        with open(_STATE_FILE, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def is_done(state: dict, slot: str, date: str) -> bool:
    """그 시간대를 이미 보냈는지. (날짜 글자는 YYYY-MM-DD라 크기 비교가 곧 날짜 비교)"""
    return str(state.get(slot, "")) >= date


def mark_done(slot: str, date: str) -> None:
    """분석이 끝까지 성공했을 때만 호출한다. 실패하면 안 적혀서 다음 시도가 다시 한다."""
    state = load_state()
    state[slot] = date
    with open(_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def decide(now: datetime, state: dict, max_wait_min: int = MAX_WAIT_MIN):
    """
    지금 무엇을 할지 정한다.

    반환: None(할 일 없음) 또는 (시간대, 날짜, 기다릴 초)
    평일만 대상이다. 밤 시간대는 자정을 넘긴 00:30이지만 '전날 밤'의 것으로 센다.
    """
    now = now.astimezone(_KST)
    대기 = []
    for 차이 in (-1, 0, 1):
        날 = (now + timedelta(days=차이)).date()
        if 날.weekday() >= 5:      # 토·일
            continue
        for slot, (시, 분, 여유) in SLOTS.items():
            시작 = datetime(날.year, 날.month, 날.day, tzinfo=_KST) + timedelta(hours=시, minutes=분)
            if is_done(state, slot, 날.isoformat()):
                continue
            남은초 = (시작 - now).total_seconds()
            if -여유 * 60 < 남은초 <= 0:
                return slot, 날.isoformat(), 0          # 이미 지남 → 바로
            if 0 < 남은초 <= max_wait_min * 60:
                대기.append((남은초, slot, 날.isoformat()))
    if not 대기:
        return None
    남은초, slot, 날짜 = min(대기)
    return slot, 날짜, int(남은초) + 1


def _output(**값) -> None:
    """다음 단계가 읽을 수 있게 GitHub Actions 출력 파일에 적는다."""
    줄 = "".join(f"{k}={v}\n" for k, v in 값.items())
    print(줄, end="")
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(줄)


def main(argv: list) -> None:
    if argv[:1] == ["--check"]:
        slot, 날짜 = (argv[1:] + ["", ""])[:2]
        # 시간대가 비어 있으면 사람이 직접 누른 실행 → 항상 진행
        _output(run="false" if slot and is_done(load_state(), slot, 날짜) else "true")
        return

    # 비공개 저장소는 실행 시간이 유료 한도에서 깎이므로 기다리지 않는다
    비공개 = os.environ.get("REPO_PRIVATE", "").lower() == "true"
    now = datetime.now(_KST)
    결정 = decide(now, load_state(), 0 if 비공개 else MAX_WAIT_MIN)
    print(f"지금 {now:%Y-%m-%d %H:%M} KST")
    if 결정 is None:
        print("보낼 시간대 없음 → 종료")
        _output(run="false", slot="", date="")
        return
    slot, 날짜, 대기초 = 결정
    if 대기초:
        print(f"{날짜} {slot}까지 {대기초 // 60}분 대기", flush=True)
        time.sleep(대기초)
    else:
        print(f"{날짜} {slot} 시각이 지났는데 아직 안 보냄 → 바로 실행")
    _output(run="true", slot=slot, date=날짜)


if __name__ == "__main__":
    main(sys.argv[1:])
