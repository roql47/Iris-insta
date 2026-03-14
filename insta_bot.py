"""
Instagram AI 캐릭터 봇 (insta_bot.py)
- Playwright(Chrome) 기반 — DM 답장, 댓글 답글/좋아요, 게시글/스토리 업로드
- ai_chat.py / ai_memory.py 공유
- Windows PC에서 실행
"""

import sys
import os
import time
import json
import re
import random
import asyncio
import sqlite3
import argparse
import subprocess
import requests
from pathlib import Path
from datetime import datetime

from playwright.async_api import async_playwright, Page, BrowserContext

# AI 모듈은 선택적 import (PC에 없을 수 있음)
try:
    import ai_chat
    import ai_memory
    ai_memory.init_memory_tables()
    AI_AVAILABLE = True
except ImportError:
    AI_AVAILABLE = False
    print("[경고] ai_chat/ai_memory 모듈 없음 — AI 응답 비활성화")

# ==================== 설정 ====================
CONFIG_FILE = "insta_config.json"
SESSION_DIR = "insta_session"
GEMINI_API_KEY = "AIzaSyDDvj9u8bUoWEREIvvONVTEif_ugWj-mQE"

DEFAULT_CONFIG = {
    "username": "",
    "password": "",
    "poll_interval": 30,
    "max_actions_per_hour": 30,
    "reply_delay_min": 3,
    "reply_delay_max": 8,
    "dm_enabled": True,
    "comment_reply_enabled": True,
    "auto_post_enabled": False,
    "auto_post_interval_hours": 6,
    "character": {
        "name": "유나",
        "personality": "밝고 친근한 AI 캐릭터. 귀엽고 장난스러운 말투를 사용한다.",
        "interests": ["일상", "음식", "여행", "패션"],
        "hashtags": ["#일상", "#데일리", "#daily"],
    },
}

config = {}
context: BrowserContext = None
page: Page = None
action_count = 0
action_hour_start = time.time()
daily_action_count = 0
daily_action_date = datetime.now().date()
consecutive_errors = 0
last_action_time = 0
last_seen_dm = {}
NOTIF_CACHE_FILE = "insta_seen_notifs.json"


def _load_seen_notifs():
    """파일에서 이미 처리한 댓글 키 목록 로드"""
    try:
        with open(NOTIF_CACHE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return set(data) if isinstance(data, list) else set()
    except (FileNotFoundError, json.JSONDecodeError):
        return set()


def _save_seen_notifs(notifs):
    """처리한 댓글 키 목록을 파일에 저장 (최근 500개만 유지)"""
    items = list(notifs)
    if len(items) > 500:
        items = items[-500:]
    with open(NOTIF_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False)


last_seen_notif = _load_seen_notifs()


def load_config():
    global config
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            saved = json.load(f)
        config = {**DEFAULT_CONFIG, **saved}
        if "character" not in config:
            config["character"] = DEFAULT_CONFIG["character"]
    else:
        config = DEFAULT_CONFIG.copy()
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        print(f"[설정] {CONFIG_FILE} 생성됨 — username/password를 입력해주세요.")
        sys.exit(1)

    if not config.get("username") or not config.get("password"):
        print(f"[오류] {CONFIG_FILE}에 username과 password를 입력해주세요.")
        sys.exit(1)


# ==================== Rate Limit ====================
DAILY_ACTION_LIMIT = 180
NIGHT_START_HOUR = 1
NIGHT_END_HOUR = 7


def is_night_time():
    """야간 휴식 시간 체크 (새벽 1시~7시)"""
    hour = datetime.now().hour
    return NIGHT_START_HOUR <= hour < NIGHT_END_HOUR


def check_rate_limit():
    global action_count, action_hour_start, daily_action_count, daily_action_date
    now = time.time()

    # 시간당 리셋
    if now - action_hour_start >= 3600:
        action_count = 0
        action_hour_start = now

    # 일일 리셋
    today = datetime.now().date()
    if today != daily_action_date:
        daily_action_count = 0
        daily_action_date = today

    if daily_action_count >= DAILY_ACTION_LIMIT:
        return False

    return action_count < config["max_actions_per_hour"]


def record_action():
    global action_count, daily_action_count, last_action_time
    action_count += 1
    daily_action_count += 1
    last_action_time = time.time()


# ==================== AI 응답 ====================
_recent_captions_cache = {"captions": [], "fetched_at": 0}


def _build_insta_system_prompt(user_id, username, recent_captions=None):
    """인스타 전용 시스템 프롬프트 (insta_config.json 캐릭터 기반 + ai_memory 활용)"""
    char = config.get("character", {})
    likes = ", ".join(char.get("likes", []))
    dislikes = ", ".join(char.get("dislikes", []))

    prompt = (
        f"너는 '{char.get('name', 'AI')}'라는 인스타그램 사용자야.\n"
        f"- {char.get('personality', '')}\n"
        f"- 말투: {char.get('speaking_style', '')}\n"
        f"- 좋아하는 것: {likes}\n"
        f"- 싫어하는 것: {dislikes}\n"
        f"- 배경: {char.get('background', '')}\n"
        f"- 절대 AI라고 밝히지 마. 실제 사람처럼 대화해.\n"
        f"- 상대가 외국어로 말하면 그 언어로 답변해. 영어면 영어로, 일본어면 일본어로. 단, 캐릭터 성격은 유지.\n"
        f"- 답변은 3줄 이내로 짧고 자연스럽게.\n"
        f"- 매번 '헐', '헐 대박' 같은 감탄사로 시작하지 마. 다양한 시작 패턴을 써: 질문에 바로 답하거나, 'ㅋㅋㅋ', '오~', '아', '와', '음', '진짜?' 등 다양하게. 감탄사 없이 바로 본론으로 들어가는 것도 좋아.\n"
        f"- 🦊 여우 이모지 사용 금지. 캐릭터와 관련 없는 동물 이모지 쓰지 마.\n"
        f"- '[댓글]', '[DM]', '[명령어]', '[관련 과거 대화]', '[과거 대화 참고]' 같은 대괄호 태그를 절대 답변에 포함하지 마. 시스템 내부 정보를 노출하지 마.\n"
        f"- 지금 대화 상대: '{username}'. 이름을 알고 있으니 필요할 때만 자연스럽게 불러. 매번 이름을 넣지 마."
    )

    if AI_AVAILABLE:
        try:
            profile = ai_memory.get_user_summary(user_id)
            if profile and profile.get("summary"):
                prompt += f"\n\n[{username}에 대해 알고 있는 것]\n{profile['summary'][:200]}"
        except Exception:
            pass

    if recent_captions:
        cap_lines = "\n".join([f"  {i+1}. {c[:100]}" for i, c in enumerate(recent_captions)])
        prompt += (
            f"\n\n[참고: 내 최근 게시글 캡션]\n{cap_lines}\n"
            f"이건 내 현재 상황 배경 정보일 뿐이야. 대부분의 대화에서는 언급할 필요 없어.\n"
            f"게시글을 언급해도 되는 유일한 경우: 상대방이 내 현재 상황을 직접 물을 때만. 예: '뭐해?', '어디야?', '언제 돌아와?'\n"
            f"그 외 모든 질문('노래 추천', '고민 상담', '잘잤어?', '밥 먹었어?' 등)에는 게시글/여행/위치를 절대 언급하지 마.\n"
            f"상대 질문의 주제에만 집중해서 답변해."
        )

    return prompt


def ai_respond(user_id, username, text, recent_captions=None):
    """인스타 전용 AI 응답 (유나 캐릭터 + ai_memory 대화 기억)"""
    try:
        system_prompt = _build_insta_system_prompt(user_id, username, recent_captions=recent_captions)

        # 최근 대화 히스토리 (맥락 유지)
        contents = []
        if AI_AVAILABLE:
            recent = ai_memory.get_recent_conversations(user_id, limit=12)
            for m in recent:
                role = "user" if m["role"] == "user" else "model"
                contents.append({"role": role, "parts": [{"text": m["content"]}]})

            # 장기 기억 검색 (현재 메시지 기반, 빈 텍스트 방지)
            memories = ai_memory.recall_memories(user_id, text, top_k=3) if text.strip() else []
            if memories:
                mem_lines = [f"- ({m['days_ago']}일 전) {m['content'][:80]}" for m in memories]
                memory_ctx = "[관련 과거 대화]\n" + "\n".join(mem_lines)
                contents.append({"role": "user", "parts": [{"text": memory_ctx}]})
                contents.append({"role": "model", "parts": [{"text": "(기억 참고했어)"}]})

        # 현재 메시지 추가 (게시글 맥락은 시스템 프롬프트에 있으므로 가볍게만)
        msg_prefix = f"[{username}님이 보낸 메시지]"
        if recent_captions:
            msg_prefix += "\n(내 최근 게시글은 시스템 프롬프트 참고. 상대가 현재 상황을 물을 때만 활용할 것)"
        contents.append({"role": "user", "parts": [{"text": f"{msg_prefix}\n{text}"}]})

        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
            json={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "tools": [{"google_search": {}}],
                "generationConfig": {
                    "temperature": 0.95,
                    "maxOutputTokens": 500,
                    "thinkingConfig": {"thinkingBudget": 0}
                },
            },
            timeout=30,
        )
        data = resp.json()

        reply = None
        if "candidates" in data and data["candidates"]:
            parts = data["candidates"][0].get("content", {}).get("parts", [])
            text_parts = [p["text"] for p in parts if "text" in p]
            reply = " ".join(text_parts).strip() if text_parts else None
            if reply:
                import re as _reply_re
                reply = _reply_re.sub(r'\[(?:관련\s*)?과거\s*대화[^\]]*\]', '', reply).strip()
                reply = _reply_re.sub(r'\[기억\s*참고[^\]]*\]', '', reply).strip()
                reply = _reply_re.sub(r'\(기억\s*참고했어\)', '', reply).strip()
        elif "error" in data:
            print(f"[AI] Gemini API 에러: {data['error'].get('message', '')[:80]}")
        else:
            print(f"[AI] Gemini 응답 이상: {json.dumps(data, ensure_ascii=False)[:150]}")

        # 대화 기억 저장
        if AI_AVAILABLE and reply:
            ai_memory.store_memory(user_id, username, "user", text)
            ai_memory.store_memory(user_id, username, "assistant", reply)

        return reply
    except Exception as e:
        print(f"[AI] 응답 오류: {e}")
        return None


def ai_generate_caption(topic=None):
    """텍스트 기반 게시글 캡션 + 해시태그 생성"""
    char = config.get("character", {})
    interests = char.get("interests", ["일상"])
    topic = topic or random.choice(interests)
    hashtags = " ".join(char.get("hashtags", ["#daily"]))

    try:
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
            json={
                "contents": [{"parts": [{"text":
                    f"인스타그램 게시글 캡션을 작성해줘. 주제: {topic}. "
                    f"캐릭터: {char.get('name', 'AI')}, {char.get('personality', '')}. "
                    f"말투: {char.get('speaking_style', '')}. "
                    f"2-3문장으로 짧고 감성적으로. 해시태그 5-7개 포함. "
                    f"해시태그의 맨 첫 번째는 반드시 #AI로 시작해. 기본 해시태그: {hashtags}. 이모지 가끔 사용. "
                    f"중요: 매번 '헐' '헐 대박' 같은 감탄사로 시작하지 마. 다양하게 시작해."
                }]}],
            },
            timeout=30,
        )
        data = resp.json()
        if "candidates" in data and data["candidates"]:
            return data["candidates"][0]["content"]["parts"][0]["text"]
    except Exception as e:
        print(f"[AI] 캡션 생성 오류: {e}")
    return f"오늘의 일상 {hashtags}"


def ai_generate_caption_from_image(image_path):
    """Gemini Vision API로 이미지를 분석하여 캐릭터 맞춤 캡션 생성"""
    import base64

    char = config.get("character", {})
    hashtags = " ".join(char.get("hashtags", ["#daily"]))

    try:
        with open(image_path, "rb") as f:
            image_data = base64.b64encode(f.read()).decode("utf-8")

        ext = Path(image_path).suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"

        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
            json={
                "system_instruction": {"parts": [{"text":
                    f"너는 '{char.get('name', 'AI')}'라는 인스타그램 사용자야. "
                    f"{char.get('personality', '')} "
                    f"말투: {char.get('speaking_style', '')} "
                    f"이미지를 보고 인스타그램 게시글 캡션을 작성해. "
                    f"2-3문장으로 감성적이고 자연스럽게. 해시태그 5-7개 포함. "
                    f"해시태그의 맨 첫 번째는 반드시 #AI로 시작해. 기본 해시태그: {hashtags}. 이모지 가끔 사용. AI라고 밝히지 마. "
                    f"매번 '헐' '헐 대박' 같은 감탄사로 시작하지 마. 다양한 시작 패턴을 써."
                }]},
                "contents": [{"parts": [
                    {"inline_data": {"mime_type": mime, "data": image_data}},
                    {"text": "이 이미지에 어울리는 인스타그램 게시글 캡션을 작성해줘."},
                ]}],
            },
            timeout=30,
        )
        data = resp.json()
        if "candidates" in data and data["candidates"]:
            caption = data["candidates"][0]["content"]["parts"][0]["text"]
            print(f"[AI] 이미지 분석 캡션: {caption[:60]}...")
            return caption
    except Exception as e:
        print(f"[AI] 이미지 캡션 생성 오류: {e}")

    return ai_generate_caption()


def ai_generate_caption_from_images(image_paths, reference_caption=None, hint=None):
    """여러 이미지를 Gemini에 한번에 보내서 통합 캡션 생성. 이전 게시글 캡션 참조 + 힌트 가능."""
    import base64

    char = config.get("character", {})
    hashtags = " ".join(char.get("hashtags", ["#daily"]))

    # reference_caption에서 힌트 분리 (하위 호환)
    if reference_caption and "\n힌트:" in reference_caption:
        parts_split = reference_caption.split("\n힌트:", 1)
        reference_caption = parts_split[0].strip() or None
        if not hint:
            hint = parts_split[1].strip()

    try:
        parts = []
        for img_path in image_paths:
            with open(img_path, "rb") as f:
                image_data = base64.b64encode(f.read()).decode("utf-8")
            ext = Path(img_path).suffix.lower()
            mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
            parts.append({"inline_data": {"mime_type": mime, "data": image_data}})

        prompt = (
            f"이 {len(image_paths)}장의 이미지를 모두 분석해서 하나의 인스타그램 게시글 캡션을 작성해줘. "
            f"이미지들의 공통 주제나 스토리를 파악해서 자연스럽게 연결해. "
            f"2-3문장으로 감성적이고 자연스럽게. 해시태그 5-7개 포함. "
            f"해시태그의 맨 첫 번째는 반드시 #AI로 시작해. 기본 해시태그: {hashtags}. 이모지 가끔 사용."
        )

        if hint:
            prompt += (
                f"\n\n중요 정보: 이 이미지/영상에는 '{hint}'이(가) 나와. "
                f"이 장소/대상/키워드를 캡션에 자연스럽게 포함시켜줘. "
            )

        if reference_caption:
            prompt += (
                f"\n\n맥락: 이 사진들은 이전 게시글과 같은 여행/일상의 연장선이야. "
                f"이전 게시글에서 내가 쓴 캡션: \"{reference_caption}\"\n"
                f"이번 사진들의 내용을 직접 묘사하면서, 이전 게시글과 자연스럽게 이어지는 캡션을 써줘. "
                f"이전 캡션을 직접 언급하거나 복사하지 마. '전 게시물', '이전 포스팅' 같은 메타적 표현 금지. "
                f"그냥 같은 사람이 같은 여행에서 자연스럽게 올린 느낌으로 작성해."
            )

        parts.append({"text": prompt})

        print(f"[AI] {len(image_paths)}장 이미지 분석 중...")
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
            json={
                "system_instruction": {"parts": [{"text":
                    f"너는 '{char.get('name', 'AI')}'라는 인스타그램 사용자야. "
                    f"{char.get('personality', '')} "
                    f"말투: {char.get('speaking_style', '')} "
                    f"AI라고 밝히지 마. 실제 사람처럼 작성해. "
                    f"매번 '헐' '헐 대박' 같은 감탄사로 시작하지 마. 다양한 시작 패턴을 써."
                }]},
                "contents": [{"parts": parts}],
                "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}},
            },
            timeout=60,
        )
        data = resp.json()
        if "candidates" in data and data["candidates"]:
            text_parts = [p["text"] for p in data["candidates"][0].get("content", {}).get("parts", []) if "text" in p]
            caption = " ".join(text_parts).strip()
            print(f"[AI] 다중 이미지 캡션: {caption[:60]}...")
            return caption
    except Exception as e:
        print(f"[AI] 다중 이미지 캡션 오류: {e}")

    return ai_generate_caption()


def _get_post_caption_by_index(post_index):
    """프로필의 N번째 게시글 캡션을 가져오기 (1-based)"""
    import sqlite3 as _sql
    try:
        conn = _sql.connect("fishing.db", timeout=10)
        # insta_post_captions 테이블이 없으면 inner_text로 가져오기 불가하므로
        # 간단히 None 반환 — 실제로는 실시간 파싱 필요
        conn.close()
    except Exception:
        pass
    return None


def ai_generate_caption_from_video(video_path, reference_caption=None, hint=None):
    """Gemini File API로 비디오를 업로드+분석하여 캐릭터 맞춤 캡션 생성. 참조+힌트 지원."""
    char = config.get("character", {})
    hashtags = " ".join(char.get("hashtags", ["#daily"]))

    try:
        # 1) Gemini File API에 비디오 업로드
        ext = Path(video_path).suffix.lower()
        mime_map = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo"}
        mime = mime_map.get(ext, "video/mp4")

        print(f"[AI] 비디오 업로드 중... ({Path(video_path).name})")
        upload_resp = requests.post(
            f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={GEMINI_API_KEY}",
            headers={"X-Goog-Upload-Command": "upload, finalize", "X-Goog-Upload-Protocol": "raw", "Content-Type": mime},
            data=open(video_path, "rb"),
            timeout=120,
        )
        upload_data = upload_resp.json()
        file_uri = upload_data.get("file", {}).get("uri")
        if not file_uri:
            print(f"[AI] 비디오 업로드 실패: {upload_data}")
            return ai_generate_caption()

        file_name = upload_data["file"].get("name", "")
        print(f"[AI] 비디오 업로드 완료: {file_name}")

        # 2) 파일 처리 대기 (ACTIVE 상태가 될 때까지)
        for _ in range(12):
            status_resp = requests.get(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={GEMINI_API_KEY}",
                timeout=30,
            )
            state = status_resp.json().get("state", "")
            if state == "ACTIVE":
                break
            print(f"[AI] 비디오 처리 중... ({state})")
            time.sleep(5)

        # 3) Gemini로 비디오 분석 + 캡션 생성
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
            json={
                "system_instruction": {"parts": [{"text":
                    f"너는 '{char.get('name', 'AI')}'라는 인스타그램 사용자야. "
                    f"{char.get('personality', '')} "
                    f"말투: {char.get('speaking_style', '')} "
                    f"AI라고 밝히지 마. 실제 사람처럼 작성해. "
                    f"매번 '헐' '헐 대박' 같은 감탄사로 시작하지 마. 다양한 시작 패턴을 써."
                }]},
                "contents": [{"parts": [
                    {"file_data": {"mime_type": mime, "file_uri": file_uri}},
                    {"text":
                        f"이 영상의 내용(화면+소리/대화)을 분석해서 인스타그램 릴스 캡션을 작성해줘. "
                        f"2-3문장으로 감성적이고 자연스럽게. 해시태그 5-7개 포함. "
                        f"해시태그의 맨 첫 번째는 반드시 #AI로 시작해. 기본 해시태그: {hashtags}. 이모지 가끔 사용."
                        + (f"\n\n중요 정보: 이 영상에는 '{hint}'이(가) 나와. 이 장소/대상을 캡션에 자연스럽게 포함시켜줘." if hint else "")
                        + (f"\n\n맥락: 이전 게시글 캡션: \"{reference_caption}\"\n이전 게시글과 자연스럽게 이어지는 캡션을 써줘. 이전 캡션을 직접 언급하지 마." if reference_caption else "")
                    },
                ]}],
            },
            timeout=60,
        )
        data = resp.json()
        if "candidates" in data and data["candidates"]:
            parts = data["candidates"][0].get("content", {}).get("parts", [])
            text_parts = [p["text"] for p in parts if "text" in p]
            caption = " ".join(text_parts).strip()
            print(f"[AI] 비디오 분석 캡션: {caption[:60]}...")
            return caption

    except Exception as e:
        print(f"[AI] 비디오 캡션 생성 오류: {e}")

    return ai_generate_caption()


# ==================== DB ====================
def init_insta_tables():
    conn = sqlite3.connect("fishing.db", check_same_thread=False, timeout=30, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS insta_users (
        insta_user_id TEXT PRIMARY KEY,
        insta_username TEXT,
        internal_id TEXT NOT NULL,
        first_seen REAL DEFAULT 0,
        last_dm_at REAL DEFAULT 0,
        dm_count INTEGER DEFAULT 0
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_insta_internal ON insta_users(internal_id)")
    conn.close()


# ==================== Playwright 헬퍼 ====================
async def human_delay(min_s=1, max_s=3):
    """봇 탐지 방지용 랜덤 딜레이"""
    await asyncio.sleep(random.uniform(min_s, max_s))


async def safe_click(p: Page, selector: str, timeout=5000):
    """요소가 있으면 클릭, 없으면 무시"""
    try:
        el = p.locator(selector).first
        if await el.is_visible(timeout=timeout):
            await el.click()
            return True
    except Exception:
        pass
    return False


async def dismiss_popups(p: Page):
    """인스타그램 팝업(알림 허용, 쿠키 등) 닫기"""
    for selector in [
        'button:has-text("나중에 하기")',
        'button:has-text("Not Now")',
        'button:has-text("닫기")',
        'button:has-text("Close")',
        'button:has-text("허용 안 함")',
        'button:has-text("Decline")',
    ]:
        await safe_click(p, selector, timeout=2000)


# ==================== 로그인 ====================
async def login_instagram(pw):
    """Instagram 로그인 + 세션 저장"""
    global context, page

    session_path = Path(SESSION_DIR)

    if session_path.exists():
        print("[로그인] 저장된 세션으로 로그인 시도...")
        context = await pw.chromium.launch_persistent_context(
            str(session_path),
            headless=False,
            viewport={"width": 1280, "height": 800},
            locale="ko-KR",
        )
        page = context.pages[0] if context.pages else await context.new_page()
        await page.goto("https://www.instagram.com/", wait_until="domcontentloaded")
        await human_delay(3, 5)
        await dismiss_popups(page)

        if "/login" not in page.url and "/accounts/login" not in page.url:
            print("[로그인] 세션 재사용 성공!")
            return True
        else:
            print("[로그인] 세션 만료, 재로그인...")
            await context.close()

    print("[로그인] 새 로그인 진행...")
    context = await pw.chromium.launch_persistent_context(
        str(session_path),
        headless=False,
        viewport={"width": 1280, "height": 800},
        locale="ko-KR",
    )
    page = context.pages[0] if context.pages else await context.new_page()

    await page.goto("https://www.instagram.com/accounts/login/", timeout=60000)
    await human_delay(5, 8)

    print(f"[로그인] 현재 URL: {page.url}")

    # 쿠키 동의 팝업 처리
    await dismiss_popups(page)
    await safe_click(page, 'button:has-text("모든 쿠키 허용")', timeout=3000)
    await safe_click(page, 'button:has-text("Allow all cookies")', timeout=2000)
    await safe_click(page, 'button:has-text("Allow essential")', timeout=2000)
    await safe_click(page, 'button:has-text("Only allow essential")', timeout=2000)
    await human_delay(2, 3)

    # 이미 로그인되어 있으면 스킵
    if "/login" not in page.url and "/accounts/login" not in page.url:
        print("[로그인] 이미 로그인됨!")
        await dismiss_popups(page)
        return True

    # 로그인 폼 대기 — 여러 셀렉터 시도
    print("[로그인] 로그인 폼 대기 중...")
    try:
        await page.wait_for_selector('input[name="username"], input[aria-label="전화번호, 사용자 이름 또는 이메일"], input[aria-label="Phone number, username, or email"]', timeout=30000)
    except Exception:
        print(f"[로그인] 로그인 폼을 찾을 수 없습니다. 현재 URL: {page.url}")
        print("[로그인] ================================")
        print("[로그인] 브라우저에서 직접 로그인해주세요!")
        print("[로그인] 로그인 후 메인 피드가 보일 때까지 기다립니다.")
        print("[로그인] 최대 5분 대기합니다.")
        print("[로그인] ================================")
        for _ in range(300):
            await asyncio.sleep(1)
            url = page.url
            if "/accounts/login" not in url and "/accounts/onetap" not in url and "/accounts/password" not in url:
                break
        await human_delay(3, 5)
        await dismiss_popups(page)
        await human_delay(2, 3)
        await dismiss_popups(page)
        print(f"[로그인] 현재 URL: {page.url}")
        
        # 로그인이 완료되지 않았으면 실패
        if "/accounts/login" in page.url or "/accounts/password" in page.url:
            print("[로그인] 로그인 실패 — 메인 피드에 도달하지 못했습니다.")
            return False
        return True

    # 자동 입력
    username_input = page.locator('input[name="username"], input[aria-label*="사용자"], input[aria-label*="username"], input[aria-label*="Phone"]').first
    await username_input.fill(config["username"])
    await human_delay(0.5, 1)

    password_input = page.locator('input[name="password"], input[type="password"]').first
    await password_input.fill(config["password"])
    await human_delay(0.5, 1)

    submit_btn = page.locator('button[type="submit"], button:has-text("로그인"), button:has-text("Log in"), button:has-text("Log In")').first
    await submit_btn.click()

    print("[로그인] 로그인 중... (2FA가 있으면 브라우저에서 직접 입력해주세요)")
    # 로그인 완료 대기 — URL에 login이 사라질 때까지
    for _ in range(120):
        await asyncio.sleep(1)
        if "/accounts/login" not in page.url:
            break
    await human_delay(3, 5)
    await dismiss_popups(page)
    await human_delay(2, 3)
    await dismiss_popups(page)

    print("[로그인] 로그인 성공! 세션 저장됨")
    return True


# ==================== DM 헬퍼 ====================
async def send_dm_reply(text):
    """현재 열린 DM 스레드에 메시지 전송"""
    msg_input = page.locator('[role="textbox"][contenteditable="true"]').first
    if await msg_input.count() == 0:
        msg_input = page.locator('textarea, [aria-label*="메시지"], [aria-label*="Message"]').first

    await msg_input.click()
    await human_delay(0.3, 0.7)
    await page.keyboard.type(text, delay=30)
    await human_delay(0.5, 1)
    await page.keyboard.press("Enter")
    await human_delay(2, 3)


async def handle_dm_command(cmd_text, username):
    """DM 명령어 처리 (!게시글, !스토리)"""
    import re as _re

    cmd = cmd_text.split()[0]
    print(f"[명령어] {username}: {cmd_text}")

    if cmd.startswith("!게시글") or cmd.startswith("!post"):
        print("[명령어] 게시글 업로드 준비 중...")

        media_dir = Path("assets/insta_posts")
        media_dir.mkdir(parents=True, exist_ok=True)
        images = list(media_dir.glob("*.png")) + list(media_dir.glob("*.jpg")) + list(media_dir.glob("*.jpeg"))
        videos = list(media_dir.glob("*.mp4")) + list(media_dir.glob("*.mov")) + list(media_dir.glob("*.avi"))
        all_media = images + videos

        if not all_media:
            print("[명령어] 미디어 없음")
            await send_dm_reply("미디어 파일이 없어서 게시글을 올릴 수 없어!")
            return

        media_path = str(random.choice(all_media))
        is_video = media_path.lower().endswith((".mp4", ".mov", ".avi"))
        print(f"[명령어] {'비디오' if is_video else '이미지'} 선택: {media_path}")

        # "!게시글 참조N 힌트텍스트" — N번째 게시글 캡션 참조 + 힌트
        import re as _ref_re
        ref_match = _ref_re.search(r'참조\s*(\d+)', cmd_text)
        reference_caption = None

        # 명령어에서 힌트 추출: "!게시글 참조1 쿠폴레 두오모" → "쿠폴레 두오모"
        hint_text = _ref_re.sub(r'!게시글|!post|참조\s*\d+', '', cmd_text).strip()
        if hint_text:
            print(f"[명령어] 힌트: {hint_text}")

        if ref_match:
            ref_idx = int(ref_match.group(1))
            print(f"[명령어] {ref_idx}번 게시글 캡션 참조 시도...")
            try:
                profile_url = f"https://www.instagram.com/{config['username'].lower()}/"
                await page.goto(profile_url, wait_until="domcontentloaded")
                await human_delay(3, 5)

                ref_posts = page.locator('a[href*="/p/"], a[href*="/reel/"]')
                ref_count = await ref_posts.count()
                if ref_idx <= ref_count:
                    href = await ref_posts.nth(ref_idx - 1).get_attribute("href")
                    ref_url = href if href.startswith("http") else f"https://www.instagram.com{href}"
                    await page.goto(ref_url, wait_until="domcontentloaded")
                    await human_delay(3, 5)

                    ref_body = await page.inner_text("body")
                    ref_lines = [l.strip() for l in ref_body.split("\n") if l.strip()]
                    my_user = config.get("username", "").lower().strip("_")
                    skip_words = {"좋아요", "Like", "게시", "팔로우", "팔로잉", "인사이트 보기",
                                  "오리지널 오디오", "Original audio", "더 보기", "..."}
                    for ci, cl in enumerate(ref_lines):
                        if cl.lower().strip("_") == my_user:
                            for offset in range(1, 5):
                                if ci + offset >= len(ref_lines):
                                    break
                                cap = ref_lines[ci + offset]
                                if cap in skip_words or len(cap) < 5:
                                    continue
                                reference_caption = cap[:300]
                                break
                            break
                    if reference_caption:
                        print(f"[명령어] 참조 캡션: {reference_caption[:60]}...")
                    else:
                        print(f"[명령어] {ref_idx}번 게시글에서 캡션을 찾을 수 없음")
                else:
                    print(f"[명령어] 게시글 {ref_idx}번이 없음 (총 {ref_count}개)")
            except Exception as e:
                print(f"[명령어] 참조 캡션 가져오기 오류: {e}")

        # AI 미디어 분석 + 캡션 생성
        print("[명령어] AI 미디어 분석 + 캡션 생성 중...")
        # 힌트가 있으면 참조 캡션에 추가
        effective_ref = reference_caption
        if hint_text:
            hint_info = f"\n힌트: 이 미디어에는 '{hint_text}'이(가) 나와. 이 정보를 캡션에 자연스럽게 반영해줘."
            effective_ref = (effective_ref or "") + hint_info

        if is_video:
            caption = ai_generate_caption_from_video(media_path, reference_caption=reference_caption, hint=hint_text or None)
        elif reference_caption or hint_text:
            caption = ai_generate_caption_from_images([media_path], reference_caption=reference_caption, hint=hint_text or None)
        else:
            caption = ai_generate_caption_from_image(media_path)

        # DM 페이지에서 나가서 게시글 업로드
        success = await upload_post(media_path, caption)

        if success:
            print("[명령어] 게시글 업로드 완료!")
            used_dir = media_dir / "used"
            used_dir.mkdir(exist_ok=True)
            try:
                Path(media_path).rename(used_dir / Path(media_path).name)
            except Exception:
                pass
        else:
            print("[명령어] 게시글 업로드 실패")

    elif cmd in ("!스토리", "!story"):
        print("[명령어] 스토리 업로드 준비 중...")

        media_dir = Path("assets/insta_posts")
        media_dir.mkdir(parents=True, exist_ok=True)
        images = list(media_dir.glob("*.png")) + list(media_dir.glob("*.jpg")) + list(media_dir.glob("*.jpeg"))

        if not images:
            await send_dm_reply("이미지 파일이 없어서 스토리를 올릴 수 없어!")
            return

        media_path = str(random.choice(images))
        print(f"[명령어] 이미지 선택 (스토리): {media_path}")
        success = await upload_story(media_path)
        if success:
            print("[명령어] 스토리 업로드 완료!")
            used_dir = media_dir / "used"
            used_dir.mkdir(exist_ok=True)
            try:
                Path(media_path).rename(used_dir / Path(media_path).name)
            except Exception:
                pass
        else:
            print("[명령어] 비디오 게시글 업로드 실패")

    elif cmd.startswith("!신규") or cmd.startswith("!new"):
        print("[명령어] 신규 게시글(캐러셀) 업로드 준비 중...")

        today_dir = Path("assets/insta_posts/today")
        today_dir.mkdir(parents=True, exist_ok=True)
        images = sorted(
            list(today_dir.glob("*.png")) + list(today_dir.glob("*.jpg")) + list(today_dir.glob("*.jpeg")),
            key=lambda f: f.name
        )

        if not images:
            await send_dm_reply("assets/insta_posts/today/ 폴더에 이미지가 없어!")
            return

        image_paths = [str(img) for img in images[:10]]
        print(f"[명령어] {len(image_paths)}장 선택: {[Path(p).name for p in image_paths]}")

        # "!신규 참조N 힌트" — N번째 게시글 캡션 참조 + 힌트
        import re as _cmd_re
        ref_match = _cmd_re.search(r'참조\s*(\d+)', cmd_text)

        # 힌트 추출
        hint_text_new = _cmd_re.sub(r'!신규|!new|참조\s*\d+', '', cmd_text).strip()
        if hint_text_new:
            print(f"[명령어] 힌트: {hint_text_new}")
        reference_caption = None
        if ref_match:
            ref_idx = int(ref_match.group(1))
            print(f"[명령어] {ref_idx}번 게시글 캡션 참조 시도...")
            try:
                profile_url = f"https://www.instagram.com/{config['username'].lower()}/"
                await page.goto(profile_url, wait_until="domcontentloaded")
                await human_delay(3, 5)

                ref_posts = page.locator('a[href*="/p/"], a[href*="/reel/"]')
                ref_count = await ref_posts.count()
                if ref_idx <= ref_count:
                    href = await ref_posts.nth(ref_idx - 1).get_attribute("href")
                    ref_url = href if href.startswith("http") else f"https://www.instagram.com{href}"
                    await page.goto(ref_url, wait_until="domcontentloaded")
                    await human_delay(3, 5)

                    ref_body = await page.inner_text("body")
                    ref_lines = [l.strip() for l in ref_body.split("\n") if l.strip()]
                    my_user = config.get("username", "").lower().strip("_")
                    skip_words = {"좋아요", "Like", "게시", "팔로우", "팔로잉", "인사이트 보기",
                                  "오리지널 오디오", "Original audio", "더 보기", "...",
                                  "아직 댓글이 없습니다.", "댓글 달기..."}
                    import re as _ref_cap_re
                    for ci, cl in enumerate(ref_lines):
                        if cl.lower().strip("_") == my_user:
                            for offset in range(1, 5):
                                if ci + offset >= len(ref_lines):
                                    break
                                cap = ref_lines[ci + offset]
                                if cap in skip_words or len(cap) < 5:
                                    continue
                                if cap.startswith("#") or cap.startswith("@"):
                                    continue
                                if _ref_cap_re.match(r'^\d+[주일시분초]', cap) or cap in ("방금", "어제"):
                                    continue
                                reference_caption = cap[:300]
                                break
                            break
                    if reference_caption:
                        print(f"[명령어] 참조 캡션: {reference_caption[:60]}...")
                    else:
                        print(f"[명령어] {ref_idx}번 게시글에서 캡션을 찾을 수 없음")
                else:
                    print(f"[명령어] 게시글 {ref_idx}번이 없음 (총 {ref_count}개)")
            except Exception as e:
                print(f"[명령어] 참조 캡션 가져오기 오류: {e}")

        # 힌트가 있으면 참조에 추가
        effective_ref_new = reference_caption
        if hint_text_new:
            hint_info = f"\n힌트: 이 미디어에는 '{hint_text_new}'이(가) 나와. 이 정보를 캡션에 자연스럽게 반영해줘."
            effective_ref_new = (effective_ref_new or "") + hint_info

        # 모든 이미지 분석 + 참조 캡션으로 AI 캡션 생성
        caption = ai_generate_caption_from_images(image_paths, effective_ref_new)
        success = await upload_post(image_paths, caption)

        if success:
            print("[명령어] 캐러셀 게시글 업로드 완료!")
            used_dir = today_dir / "used"
            used_dir.mkdir(exist_ok=True)
            for img_path in image_paths:
                try:
                    Path(img_path).rename(used_dir / Path(img_path).name)
                except Exception:
                    pass
        else:
            print("[명령어] 캐러셀 게시글 업로드 실패")

    elif cmd in ("!삭제", "!reset"):
        print(f"[명령어] {username}의 대화 기억 삭제 요청")
        if AI_AVAILABLE:
            # DM 보낸 사람의 user_id로 기억 삭제
            # insta_handle 파싱이 필요하므로 username 기반으로 삭제
            user_id = f"ig_{username}"
            success = ai_memory.forget_all(user_id)
            if success:
                await send_dm_reply("대화 기록을 모두 삭제했어요! 새로운 시작이에요 😊")
                print(f"[명령어] {username}의 기억 삭제 완료")
            else:
                await send_dm_reply("삭제 중 오류가 발생했어요 ㅠㅠ")
        else:
            await send_dm_reply("AI 모듈이 없어서 삭제할 수 없어요!")

    else:
        await send_dm_reply(f"사용 가능한 명령어: !게시글, !스토리, !신규, !삭제")


# ==================== DM 메시지 요청 수락 + 답장 ====================
async def check_and_accept_dm_requests():
    """DM 요청 탭에서 새 메시지 요청을 수락하고 바로 답장 (최대 3개)"""
    if not config.get("dm_enabled"):
        return

    try:
        await page.goto("https://www.instagram.com/direct/inbox/", wait_until="domcontentloaded")
        await human_delay(2, 3)
        await dismiss_popups(page)

        # 페이지에서 "Request" 텍스트가 있는지 먼저 확인
        body = await page.inner_text("body")
        if "Request" not in body and "요청" not in body:
            return

        # "Request (N)" 클릭 — JS로 정확히 찾기
        req_clicked = await page.evaluate("""() => {
            const els = document.querySelectorAll('a, span, div');
            for (const el of els) {
                const text = el.textContent.trim();
                if (/^Request\\s*\\(\\d+\\)$/.test(text) || /^요청\\s*\\(\\d+\\)$/.test(text)) {
                    el.click();
                    return text;
                }
            }
            return null;
        }""")

        if not req_clicked:
            # 셀렉터 폴백
            for sel in [
                'a:has-text("Request")', 'span:has-text("Request")',
                'a:has-text("요청")', 'span:has-text("요청")',
            ]:
                if await safe_click(page, sel, timeout=2000):
                    req_clicked = True
                    break

        if not req_clicked:
            return

        print(f"[DM 요청] 요청 탭 클릭: {req_clicked}")
        await human_delay(3, 5)

        # 요청 탭 URL 확인 — /direct/requests/ 로 이동해야 함
        current_url = page.url
        if "request" not in current_url.lower():
            # URL이 안 바뀌면 직접 요청 URL로 이동
            print("[DM 요청] 요청 탭 전환 안 됨, 직접 URL 이동...")
            await page.goto("https://www.instagram.com/direct/requests/", wait_until="domcontentloaded")
            await human_delay(3, 5)

        accepted = 0
        for _ in range(3):
            # 요청 목록에서 스레드 클릭 — 님 포함 텍스트를 가진 클릭 가능 요소
            thread_clicked = False

            # JS로 요청 스레드 찾아 클릭
            clicked_thread = await page.evaluate("""() => {
                // 모든 클릭 가능 요소에서 "님" 포함된 것 찾기
                const els = document.querySelectorAll('a, div[role="button"], div[role="listitem"], div[role="row"]');
                for (const el of els) {
                    const text = el.textContent || '';
                    const rect = el.getBoundingClientRect();
                    if (text.includes('님') && rect.height > 30 && rect.height < 120 && rect.y > 100) {
                        el.click();
                        return text.trim().slice(0, 30);
                    }
                }
                return null;
            }""")

            if clicked_thread:
                thread_clicked = True
            else:
                # 폴백: 페이지에서 "님" 텍스트 클릭
                for sel in [
                    'a:has-text("님")', 'div:has-text("님"):not(:has(div:has-text("님")))',
                    'span:has-text("님")',
                ]:
                    if await safe_click(page, sel, timeout=2000):
                        thread_clicked = True
                        break

            if not thread_clicked:
                break

            await human_delay(2, 3)

            # "수락" / "Accept" 버튼 클릭
            accept_clicked = await page.evaluate("""() => {
                const btns = document.querySelectorAll('button, div[role="button"]');
                for (const btn of btns) {
                    const text = btn.textContent.trim();
                    if (text === '수락' || text === 'Accept') {
                        btn.click();
                        return true;
                    }
                }
                return false;
            }""")

            if not accept_clicked:
                for sel in ['button:has-text("수락")', 'button:has-text("Accept")']:
                    if await safe_click(page, sel, timeout=3000):
                        accept_clicked = True
                        break

            if accept_clicked:
                accepted += 1
                print(f"[DM 요청] 메시지 요청 수락 #{accepted}")
                await human_delay(2, 3)

                # 수락 후 바로 답장: 대화 내용 읽기
                try:
                    import re as _req_re
                    conv_text = await page.inner_text("main")
                    conv_lines = [l.strip() for l in conv_text.split("\n") if l.strip()]

                    # 상대방 핸들 파싱 (DM 스레드 헤더 링크에서 추출)
                    req_username = "unknown"
                    try:
                        for sel in [
                            'main header a[role="link"]',
                            'main header a[href*="/"]',
                        ]:
                            try:
                                link = page.locator(sel).first
                                href = await link.get_attribute("href", timeout=2000)
                                if href and "/direct/" not in href and "/inbox" not in href:
                                    import re as _rq_re
                                    m = _rq_re.search(r'/([a-zA-Z0-9_.]+)/?$', href)
                                    if m and m.group(1) not in ('direct','inbox','accounts','explore','reels','stories','p'):
                                        req_username = m.group(1)
                                        print(f"[DM 요청] 상대 계정: @{req_username}")
                                        break
                            except Exception:
                                continue
                    except Exception:
                        pass

                    # 마지막 메시지 추출
                    skip_words = {"좋아요", "Like", "메시지 보내기", "보내기", "메시지 입력...",
                                  "Message...", "수락", "Accept", "삭제", "Delete", "차단", "Block",
                                  "방금", "어제", "Seen", "Sent", "Active now", "활동 중"}
                    last_msg = ""
                    for line in reversed(conv_lines):
                        if len(line) < 2 or line in skip_words:
                            continue
                        if _req_re.match(r'^\d+[시분초]', line) or _req_re.match(r'^오[전후]', line):
                            continue
                        if "확인한 시간" in line or "확인함" in line or "전송됨" in line:
                            continue
                        last_msg = line
                        break

                    if last_msg and not last_msg.startswith("["):
                        # 팔로우 확인: 내 프로필 → 팔로워 클릭 → 검색
                        req_is_follower = False
                        try:
                            await page.goto("https://www.instagram.com/__yunaai/", wait_until="domcontentloaded")
                            await human_delay(2, 3)
                            follower_link = page.locator('a[href*="/followers"]').first
                            await follower_link.click()
                            await human_delay(3, 5)
                            search_input = page.locator('[role="dialog"] input').first
                            await search_input.wait_for(state="visible", timeout=5000)
                            await search_input.click()
                            await human_delay(1, 2)
                            await search_input.fill(req_username)
                            await human_delay(2, 3)
                            dialog_text = await page.inner_text('[role="dialog"]')
                            if req_username.lower() in dialog_text.lower():
                                req_is_follower = True
                                print(f"[DM 요청] @{req_username} → 내 팔로워 목록에 존재!")
                            else:
                                print(f"[DM 요청] @{req_username} → 내 팔로워 목록에 없음")
                        except Exception as e:
                            print(f"[DM 요청] 팔로워 검색 오류: {e}")
                            req_is_follower = True

                        if not req_is_follower:
                            print(f"[DM 요청] @{req_username} 미팔로우 — 수락만 하고 답장 스킵")
                        else:
                            print(f"[DM 요청] @{req_username}: {last_msg[:50]}")
                            recent_caps = _recent_captions_cache.get("captions", [])
                            reply = ai_respond(f"ig_{req_username}", req_username, last_msg, recent_captions=recent_caps)
                            if reply:
                                await send_dm_reply(reply)
                                record_action()
                                print(f"[DM 요청] -> @{req_username}: {reply[:50]}...")
                                await human_delay(5, 10)
                except Exception as e:
                    print(f"[DM 요청] 답장 오류: {e}")

                # 요청 목록으로 돌아가기
                await page.go_back()
                await human_delay(2, 3)
            else:
                break

        if accepted > 0:
            print(f"[DM 요청] 총 {accepted}개 요청 수락+답장 완료")

    except Exception as e:
        print(f"[DM 요청] 오류: {e}")


# ==================== DM 자동 답장 ====================
async def check_and_reply_dms():
    """DM inbox 확인 후 새 메시지에 AI 답장"""
    global last_seen_dm

    if not config.get("dm_enabled"):
        return

    try:
        await page.goto("https://www.instagram.com/direct/inbox/", wait_until="domcontentloaded")
        await human_delay(3, 5)
        await dismiss_popups(page)

        # "주요" 탭이 있으면 클릭
        await safe_click(page, 'a:has-text("주요")', timeout=2000)
        await safe_click(page, 'a:has-text("Primary")', timeout=2000)
        await human_delay(2, 3)

        print(f"[DM] 현재 URL: {page.url}")

        # 페이지 텍스트에서 읽지 않은 스레드 파싱
        body_text = await page.inner_text("body")
        lines = body_text.split("\n")

        # "님"과 "Unread"가 가까이 있는 패턴 찾기
        unread_threads = []
        for i, line in enumerate(lines):
            if "Unread" in line:
                # 앞쪽 라인에서 "님" 찾기
                context = " ".join(lines[max(0, i-5):i+1])
                if "님" in context:
                    # 사용자 이름 추출 (X님 패턴)
                    import re
                    match = re.search(r'(\S+)님', context)
                    username = match.group(1) if match else "unknown"
                    # 메시지 미리보기 추출
                    preview = ""
                    for l in lines[max(0, i-3):i]:
                        l = l.strip()
                        if l and "님" not in l and "Unread" not in l and len(l) > 1:
                            if "분" not in l and "시간" not in l and "메모" not in l:
                                preview = l
                    unread_threads.append({"username": username, "preview": preview})

        if not unread_threads:
            return

        print(f"[DM] 읽지 않은 스레드: {len(unread_threads)}개")

        for thread_info in unread_threads[:3]:
            username = thread_info["username"]
            preview = thread_info["preview"]

            if not check_rate_limit():
                print("[제한] 시간당 액션 한도 초과")
                break

            try:
                # 사용자 이름으로 스레드 클릭
                thread_link = page.get_by_text(f"{username}님").first
                await thread_link.click()
                await human_delay(3, 5)

                # 스레드 헤더에서 실제 인스타 아이디 파싱
                insta_handle = username
                try:
                    for sel in [
                        'main header a[role="link"]',
                        'main header a[href*="/"]',
                        f'a:has-text("{username}")',
                    ]:
                        try:
                            link = page.locator(sel).first
                            href = await link.get_attribute("href", timeout=2000)
                            if href and "/direct/" not in href and "/inbox" not in href:
                                import re as _dm_re
                                m = _dm_re.search(r'/([a-zA-Z0-9_.]+)/?$', href)
                                if m and m.group(1) not in ('direct','inbox','accounts','explore','reels','stories','p'):
                                    insta_handle = m.group(1)
                                    print(f"[DM] 상대 계정: @{insta_handle} (표시명: {username})")
                                    break
                        except Exception:
                            continue
                except Exception:
                    pass

                # 팔로우 확인: 내 프로필 → 팔로워 클릭 → 검색
                is_follower = False
                try:
                    # 1) 내 프로필 페이지로 이동 (팔로워 URL 직접 사용)
                    await page.goto("https://www.instagram.com/__yunaai/", wait_until="domcontentloaded")
                    await human_delay(2, 3)

                    # 2) "팔로워" 링크 클릭 (href에 followers 포함하는 링크)
                    follower_link = page.locator('a[href*="/followers"]').first
                    await follower_link.click()
                    await human_delay(3, 5)
                    print(f"[DM] 팔로워 다이얼로그 열기 시도...")

                    # 3) 다이얼로그 내 검색창 찾기
                    search_input = page.locator('[role="dialog"] input').first
                    await search_input.wait_for(state="visible", timeout=5000)
                    await search_input.click()
                    await human_delay(1, 2)
                    await search_input.fill(insta_handle)
                    await human_delay(2, 3)

                    # 4) 검색 결과 확인
                    dialog_text = await page.inner_text('[role="dialog"]')
                    if insta_handle.lower() in dialog_text.lower():
                        is_follower = True
                        print(f"[DM] @{insta_handle} → 내 팔로워 목록에 존재!")
                    else:
                        print(f"[DM] @{insta_handle} → 내 팔로워 목록에 없음")
                        sample = dialog_text[:200].replace('\n', ' | ')
                        print(f"[DM-DEBUG] 다이얼로그: {sample}")
                except Exception as e:
                    print(f"[DM] 팔로워 검색 오류: {e} — 답장 진행")
                    is_follower = True

                if not is_follower:
                    print(f"[DM] @{insta_handle} 미팔로우 — 답장 스킵")
                    await page.goto("https://www.instagram.com/direct/inbox/", wait_until="domcontentloaded")
                    await human_delay(2, 3)
                    continue

                # DM 스레드로 복귀
                await page.goto("https://www.instagram.com/direct/inbox/", wait_until="domcontentloaded")
                await human_delay(2, 3)
                thread_link = page.get_by_text(f"{username}님").first
                await thread_link.click()
                await human_delay(3, 5)

                # 대화 내에서 마지막 메시지 읽기
                conv_text = await page.inner_text("main")
                conv_lines = [l.strip() for l in conv_text.split("\n") if l.strip()]

                # 타임스탬프, UI 텍스트 제외하고 마지막 실제 메시지 찾기
                skip_words = {"좋아요", "Like", "메시지 보내기", "보내기", "Unread", "메시지를 입력하세요",
                              "내 메시지", username + "님", "메시지 입력...", "메시지 입력",
                              "Message...", "Message", "Type a message", "Type a message...",
                              username + "님이 보낸 메시지", "48_23120", "오디오 통화", "영상 통화",
                              "Audio call", "Video call", "정보", "Info",
                              "방금", "확인한 시간: 방금", "확인함", "전송됨", "Seen", "Sent",
                              "Active now", "활동 중", "어제", "1일", "님에게 답장"}
                recent_msgs = []
                for line in reversed(conv_lines):
                    if len(line) < 1 or line in skip_words:
                        continue
                    if re.match(r'^\d+[시분초]', line) or re.match(r'^오[전후]', line):
                        continue
                    if "사진과 메시지를" in line or "노래를 공유" in line:
                        continue
                    if "입력..." in line or "메시지 입력" in line or "Type a message" in line:
                        continue
                    if line.endswith("님이 보낸 메시지"):
                        continue
                    if "확인한 시간" in line or "확인함" in line or "전송됨" in line:
                        continue
                    if line in ("방금", "어제", "Seen", "Sent", "Active now", "활동 중"):
                        continue
                    if line.startswith("[댓글]") or line.startswith("[DM]") or line.startswith("[명령어]") or line.startswith("[스토리]") or line.startswith("[게시글]"):
                        continue
                    recent_msgs.append(line)
                    if len(recent_msgs) >= 5:
                        break

                recent_msgs.reverse()
                last_msg_text = " / ".join(recent_msgs) if recent_msgs else ""

                if not last_msg_text:
                    last_msg_text = preview or "안녕"

                # 이미 처리한 메시지면 스킵 (실제 메시지 기반 중복 체크)
                msg_key = f"{insta_handle}:{last_msg_text[:40]}"
                if msg_key in last_seen_dm:
                    continue
                last_seen_dm[msg_key] = time.time()
                # 오래된 키 정리
                if len(last_seen_dm) > 200:
                    oldest = sorted(last_seen_dm, key=last_seen_dm.get)[:100]
                    for k in oldest:
                        del last_seen_dm[k]

                print(f"[DM 수신] @{insta_handle}({username}): {last_msg_text[:60]}")

                # 명령어 처리
                if last_msg_text.strip().startswith("!"):
                    await handle_dm_command(last_msg_text.strip(), username)
                    continue

                # 최근 게시글 캡션 가져오기 (DM 맥락용, 10분 캐시)
                recent_caps = _recent_captions_cache.get("captions", [])

                # 일반 메시지 — AI 응답 생성 (인스타 핸들을 user_id로, 표시명을 username으로)
                reply = ai_respond(f"ig_{insta_handle}", username, last_msg_text, recent_captions=recent_caps)
                if not reply:
                    print(f"[DM] AI 응답 없음, 스킵")
                    continue

                delay = random.uniform(config["reply_delay_min"], config["reply_delay_max"])
                await asyncio.sleep(delay)

                await send_dm_reply(reply)

                record_action()
                print(f"[DM 발송] -> @{insta_handle}({username}): {reply[:60]}...")
                await human_delay(10, 30)

                # inbox로 돌아가기
                await page.goto("https://www.instagram.com/direct/inbox/", wait_until="domcontentloaded")
                await human_delay(2, 3)

            except Exception as e:
                print(f"[DM] 스레드 처리 오류: {e}")
                continue

    except Exception as e:
        print(f"[DM] 전체 오류: {e}")


# ==================== 댓글 좋아요/답글 ====================
async def check_and_reply_comments():
    """내 프로필의 최근 게시글 댓글 확인 → '좋아요' 댓글이면 하트, 그 외엔 AI 답글"""
    global last_seen_notif

    if not config.get("comment_reply_enabled"):
        return

    try:
        # 내 프로필로 이동
        profile_url = f"https://www.instagram.com/{config['username'].lower()}/"
        await page.goto(profile_url, wait_until="domcontentloaded")
        await human_delay(3, 5)

        # 최근 게시글 찾기 — 이미지 게시물(/p/)과 릴스(/reel/) 모두 포함
        posts = page.locator('a[href*="/p/"], a[href*="/reel/"]')
        post_count = await posts.count()
        print(f"[댓글] 프로필 게시글: {post_count}개")

        if post_count == 0:
            return

        # 게시글 URL 목록 수집
        post_urls = []
        for pi in range(min(post_count, 5)):
            try:
                href = await posts.nth(pi).get_attribute("href")
                if href:
                    url = href if href.startswith("http") else f"https://www.instagram.com{href}"
                    if url not in post_urls:
                        post_urls.append(url)
            except Exception:
                continue

        # 최근 게시글들 확인 (최대 5개)
        for p_idx, post_url in enumerate(post_urls):
            try:
                # 게시글 페이지로 직접 이동 (모달 대신 전체 페이지로 열기)
                await page.goto(post_url, wait_until="domcontentloaded")
                await human_delay(3, 5)

                # 게시글 페이지 텍스트 파싱
                body_text = await page.inner_text("body")
                lines = [l.strip() for l in body_text.split("\n") if l.strip()]
                print(f"[댓글] 게시글 #{p_idx+1} 확인 중... ({post_url})")

                # 게시글 캡션 추출
                post_caption = ""
                my_user = config.get("username", "").lower().strip("_")
                skip_words = {"좋아요", "Like", "게시", "팔로우", "팔로잉", "인사이트 보기",
                              "오리지널 오디오", "Original audio", "더 보기", "..."}
                for ci, cl in enumerate(lines):
                    if cl.lower().strip("_") == my_user:
                        # 이름 이후 줄들을 확인해서 긴 텍스트를 캡션으로 추출
                        for offset in range(1, 5):
                            if ci + offset >= len(lines):
                                break
                            cap = lines[ci + offset]
                            if cap in skip_words or cap.lower().strip("_") == my_user:
                                continue
                            if len(cap) < 5:
                                continue
                            if cap.startswith("#") or cap.startswith("@"):
                                continue
                            import re as _cap_re
                            if _cap_re.match(r'^\d+[주일시분초]', cap) or cap in ("방금", "어제"):
                                continue
                            post_caption = cap[:200]
                            break
                        break
                if post_caption:
                    print(f"[댓글] 게시글 캡션: {post_caption[:60]}...")
                    # DM 맥락용 캡션 캐시에 추가
                    if post_caption not in _recent_captions_cache.get("captions", []):
                        _recent_captions_cache.setdefault("captions", []).append(post_caption)

                # "댓글 모두 보기" 버튼 클릭 (정확한 텍스트만 매칭)
                await safe_click(page, 'span:has-text("댓글 모두 보기")', timeout=3000)
                await safe_click(page, 'button:has-text("댓글 모두 보기")', timeout=2000)
                await safe_click(page, 'a:has-text("댓글 모두 보기")', timeout=2000)
                await safe_click(page, 'span:has-text("View all comments")', timeout=2000)
                await safe_click(page, 'a:has-text("View all comments")', timeout=2000)
                await human_delay(2, 3)

                # 공유 팝업이 열렸으면 닫기
                await safe_click(page, '[aria-label="닫기"]', timeout=1000)
                await safe_click(page, '[aria-label="Close"]', timeout=1000)

                # 댓글 로드 후 다시 텍스트 파싱
                body_text = await page.inner_text("body")
                lines = [l.strip() for l in body_text.split("\n") if l.strip()]

                # 댓글 찾기: "답글 달기"가 포함된 라인 기준으로 위쪽에서 댓글+작성자 추출
                # 실제 구조: [작성자] [댓글내용] [N분답글 달기] [시간]
                import re
                found_comments = []
                # "답글 달기" / "Reply" 버튼 요소 수집 (대댓글용)
                reply_buttons = page.locator('button:has-text("답글 달기"), button:has-text("Reply"), span:has-text("답글 달기")')
                reply_btn_count = await reply_buttons.count()
                reply_btn_idx = 0

                for i, line in enumerate(lines):
                    if "답글 달기" in line or "Reply" in line:
                        # 이 라인 위에서 댓글 내용과 작성자 찾기
                        comment_text = ""
                        commenter = ""
                        for j in range(i-1, max(i-4, -1), -1):
                            candidate = lines[j]
                            if candidate in ("Like", config["username"], "게시"):
                                continue
                            if candidate == "좋아요" and not comment_text:
                                if j > 0 and lines[j-1] not in ("가장 먼저 좋아요를 눌러보세요", config["username"], "게시"):
                                    comment_text = candidate
                                    continue
                                else:
                                    continue
                            if candidate.startswith("가장 먼저") or candidate.startswith("인사이트"):
                                continue
                            if re.match(r'^\d+[주일시분초]', candidate) or candidate in ("방금", "어제"):
                                continue
                            if candidate.startswith("#"):
                                continue
                            if not comment_text:
                                comment_text = candidate
                            elif not commenter:
                                commenter = candidate
                                break

                        if comment_text and commenter and commenter != config["username"]:
                            found_comments.append({
                                "commenter": commenter,
                                "text": comment_text,
                                "reply_btn_idx": reply_btn_idx
                            })
                        reply_btn_idx += 1

                print(f"[댓글] 발견된 댓글: {len(found_comments)}개")

                for comment in found_comments:
                    commenter = comment["commenter"]
                    comment_text = comment["text"]
                    notif_key = f"{commenter}:{comment_text[:30]}"

                    if notif_key in last_seen_notif:
                        continue
                    last_seen_notif.add(notif_key)
                    _save_seen_notifs(last_seen_notif)

                    # 본인 계정 댓글 무시
                    my_username = config.get("username", "").lower().strip()
                    if commenter.lower().strip() in (my_username, my_username.lstrip("_"), my_username.replace(".", "")):
                        continue

                    if not check_rate_limit():
                        break

                    print(f"[댓글] 새 댓글 — {commenter}: {comment_text[:40]}")

                    try:
                        positive_keywords = ["좋아요", "좋아", "이쁘다", "예쁘다", "예뻐", "이뻐", "멋있다", "멋져",
                                             "대박", "최고", "짱", "굿", "맛있겠다", "맛있어", "맛있다",
                                             "부럽", "부러워", "멋지다", "멋있어", "이쁘네", "예쁘네",
                                             "좋다", "좋네", "사랑", "응원", "화이팅", "파이팅",
                                             "ㅋㅋ", "ㅎㅎ", "ㅠㅠ", "와", "우와", "오", "헐",
                                             "cute", "nice", "good", "great", "love", "beautiful", "amazing", "wow"]
                        is_positive = any(kw in comment_text.strip().lower() for kw in positive_keywords)

                        # 모든 댓글에 AI 대댓글 생성 (긍정이면 짧은 감사, 일반이면 맥락 답변)
                        if post_caption:
                            context_msg = f"[내 게시글 캡션: {post_caption}]\n댓글: {comment_text}"
                        else:
                            context_msg = comment_text

                        if is_positive:
                            context_msg += "\n(이 댓글은 칭찬/긍정 반응이야. 감사 인사를 1문장으로 짧고 따뜻하게 해줘. 이모지 1개 포함.)"

                        reply_content = ai_respond(commenter, commenter, context_msg)
                        if not reply_content:
                            continue

                        # "답글 달기" 버튼 클릭으로 대댓글 모드 진입
                        btn_idx = comment.get("reply_btn_idx", -1)
                        reply_mode = False
                        if 0 <= btn_idx < reply_btn_count:
                            try:
                                btn = reply_buttons.nth(btn_idx)
                                await btn.click()
                                await human_delay(1, 2)
                                reply_mode = True
                                print(f"[댓글] 답글 달기 버튼 클릭 성공 (idx:{btn_idx})")
                            except Exception as e:
                                print(f"[댓글] 답글 달기 버튼 클릭 실패: {e}")

                        # 댓글 입력칸 찾기
                        comment_input = page.locator('[aria-label="댓글 달기..."], [aria-label="Add a comment..."], [placeholder="댓글 달기..."], [placeholder="Add a comment..."], textarea').first
                        if await comment_input.count() > 0:
                            await comment_input.click()
                            await human_delay(0.5, 1)

                            # 답글 모드면 @멘션이 자동 삽입되어 있음
                            if reply_mode:
                                await human_delay(0.5, 1)
                                await page.keyboard.press("End")
                                await human_delay(0.3, 0.5)
                                await page.evaluate("""(text) => {
                                    document.execCommand('insertText', false, ' ' + text);
                                }""", reply_content[:150])
                            else:
                                await page.evaluate("""(text) => {
                                    const el = document.activeElement;
                                    if (el) { el.focus(); document.execCommand('insertText', false, text); }
                                }""", f"@{commenter} {reply_content[:150]}")

                            await human_delay(1, 2)

                            # 게시 버튼
                            posted = False
                            for sel in ['div[role="button"]:has-text("게시")', 'button:has-text("게시")', 'div[role="button"]:has-text("Post")']:
                                if await safe_click(page, sel, timeout=3000):
                                    posted = True
                                    break
                            if not posted:
                                await page.keyboard.press("Enter")

                            await human_delay(2, 3)
                            record_action()
                            print(f"[댓글] {commenter}에게 대댓글: {reply_content[:40]}...")
                            await human_delay(30, 60)
                        else:
                            print(f"[댓글] 댓글 입력칸 못 찾음")

                    except Exception as e:
                        print(f"[댓글] 처리 오류: {e}")

                # 게시글 닫기
                await safe_click(page, '[aria-label="닫기"], [aria-label="Close"]', timeout=3000)
                await human_delay(1, 2)

            except Exception as e:
                print(f"[댓글] 게시글 #{p_idx+1} 오류: {e}")
                continue

    except Exception as e:
        print(f"[댓글] 전체 오류: {e}")


# ==================== 게시글 업로드 ====================
async def upload_post(image_path, caption: str):
    """이미지/비디오 게시글 업로드. image_path는 str(단일) 또는 list(다중 캐러셀)"""
    try:
        await page.goto("https://www.instagram.com/", wait_until="domcontentloaded")
        await human_delay(3, 5)

        # "새 게시물" 버튼 — 여러 셀렉터 시도
        new_post_clicked = False
        for selector in [
            'a:has-text("만들기")',
            'a:has-text("Create")',
            '[aria-label="새 게시물"]',
            '[aria-label="New post"]',
            '[aria-label="만들기"]',
            '[aria-label="Create"]',
            'span:has-text("만들기")',
            'span:has-text("Create")',
        ]:
            if await safe_click(page, selector, timeout=3000):
                new_post_clicked = True
                print(f"[게시글] '새 게시물' 클릭 성공: {selector}")
                break

        if not new_post_clicked:
            print("[게시글] '새 게시물' 버튼을 찾을 수 없습니다")
            return False

        await human_delay(2, 4)

        # "게시물" 옵션 선택 (만들기 메뉴에서)
        await safe_click(page, 'button:has-text("게시물")', timeout=3000)
        await safe_click(page, 'button:has-text("Post")', timeout=2000)
        await human_delay(2, 3)

        # 파일 업로드 — file input 또는 "컴퓨터에서 선택" 버튼
        # image_path가 리스트면 다중 파일(캐러셀), 문자열이면 단일 파일
        files_to_upload = image_path if isinstance(image_path, list) else [image_path]

        file_input = page.locator('input[type="file"]').first
        if await file_input.count() > 0:
            await file_input.set_input_files(files_to_upload)
        else:
            await safe_click(page, 'button:has-text("컴퓨터에서 선택")', timeout=5000)
            await safe_click(page, 'button:has-text("Select from computer")', timeout=3000)
            await human_delay(1, 2)
            file_input = page.locator('input[type="file"]').first
            await file_input.set_input_files(files_to_upload)

        await human_delay(3, 5)
        file_count = len(files_to_upload)
        print(f"[게시글] 파일 업로드 완료 ({file_count}개)")

        # 릴스 안내 팝업 ("이제 동영상 게시물이 릴스로 공유됩니다") 닫기
        for sel in ['button:has-text("확인")', 'button:has-text("OK")', 'button:has-text("Got it")']:
            if await safe_click(page, sel, timeout=3000):
                print("[게시글] 릴스 안내 팝업 확인")
                await human_delay(1, 2)
                break

        # 크롭 단계: 비율을 원본으로 변경 (1:1 잘림 방지)
        try:
            # 비율 변경 아이콘 클릭 (왼쪽 하단의 확대/축소 아이콘)
            for sel in [
                '[aria-label="자르기 선택"]', '[aria-label="Select crop"]',
                '[aria-label="자르기"]', '[aria-label="Crop"]',
                'svg[aria-label="자르기 선택"]', 'svg[aria-label="Select crop"]',
            ]:
                if await safe_click(page, sel, timeout=2000):
                    print("[게시글] 크롭 비율 메뉴 열기")
                    await human_delay(1, 2)
                    # "원본" 비율 선택
                    for ratio_sel in [
                        'svg[aria-label="사진 윤곽선 아이콘"]',
                        'svg[aria-label="Photo outline icon"]',
                        ':has-text("원본")',
                        ':has-text("Original")',
                    ]:
                        if await safe_click(page, ratio_sel, timeout=2000):
                            print("[게시글] 원본 비율 선택")
                            await human_delay(1, 2)
                            break
                    break
        except Exception:
            pass

        # "다음" 버튼 (크롭 단계) — 여러 방법 시도
        print("[게시글] 크롭 단계 '다음' 클릭...")
        next_clicked = False
        for selector in [
            'div[role="button"]:has-text("다음")',
            'button:has-text("다음")',
            'div:has-text("다음"):not(:has(div:has-text("다음")))',
            '[role="button"]:has-text("Next")',
            'button:has-text("Next")',
        ]:
            if await safe_click(page, selector, timeout=3000):
                next_clicked = True
                print(f"[게시글] 크롭 '다음' 클릭: {selector}")
                break
        if not next_clicked:
            body = await page.inner_text("body")
            print(f"[게시글] '다음' 버튼 못 찾음. 페이지: {body[:150]}")
        await human_delay(3, 5)

        # "다음" 버튼 (필터 단계)
        print("[게시글] 필터 단계 '다음' 클릭...")
        for selector in [
            'div[role="button"]:has-text("다음")',
            'button:has-text("다음")',
            'div:has-text("다음"):not(:has(div:has-text("다음")))',
            '[role="button"]:has-text("Next")',
            'button:has-text("Next")',
        ]:
            if await safe_click(page, selector, timeout=3000):
                print(f"[게시글] 필터 '다음' 클릭: {selector}")
                break
        await human_delay(3, 5)

        # 캡션 입력
        print("[게시글] 캡션 입력 중...")
        caption_input = None
        for selector in [
            '[aria-label="문구를 입력하세요..."]',
            '[aria-label="Write a caption..."]',
            '[aria-label*="문구"]',
            '[aria-label*="caption"]',
            'div[role="textbox"][contenteditable="true"]',
            '[contenteditable="true"]',
        ]:
            loc = page.locator(selector).first
            if await loc.count() > 0:
                caption_input = loc
                print(f"[게시글] 캡션 입력칸 발견: {selector}")
                break

        if not caption_input:
            body = await page.inner_text("body")
            print(f"[게시글] 캡션 입력칸 못 찾음. 페이지: {body[:150]}")
            return False

        await caption_input.click()
        await human_delay(0.5, 1)

        # React 호환 입력: DataTransfer + paste 이벤트 시뮬레이션
        await page.evaluate("""(text) => {
            const el = document.querySelector('[aria-label="문구를 입력하세요..."], [aria-label="Write a caption..."], [contenteditable="true"]');
            if (!el) return;
            el.focus();
            const dt = new DataTransfer();
            dt.setData('text/plain', text);
            const pasteEvent = new ClipboardEvent('paste', {
                clipboardData: dt,
                bubbles: true,
                cancelable: true
            });
            el.dispatchEvent(pasteEvent);
        }""", caption)
        await human_delay(2, 3)

        # paste 이벤트가 안 먹혔으면 keyboard.type 폴백
        input_check = await caption_input.inner_text()
        if not input_check or len(input_check.strip()) < 3:
            print("[게시글] paste 이벤트 실패, keyboard.type 폴백...")
            await caption_input.click()
            await human_delay(0.3, 0.5)
            await page.keyboard.type(caption, delay=10)
            await human_delay(1, 2)

        # 캡션 확정: 입력칸에서 포커스 해제 (Tab으로 다음 요소로 이동)
        await page.keyboard.press("Tab")
        await human_delay(1, 2)

        # "공유" 버튼
        print(f"[게시글] 캡션 입력 완료: {caption[:40]}...")
        print("[게시글] 공유 클릭...")

        # 공유 버튼이 활성화될 때까지 대기 (비디오 인코딩 시 비활성 상태일 수 있음)
        # 혹시 공유 팝업이 열려있으면 먼저 닫기
        await safe_click(page, 'div[role="dialog"] svg[aria-label="닫기"]', timeout=1000)
        await safe_click(page, 'div[role="dialog"] button:has-text("X")', timeout=1000)

        share_clicked = False
        for attempt in range(5):
            # JS로 헤더 영역(y < 200)의 "공유하기" 버튼만 클릭
            clicked = await page.evaluate("""() => {
                const btns = document.querySelectorAll('div[role="button"]');
                for (const btn of btns) {
                    const text = btn.textContent.trim();
                    if (text === '공유하기' || text === 'Share') {
                        const rect = btn.getBoundingClientRect();
                        // 헤더 상단의 공유하기만 (y < 200, 넓이가 작은 텍스트 버튼)
                        if (rect.y < 200 && rect.width < 150) {
                            btn.click();
                            return {text: text, x: Math.round(rect.x), y: Math.round(rect.y)};
                        }
                    }
                }
                return null;
            }""")
            if clicked:
                share_clicked = True
                print(f"[게시글] 공유 JS 클릭 성공: {clicked}")
                break

            # Playwright 셀렉터 시도
            if not share_clicked:
                for selector in [
                    'div[role="button"]:has-text("공유하기")',
                    'button:has-text("공유하기")',
                ]:
                    if await safe_click(page, selector, timeout=2000):
                        share_clicked = True
                        print(f"[게시글] 공유 셀렉터 클릭: {selector}")
                        break

            if share_clicked:
                break
            if attempt < 4:
                print(f"[게시글] 공유 버튼 대기 중... ({attempt+1}/5)")
                await human_delay(3, 5)

        # 공유 팝업이 열렸으면 닫고 재시도
        if not share_clicked:
            await safe_click(page, '[aria-label="닫기"]', timeout=1000)
            await safe_click(page, '[aria-label="Close"]', timeout=1000)
            await human_delay(1, 2)

            body = await page.inner_text("body")
            short = [l.strip() for l in body.split("\n") if l.strip() and len(l.strip()) < 20][:15]
            print(f"[게시글] 공유 버튼 못 찾음. 페이지: {short}")
            return False

        # 비디오는 서버 업로드/인코딩이 오래 걸리므로 완료 확인까지 대기
        first_file = files_to_upload[0] if files_to_upload else ""
        is_video = first_file.lower().endswith((".mp4", ".mov", ".avi"))
        if is_video:
            print("[게시글] 비디오 업로드 대기 중 (최대 2분)...")
            for attempt in range(24):
                await human_delay(5, 5)
                body_text = await page.inner_text("body")
                # 업로드 완료 시 "게시물이 공유되었습니다" 또는 피드로 이동
                if "공유되었습니다" in body_text or "shared" in body_text.lower():
                    print(f"[게시글] 업로드 완료 확인!")
                    break
                # 게시글 생성 다이얼로그가 닫혔으면 완료
                dialog = page.locator('div[role="dialog"]')
                if await dialog.count() == 0:
                    print(f"[게시글] 다이얼로그 닫힘 — 업로드 완료 추정")
                    break
                if attempt % 4 == 3:
                    print(f"[게시글] 아직 업로드 중... ({(attempt+1)*5}초)")
        else:
            await human_delay(8, 12)

        record_action()
        print(f"[게시글] 업로드 완료: {caption[:40]}...")
        return True

    except Exception as e:
        print(f"[게시글] 업로드 오류: {e}")
        return False


# ==================== 스토리 업로드 (모바일 에뮬레이션) ====================
MOBILE_UA = "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"


async def upload_story(media_path: str):
    """기존 페이지를 일시적으로 모바일 모드로 전환하여 스토리 업로드"""
    is_video = media_path.lower().endswith((".mp4", ".mov", ".avi"))
    try:
        # 기존 page에 CDP 세션 연결 후 모바일 에뮬레이션
        cdp = await page.context.new_cdp_session(page)
        await cdp.send("Emulation.setUserAgentOverride", {
            "userAgent": MOBILE_UA,
            "platform": "iPhone",
        })
        await cdp.send("Emulation.setDeviceMetricsOverride", {
            "width": 414,
            "height": 896,
            "deviceScaleFactor": 3,
            "mobile": True,
            "screenOrientation": {"type": "portraitPrimary", "angle": 0},
        })
        await cdp.send("Emulation.setTouchEmulationEnabled", {"enabled": True})

        print("[스토리] 모바일 모드 전환 후 인스타 접속 중...")
        await page.goto("https://www.instagram.com/", wait_until="domcontentloaded")
        await human_delay(4, 6)

        # 모바일 인스타: "+" 아이콘 클릭 -> "스토리" 선택
        story_entry = False

        # 1) "+" 아이콘 찾기 (우상단, 홈/알림 아이콘이 아닌 것)
        plus_clicked = False

        # 셀렉터로 시도
        for sel in [
            '[aria-label="새 게시물"]', '[aria-label="New post"]',
            '[aria-label="만들기"]', '[aria-label="Create"]',
            'a[href="/create/style/"]', 'a[href="/create/select/"]',
        ]:
            if await safe_click(page, sel, timeout=2000):
                plus_clicked = True
                print(f"[스토리] '+' 셀렉터 클릭: {sel}")
                break

        # 셀렉터 실패 시 JS로 우상단 요소 찾아서 좌표 클릭
        if not plus_clicked:
            plus_elements = await page.evaluate("""() => {
                const skip = ['Instagram', '홈', 'Home', '알림', 'Notifications', '검색', 'Search', '아래쪽 V자형 아이콘'];
                const results = [];
                document.querySelectorAll('a, button, [role="button"], svg').forEach(el => {
                    const rect = el.getBoundingClientRect();
                    const aria = el.getAttribute('aria-label') || '';
                    // 우상단 영역 (x > 화면 절반, y < 50)
                    if (rect.top < 50 && rect.x > 200 && rect.width > 15 && rect.width < 60 && !skip.includes(aria)) {
                        results.push({
                            tag: el.tagName, aria: aria,
                            x: Math.round(rect.x), y: Math.round(rect.y),
                            w: Math.round(rect.width), h: Math.round(rect.height)
                        });
                    }
                });
                return results;
            }""")
            for elem in plus_elements:
                cx = elem["x"] + elem["w"] // 2
                cy = elem["y"] + elem["h"] // 2
                await page.mouse.click(cx, cy)
                plus_clicked = True
                print(f"[스토리] '+' 좌표 클릭: ({cx},{cy}) {elem['tag']} aria='{elem['aria']}'")
                break

        if not plus_clicked:
            print("[스토리] '+' 아이콘을 찾을 수 없음")
            return False

        await human_delay(2, 3)

        # 2) "스토리" 클릭 시 파일 선택 대화상자가 열리므로, 미리 가로채기 설정
        story_sel = None
        for sel in [
            'span:has-text("스토리")', 'button:has-text("스토리")',
            'a:has-text("스토리")', ':text("스토리")',
            'span:has-text("Story")', 'button:has-text("Story")',
            'a:has-text("Story")',
        ]:
            try:
                el = page.locator(sel).first
                if await el.is_visible(timeout=2000):
                    story_sel = sel
                    break
            except Exception:
                continue

        if not story_sel:
            print("[스토리] '스토리' 메뉴를 찾을 수 없음")
            return False

        # 파일 입력의 accept 속성을 수정해서 비디오도 허용
        await page.evaluate("""() => {
            document.querySelectorAll('input[type="file"]').forEach(el => {
                el.setAttribute('accept', 'image/*,video/*,video/mp4,video/quicktime');
            });
        }""")

        # file_chooser 이벤트를 기다리면서 "스토리" 클릭 (파일 대화상자 가로채기)
        async with page.expect_file_chooser(timeout=15000) as fc_info:
            await page.locator(story_sel).first.click()
            print(f"[스토리] '스토리' 클릭 + 파일선택 대기: {story_sel}")

        file_chooser = await fc_info.value
        await file_chooser.set_files(media_path)
        story_entry = True
        print(f"[스토리] 파일 업로드 완료: {media_path}")

        # 페이지가 /create/story/로 이동했는지 확인
        await human_delay(3, 5)
        if "/create/story" not in page.url:
            print(f"[스토리] 에디터 미진입 (URL: {page.url}), 파일이 거부된 듯")
            return False

        if is_video:
            print("[스토리] 비디오 인코딩 대기...")
            await human_delay(25, 35)
        else:
            print("[스토리] 이미지 로딩 대기...")
            await human_delay(8, 12)

        # 이미지 맞춤: 화면 중앙 더블클릭으로 fit-to-screen 전환 시도
        try:
            await page.mouse.dblclick(207, 448)
            await human_delay(1, 2)
            print("[스토리] 이미지 맞춤 시도 (더블클릭)")
        except Exception:
            pass

        # 에디터가 로드될 때까지 대기 + URL 기반 확인
        print(f"[스토리] 현재 URL: {page.url}")

        # /create/story/ 페이지에서 공유 버튼이 나올 때까지 대기
        for attempt in range(8):
            all_text = await page.inner_text("body")
            if "공유" in all_text or "Share" in all_text or "내 스토리" in all_text:
                break
            await human_delay(3, 4)

        # 텍스트 오버레이 시도 (실패해도 무시)
        try:
            text_btn = page.locator('[aria-label="텍스트"], [aria-label="Text"], button:has-text("Aa")').first
            if await text_btn.is_visible(timeout=2000):
                await text_btn.click()
                await human_delay(1, 2)
                char = config.get("character", {})
                short_text = random.choice([
                    "오늘도 좋은 하루 :)", "소소한 일상 기록",
                    f"#{random.choice(char.get('interests', ['daily']))}",
                    "mood", "vibes", "today",
                ])
                await page.keyboard.type(short_text, delay=30)
                await human_delay(1, 2)
                done = await safe_click(page, 'button:has-text("완료"), button:has-text("Done")', timeout=2000)
                if not done:
                    await page.mouse.click(200, 200)
                await human_delay(1, 2)
                print(f"[스토리] 텍스트 추가: {short_text}")
        except Exception as e:
            print(f"[스토리] 텍스트 추가 스킵: {e}")

        # 공유 버튼 클릭
        shared = False
        for sel in [
            'button:has-text("스토리에 공유")', 'button:has-text("내 스토리")',
            'button:has-text("내 스토리에 공유")', 'button:has-text("스토리 공유")',
            'button:has-text("Share to your story")', 'button:has-text("Your story")',
            'button:has-text("Share")', 'button:has-text("공유")',
            'div[role="button"]:has-text("공유")', 'div[role="button"]:has-text("Share")',
            'a:has-text("공유")', 'a:has-text("Share")',
        ]:
            if await safe_click(page, sel, timeout=2000):
                shared = True
                print(f"[스토리] 공유 버튼 클릭: {sel}")
                break

        if not shared:
            # 하단에 보이는 버튼 좌표로 클릭 시도
            share_btn = await page.evaluate("""() => {
                const btns = [...document.querySelectorAll('button, div[role="button"], a')];
                for (const b of btns) {
                    const text = (b.textContent || '').trim();
                    if (text.includes('공유') || text.includes('Share') || text.includes('스토리')) {
                        const r = b.getBoundingClientRect();
                        if (r.width > 0) return {text: text.slice(0, 20), x: Math.round(r.x + r.width/2), y: Math.round(r.y + r.height/2)};
                    }
                }
                return null;
            }""")
            if share_btn:
                await page.mouse.click(share_btn["x"], share_btn["y"])
                shared = True
                print(f"[스토리] 공유 좌표 클릭: {share_btn}")

        if not shared:
            print("[스토리] 공유 버튼을 찾을 수 없음!")

        if is_video:
            await human_delay(10, 20)
        else:
            await human_delay(5, 8)

        record_action()
        print(f"[스토리] 업로드 {'완료' if shared else '시도'} ({'비디오' if is_video else '이미지'})")
        return shared

    except Exception as e:
        print(f"[스토리] 업로드 오류: {e}")
        return False
    finally:
        # 데스크톱 모드로 완전 복원
        try:
            restore_cdp = await page.context.new_cdp_session(page)
            await restore_cdp.send("Emulation.clearDeviceMetricsOverride")
            DESKTOP_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            await restore_cdp.send("Emulation.setUserAgentOverride", {"userAgent": DESKTOP_UA, "platform": "Win32"})
            await restore_cdp.send("Emulation.setTouchEmulationEnabled", {"enabled": False})
            await restore_cdp.send("Emulation.setDeviceMetricsOverride", {
                "width": 0, "height": 0, "deviceScaleFactor": 0, "mobile": False,
            })
            await restore_cdp.send("Emulation.clearDeviceMetricsOverride")
            # 새 페이지로 완전 초기화
            await page.goto("about:blank", wait_until="domcontentloaded")
            await human_delay(1, 2)
            await page.goto("https://www.instagram.com/direct/inbox/", wait_until="domcontentloaded")
            await human_delay(3, 5)
            print("[스토리] 데스크톱 모드 복원 완료")
        except Exception as e:
            print(f"[스토리] 모드 복원 오류: {e}")
            try:
                await page.goto("https://www.instagram.com/direct/inbox/", wait_until="domcontentloaded")
            except Exception:
                pass


# ==================== 자동 게시 스케줄러 ====================
last_post_time = 0


async def auto_post_scheduler():
    """설정된 간격으로 자동 게시"""
    global last_post_time

    if not config.get("auto_post_enabled"):
        return

    now = time.time()
    interval = config.get("auto_post_interval_hours", 6) * 3600

    if now - last_post_time < interval:
        return

    if not check_rate_limit():
        return

    print("[자동 게시] AI 이미지 + 캡션 생성 중...")

    # 기본 이미지 (SD 연동은 별도 설정 필요)
    image_dir = Path("assets/insta_posts")
    image_dir.mkdir(parents=True, exist_ok=True)

    # 이미지가 있으면 사용, 없으면 스킵
    images = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.jpeg"))
    if not images:
        print("[자동 게시] assets/insta_posts/ 에 이미지가 없어서 스킵")
        return

    image_path = str(random.choice(images))
    caption = ai_generate_caption_from_image(image_path)
    success = await upload_post(image_path, caption)

    if success:
        last_post_time = now
        # 사용한 이미지 이동
        used_dir = image_dir / "used"
        used_dir.mkdir(exist_ok=True)
        try:
            Path(image_path).rename(used_dir / Path(image_path).name)
        except Exception:
            pass


# ==================== 인기 게시물 크롤링 ====================

def _parse_korean_number(text: str) -> int:
    """'1.2만', '3,456', '1.5천' 등 한국어 숫자 표기를 정수로 변환"""
    text = text.strip().replace(",", "").replace(" ", "")
    multiplier = 1
    if text.endswith("만"):
        multiplier = 10000
        text = text[:-1]
    elif text.endswith("천"):
        multiplier = 1000
        text = text[:-1]
    elif text.endswith("억"):
        multiplier = 100000000
        text = text[:-1]
    elif text.lower().endswith("m"):
        multiplier = 1000000
        text = text[:-1]
    elif text.lower().endswith("k"):
        multiplier = 1000
        text = text[:-1]
    try:
        return int(float(text) * multiplier)
    except (ValueError, TypeError):
        return 0


async def extract_post_metrics(post_url: str) -> dict:
    """개별 게시물 페이지에서 좋아요/댓글/조회수/작성자/캡션 파싱"""
    global page
    result = {
        "url": post_url,
        "author": "",
        "likes": 0,
        "comments": 0,
        "views": 0,
        "caption_preview": "",
        "post_type": "post",
    }

    try:
        full_url = post_url if post_url.startswith("http") else f"https://www.instagram.com{post_url}"
        await page.goto(full_url, wait_until="domcontentloaded", timeout=15000)
        await human_delay(2, 4)
        await dismiss_popups(page)

        if "/reel/" in post_url:
            result["post_type"] = "reel"

        body_text = ""
        for selector in ["article", "main", "body"]:
            try:
                body_text = await page.inner_text(selector, timeout=5000)
                if len(body_text) > 50:
                    break
            except Exception:
                continue

        if not body_text:
            return result

        lines = body_text.split("\n")

        # 작성자: article 내 첫 번째 링크 텍스트 또는 상단 username
        try:
            author_el = page.locator("article header a").first
            if await author_el.is_visible(timeout=3000):
                result["author"] = (await author_el.inner_text(timeout=3000)).strip()
        except Exception:
            pass
        if not result["author"]:
            for line in lines[:10]:
                stripped = line.strip()
                if stripped and not stripped.startswith(("좋아요", "팔로", "댓글", "공유")) and len(stripped) < 40:
                    result["author"] = stripped
                    break

        # 좋아요 수 파싱
        like_patterns = [
            r'좋아요\s*([\d,\.]+(?:만|천|억|[mkMK])?)\s*개',
            r'([\d,\.]+(?:만|천|억|[mkMK])?)\s*likes?',
            r'([\d,\.]+(?:만|천|억|[mkMK])?)\s*명이 좋아합니다',
        ]
        for pat in like_patterns:
            m = re.search(pat, body_text, re.IGNORECASE)
            if m:
                result["likes"] = _parse_korean_number(m.group(1))
                break

        # 좋아요를 텍스트에서 못 찾으면 aria-label로 시도
        if result["likes"] == 0:
            try:
                like_section = page.locator('section:has(button[aria-label*="좋아요"]), section:has(button[aria-label*="Like"])')
                if await like_section.count() > 0:
                    like_text = await like_section.first.inner_text(timeout=3000)
                    for pat in like_patterns:
                        m = re.search(pat, like_text, re.IGNORECASE)
                        if m:
                            result["likes"] = _parse_korean_number(m.group(1))
                            break
                    if result["likes"] == 0:
                        nums = re.findall(r'([\d,\.]+(?:만|천|억|[mkMK])?)', like_text)
                        if nums:
                            result["likes"] = _parse_korean_number(nums[0])
            except Exception:
                pass

        # 댓글 수 파싱
        comment_patterns = [
            r'댓글\s*([\d,\.]+(?:만|천|억|[mkMK])?)\s*개\s*모두\s*보기',
            r'댓글\s*([\d,\.]+(?:만|천|억|[mkMK])?)\s*개',
            r'[Vv]iew\s+all\s+([\d,\.]+(?:만|천|억|[mkMK])?)\s*comments?',
            r'([\d,\.]+(?:만|천|억|[mkMK])?)\s*comments?',
        ]
        for pat in comment_patterns:
            m = re.search(pat, body_text, re.IGNORECASE)
            if m:
                result["comments"] = _parse_korean_number(m.group(1))
                break

        # 조회수 파싱 (릴스/동영상)
        view_patterns = [
            r'조회\s*([\d,\.]+(?:만|천|억|[mkMK])?)\s*회',
            r'([\d,\.]+(?:만|천|억|[mkMK])?)\s*views?',
            r'([\d,\.]+(?:만|천|억|[mkMK])?)\s*회\s*재생',
        ]
        for pat in view_patterns:
            m = re.search(pat, body_text, re.IGNORECASE)
            if m:
                result["views"] = _parse_korean_number(m.group(1))
                break

        # 캡션 미리보기 (작성자 이름 다음 줄 or 더보기 앞 텍스트)
        if result["author"]:
            author_found = False
            for line in lines:
                stripped = line.strip()
                if author_found and stripped and stripped not in ("더 보기", "more", "..."):
                    if not re.match(r'^(좋아요|댓글|조회|팔로|View|Like|\d)', stripped):
                        result["caption_preview"] = stripped[:80]
                        break
                if stripped == result["author"]:
                    author_found = True

        print(f"  [크롤링] {result['author']:>15} | 좋아요 {result['likes']:>8,} | 댓글 {result['comments']:>6,} | 조회 {result['views']:>10,} | {post_url}")
        return result

    except Exception as e:
        print(f"  [크롤링] 지표 추출 실패 ({post_url}): {e}")
        return result


async def _collect_post_links(max_posts: int = 30, scroll_count: int = 3) -> list:
    """현재 페이지에서 게시물 링크 수집 (스크롤 포함)"""
    global page
    collected = set()

    for i in range(scroll_count + 1):
        links = await page.locator('a[href*="/p/"], a[href*="/reel/"]').all()
        for link in links:
            try:
                href = await link.get_attribute("href", timeout=2000)
                if href:
                    if not href.startswith("http"):
                        href = href.split("?")[0]
                    collected.add(href)
            except Exception:
                continue

        if len(collected) >= max_posts:
            break

        if i < scroll_count:
            await page.evaluate("window.scrollBy(0, window.innerHeight * 2)")
            await human_delay(2, 4)

    return list(collected)[:max_posts]


async def crawl_explore_page(max_posts: int = 30) -> list:
    """탐색(Explore) 페이지에서 게시물을 수집하고 지표 추출"""
    global page
    print(f"\n{'='*60}")
    print(f"  [크롤링] 탐색(Explore) 페이지 크롤링 시작 (최대 {max_posts}개)")
    print(f"{'='*60}")

    try:
        await page.goto("https://www.instagram.com/explore/", wait_until="domcontentloaded", timeout=15000)
        await human_delay(3, 5)
        await dismiss_popups(page)

        post_links = await _collect_post_links(max_posts, scroll_count=4)
        print(f"  [크롤링] {len(post_links)}개 게시물 링크 수집 완료")

        if not post_links:
            print("  [크롤링] 게시물을 찾을 수 없습니다.")
            return []

        results = []
        for idx, link in enumerate(post_links, 1):
            print(f"  [크롤링] ({idx}/{len(post_links)}) 지표 수집 중...")
            if not check_rate_limit():
                print("  [크롤링] 레이트 리밋 도달, 크롤링 중단")
                break
            metrics = await extract_post_metrics(link)
            results.append(metrics)
            record_action()

        return results

    except Exception as e:
        print(f"  [크롤링] 탐색 페이지 오류: {e}")
        return []


async def crawl_hashtag(hashtag: str, max_posts: int = 30) -> list:
    """해시태그 페이지에서 게시물을 수집하고 지표 추출"""
    global page
    tag = hashtag.lstrip("#")
    print(f"\n{'='*60}")
    print(f"  [크롤링] 해시태그 #{tag} 크롤링 시작 (최대 {max_posts}개)")
    print(f"{'='*60}")

    try:
        await page.goto(f"https://www.instagram.com/explore/tags/{tag}/", wait_until="domcontentloaded", timeout=15000)
        await human_delay(3, 5)
        await dismiss_popups(page)

        body_text = await page.inner_text("body", timeout=5000)
        if "이 페이지는 사용할 수 없습니다" in body_text or "Page Not Found" in body_text.lower():
            print(f"  [크롤링] 해시태그 #{tag} 페이지를 찾을 수 없습니다.")
            return []

        post_links = await _collect_post_links(max_posts, scroll_count=4)
        print(f"  [크롤링] {len(post_links)}개 게시물 링크 수집 완료")

        if not post_links:
            print("  [크롤링] 게시물을 찾을 수 없습니다.")
            return []

        results = []
        for idx, link in enumerate(post_links, 1):
            print(f"  [크롤링] ({idx}/{len(post_links)}) 지표 수집 중...")
            if not check_rate_limit():
                print("  [크롤링] 레이트 리밋 도달, 크롤링 중단")
                break
            metrics = await extract_post_metrics(link)
            results.append(metrics)
            record_action()

        return results

    except Exception as e:
        print(f"  [크롤링] 해시태그 크롤링 오류: {e}")
        return []


def display_sorted_posts(posts: list, sort_by: str = "likes", title: str = ""):
    """수집된 게시물을 지표별로 정렬하여 콘솔에 출력"""
    if not posts:
        print("\n  [결과] 표시할 게시물이 없습니다.")
        return

    sort_labels = {
        "likes": "좋아요",
        "comments": "댓글",
        "views": "조회수",
        "engagement": "종합 인기도",
    }
    sort_label = sort_labels.get(sort_by, sort_by)

    if sort_by == "engagement":
        posts.sort(key=lambda p: p.get("likes", 0) + p.get("comments", 0) + p.get("views", 0), reverse=True)
    else:
        posts.sort(key=lambda p: p.get(sort_by, 0), reverse=True)

    header_title = title or "인기 게시물"
    print(f"\n{'='*90}")
    print(f"  {header_title} — {sort_label} 순 ({len(posts)}개)")
    print(f"{'='*90}")
    print(f"  {'#':>3} | {'좋아요':>10} | {'댓글':>8} | {'조회수':>12} | {'타입':>5} | {'작성자':<18} | URL")
    print(f"  {'-'*3}-+-{'-'*10}-+-{'-'*8}-+-{'-'*12}-+-{'-'*5}-+-{'-'*18}-+-{'-'*25}")

    for idx, p in enumerate(posts, 1):
        likes_str = f"{p.get('likes', 0):,}"
        comments_str = f"{p.get('comments', 0):,}"
        views_str = f"{p.get('views', 0):,}" if p.get("views", 0) > 0 else "-"
        ptype = "릴스" if p.get("post_type") == "reel" else "게시물"
        author = f"@{p.get('author', '?')}"[:18]
        url_short = p.get("url", "")
        if url_short.startswith("https://www.instagram.com"):
            url_short = url_short.replace("https://www.instagram.com", "")

        print(f"  {idx:>3} | {likes_str:>10} | {comments_str:>8} | {views_str:>12} | {ptype:>5} | {author:<18} | {url_short}")

    print(f"{'='*90}")

    total_likes = sum(p.get("likes", 0) for p in posts)
    total_comments = sum(p.get("comments", 0) for p in posts)
    total_views = sum(p.get("views", 0) for p in posts)
    avg_likes = total_likes // len(posts) if posts else 0
    avg_comments = total_comments // len(posts) if posts else 0
    avg_views = total_views // len(posts) if posts else 0

    print(f"  합계  — 좋아요: {total_likes:,} | 댓글: {total_comments:,} | 조회수: {total_views:,}")
    print(f"  평균  — 좋아요: {avg_likes:,} | 댓글: {avg_comments:,} | 조회수: {avg_views:,}")
    print(f"{'='*90}\n")

    if posts and posts[0].get("caption_preview"):
        print(f"  [1위 캡션 미리보기] {posts[0]['caption_preview']}")
        print()


def _kill_chrome_using_session():
    """insta_session 폴더를 사용 중인 Chrome 프로세스를 종료"""
    try:
        result = subprocess.run(
            ["wmic", "process", "where",
             "name='chrome.exe'", "get", "processid,commandline"],
            capture_output=True, text=True, timeout=10
        )
        for line in result.stdout.split("\n"):
            if "insta_session" in line:
                parts = line.strip().split()
                pid = parts[-1] if parts else None
                if pid and pid.isdigit():
                    subprocess.run(["taskkill", "/F", "/PID", pid],
                                   capture_output=True, timeout=5)
                    print(f"  [정리] Chrome 프로세스 종료 (PID: {pid})")
    except Exception:
        pass

    lock_file = Path(SESSION_DIR) / "Default" / "lockfile"
    if lock_file.exists():
        try:
            lock_file.unlink()
            print("  [정리] 세션 잠금 파일 삭제")
        except Exception:
            pass

    singleton_lock = Path(SESSION_DIR) / "SingletonLock"
    if singleton_lock.exists():
        try:
            singleton_lock.unlink()
            print("  [정리] SingletonLock 삭제")
        except Exception:
            pass


async def run_crawl_mode(args):
    """--crawl 모드 실행: 로그인 후 크롤링 수행하고 결과 출력"""
    global page, context

    load_config()
    init_insta_tables()

    print("=" * 50)
    print("  Instagram 인기 게시물 크롤러")
    print("=" * 50)
    print(f"  계정: {config['username']}")
    print(f"  모드: {args.crawl}")
    if args.crawl == "hashtag":
        print(f"  해시태그: #{args.tag}")
    print(f"  정렬: {args.sort}")
    print(f"  최대 수집: {args.max}개")
    print("-" * 50)

    login_ok = False
    for attempt in range(2):
        try:
            pw_instance = await async_playwright().start()
            if not await login_instagram(pw_instance):
                print("[오류] 로그인 실패")
                await pw_instance.stop()
                return
            login_ok = True
            break
        except Exception as e:
            if attempt == 0:
                print(f"[오류] 브라우저 시작 실패: {e}")
                print("[정리] 기존 Chrome 프로세스 정리 후 재시도...")
                _kill_chrome_using_session()
                await asyncio.sleep(3)
            else:
                print(f"[오류] 재시도에도 실패: {e}")
                print("[안내] 다른 Chrome/봇 프로세스가 insta_session을 사용 중일 수 있습니다.")
                print("[안내] 모든 Chrome 창을 닫고 다시 시도해주세요.")
                return

    if not login_ok:
        return

    try:
        await dismiss_popups(page)

        posts = []
        if args.crawl == "explore":
            posts = await crawl_explore_page(max_posts=args.max)
            display_sorted_posts(posts, sort_by=args.sort, title="탐색 페이지 인기 게시물")
        elif args.crawl == "hashtag":
            tag = args.tag
            if not tag:
                print("[오류] 해시태그를 지정해주세요. 예: --crawl hashtag --tag 맛집")
                return
            posts = await crawl_hashtag(tag, max_posts=args.max)
            display_sorted_posts(posts, sort_by=args.sort, title=f"#{tag} 인기 게시물")

        all_sorts = ["likes", "comments", "views", "engagement"]
        other_sorts = [s for s in all_sorts if s != args.sort]
        if posts and len(posts) > 5:
            print("\n  [참고] 다른 정렬 기준으로도 확인할 수 있습니다:")
            for s in other_sorts:
                labels = {"likes": "좋아요", "comments": "댓글", "views": "조회수", "engagement": "종합"}
                print(f"    --sort {s}  ({labels[s]} 순)")

        print("\n[크롤링] 완료!")
    finally:
        try:
            if context:
                await context.close()
        except Exception:
            pass
        try:
            await pw_instance.stop()
        except Exception:
            pass


# ==================== 메인 루프 ====================
async def main():
    print("=" * 50)
    print("  Instagram AI 캐릭터 봇 (Playwright)")
    print("=" * 50)

    load_config()
    init_insta_tables()

    print(f"[봇] 계정: {config['username']}")
    print(f"[봇] DM 답장: {'ON' if config.get('dm_enabled') else 'OFF'}")
    print(f"[봇] 댓글 답글: {'ON' if config.get('comment_reply_enabled') else 'OFF'}")
    print(f"[봇] 자동 게시: {'ON' if config.get('auto_post_enabled') else 'OFF'}")
    print(f"[봇] 폴링 간격: {config['poll_interval']}초")
    print("-" * 50)

    async with async_playwright() as pw:
        if not await login_instagram(pw):
            print("[오류] 로그인 실패")
            return

        print("[봇] 봇 시작! (Ctrl+C로 종료)")
        print("-" * 50)

        cycle = 0
        global consecutive_errors
        while True:
            try:
                cycle += 1

                # 야간 휴식 (새벽 1시~7시) — 임시 비활성화
                # if is_night_time():
                #     if cycle == 1 or not getattr(check_rate_limit, '_night_logged', False):
                #         print(f"\n[봇] 야간 휴식 중... ({NIGHT_START_HOUR}시~{NIGHT_END_HOUR}시)")
                #         check_rate_limit._night_logged = True
                #     await asyncio.sleep(300)
                #     continue
                # check_rate_limit._night_logged = False

                # 일일 한도 체크
                if daily_action_count >= DAILY_ACTION_LIMIT:
                    print(f"\n[봇] 일일 액션 한도 도달 ({daily_action_count}/{DAILY_ACTION_LIMIT}), 1시간 대기...")
                    await asyncio.sleep(3600)
                    continue

                print(f"\n[폴링 #{cycle}] {datetime.now().strftime('%H:%M:%S')} (오늘 액션: {daily_action_count}/{DAILY_ACTION_LIMIT})")

                # DM 요청 탭 확인 + 수락 + 답장
                try:
                    await check_and_accept_dm_requests()
                except Exception as re:
                    print(f"[DM 요청] 오류: {re}")
                await human_delay(2, 4)

                # DM 확인 + 답장
                await check_and_reply_dms()
                await human_delay(5, 15)

                # 매 사이클마다 댓글 확인 (캡션도 여기서 캐시됨, 5사이클마다 갱신)
                if cycle % 5 == 1:
                    _recent_captions_cache["captions"] = []
                print(f"[댓글] 댓글 확인 시작...")
                try:
                    await check_and_reply_comments()
                except Exception as ce:
                    print(f"[댓글] 오류: {ce}")
                await human_delay(5, 15)

                # 자동 게시 스케줄
                if cycle % 5 == 0:
                    await auto_post_scheduler()

                # 에러 연속 카운트 리셋 (성공 시)
                consecutive_errors = 0

                # 폴링 간격 랜덤화 (30~90초)
                poll_wait = random.uniform(30, 90)
                await asyncio.sleep(poll_wait)

            except KeyboardInterrupt:
                print("\n[봇] 종료됨")
                break
            except Exception as e:
                consecutive_errors += 1
                # 점진적 백오프: 1분 -> 5분 -> 15분 (최대)
                backoff = min(60 * (3 ** (consecutive_errors - 1)), 900)
                print(f"[오류] {e} (연속 {consecutive_errors}회, {backoff}초 대기)")
                await asyncio.sleep(backoff)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Instagram AI Bot / 인기 게시물 크롤러")
    parser.add_argument("--crawl", choices=["explore", "hashtag"],
                        help="크롤링 모드: explore(탐색) 또는 hashtag(해시태그)")
    parser.add_argument("--tag", type=str, default="",
                        help="크롤링할 해시태그 (--crawl hashtag 시 필수). 예: 맛집")
    parser.add_argument("--sort", choices=["likes", "comments", "views", "engagement"],
                        default="likes",
                        help="정렬 기준 (기본: likes)")
    parser.add_argument("--max", type=int, default=30,
                        help="최대 수집 게시물 수 (기본: 30)")

    args = parser.parse_args()

    if args.crawl:
        asyncio.run(run_crawl_mode(args))
    else:
        asyncio.run(main())
