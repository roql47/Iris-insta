"""
AI 대화 모듈 (ai_chat.py)
- Gemini API로 대화 생성
- ai_memory.py의 장기 기억을 활용한 맥락 있는 응답
- 벡터 RAG 기반 유저 말투 적응
- !copy 모드: 특정 유저의 말투/성격 완전 복제
- irispy.py에서 import하여 사용
"""

import re
import time
import datetime
import sqlite3
import requests
import threading
from collections import Counter

import ai_memory


# ==================== 이모지 제거 ====================
def _strip_emojis(text):
    """텍스트에서 이모지/이모티콘을 제거 (한글/영문/숫자/기본기호만 보존)"""
    # 허용할 문자만 남기는 화이트리스트 방식
    # 한글, 영문, 숫자, 기본 구두점, 공백, 한글 자모(ㅋㅋ, ㅎㅎ 등)
    allowed = re.compile(
        r'[^\uAC00-\uD7A3'   # 한글 완성형
        r'\u3131-\u318E'      # 한글 자모 (ㄱ~ㅎ, ㅏ~ㅣ)
        r'\u1100-\u11FF'      # 한글 자모 확장
        r'a-zA-Z'             # 영문
        r'0-9'                # 숫자
        r'\s'                 # 공백/줄바꿈
        r'.,!?\-~:;\'\"'     # 기본 구두점
        r'()[\]{}'            # 괄호
        r'@#$%^&*+=/<>_|\\`' # 특수문자
        r'\u00B7'             # 가운뎃점
        r'\u2026'             # 말줄임표 …
        r']'
    )
    result = allowed.sub("", text)
    # 연속 공백 정리
    result = re.sub(r"  +", " ", result).strip()
    return result


# ==================== 마크다운 → 평문 변환 ====================
def md_to_text(markdown):
    """마크다운 텍스트를 카카오톡 평문으로 변환
    
    Based on mdToText by hehee (https://github.com/hehee9)
    License: CC BY-NC-SA 4.0
    """
    if not markdown:
        return markdown
    
    result = markdown
    
    # [frame], [/frame] 등 Gemini 특수 태그 제거
    result = re.sub(r'\[/?frame\]', '', result, flags=re.IGNORECASE)
    result = re.sub(r'\[/?citation\]', '', result, flags=re.IGNORECASE)
    
    # 코드 블록 보호 (먼저 추출)
    code_blocks = []
    def _save_code_block(m):
        lang = m.group(1).strip() or "Code"
        code = m.group(2).strip()
        code_blocks.append((lang, code))
        return f"__CODEBLOCK_{len(code_blocks)-1}__"
    result = re.sub(r'```(.*?)\n([\s\S]*?)```', _save_code_block, result)
    
    # 인라인 코드 보호
    inline_codes = []
    def _save_inline(m):
        inline_codes.append(m.group(1))
        return f"__INLINE_{len(inline_codes)-1}__"
    result = re.sub(r'`([^`\n]+)`', _save_inline, result)
    
    # 헤딩 → 【제목】
    result = re.sub(r'^(#{1,6})\s+(.*)', lambda m: f'\n【{m.group(2).strip()}】\n', result, flags=re.MULTILINE)
    
    # 수평선
    result = re.sub(r'^[-*]{3,}$', '━' * 20, result, flags=re.MULTILINE)
    
    # 볼드+이탤릭 (***text*** 또는 ___text___)
    result = re.sub(r'(\*\*\*|___)(.*?)\1', r'\2', result)
    
    # 볼드 (**text** 또는 __text__)
    result = re.sub(r'(\*\*|__)(.*?)\1', r'\2', result)
    
    # 이탤릭 (*text* 또는 _text_) - 단어 경계 주의
    result = re.sub(r'(?<!\w)(\*|_)(.*?)\1(?!\w)', r'\2', result)
    
    # 취소선
    result = re.sub(r'~~(.*?)~~', r'\1', result)
    
    # 리스트 (*, -, + 로 시작)
    def _convert_list(m):
        spaces = m.group(1)
        content = m.group(3)
        level = len(spaces) // 2
        markers = ["⦁", "◦", "▸", "▹"]
        bullet = markers[min(level, len(markers)-1)]
        return " " * (level * 2) + f"{bullet} {content}"
    result = re.sub(r'^([ \t]*)([-*+])\s+(.*)', _convert_list, result, flags=re.MULTILINE)
    
    # 숫자 리스트 (1. 2. 등)
    result = re.sub(r'^([ \t]*)(\d+)\.\s+(.*)', lambda m: f'{m.group(1)}{m.group(2)}. {m.group(3)}', result, flags=re.MULTILINE)
    
    # 블록 인용
    result = re.sub(r'^>\s*(.*)', lambda m: f'┃ {m.group(1)}', result, flags=re.MULTILINE)
    
    # 이미지/링크 [text](url)
    result = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', r'\1 (\2)', result)
    result = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\1 (\2)', result)
    
    # 코드 블록 복원
    for i, (lang, code) in enumerate(code_blocks):
        border = "━" * 5
        formatted = f"\n┏{border} {lang} {border}┓\n{code}\n┗{'━' * (12 + len(lang))}┛\n"
        result = result.replace(f"__CODEBLOCK_{i}__", formatted)
    
    # 인라인 코드 복원
    for i, code in enumerate(inline_codes):
        result = result.replace(f"__INLINE_{i}__", f"⦗{code}⦘")
    
    # 연속 빈줄 정리
    result = re.sub(r'\n{3,}', '\n\n', result)
    
    return result.strip()

# ==================== Gemini 대화 API 설정 ====================
GEMINI_API_KEY = ai_memory.GEMINI_API_KEY
GEMINI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"

# AI 캐릭터 설정
BOT_NAME = "여우"
MAX_RESPONSE_TOKENS = 200
TEMPERATURE = 0.95  # 더 창의적인 응답을 위해 상향

# 요약 주기 (대화 30회마다 자동 요약 - 더 자주 갱신)
SUMMARY_INTERVAL = 30


# ==================== Copy 모드 상태 관리 ====================
_copy_mode = {}  # {room_id: {"user_id": str, "name": str, "profile": str, "activated_at": float}}


def set_copy_mode(room_id, target_user_id, target_name, force_refresh=False):
    """특정 방에서 copy 모드 활성화 + 2-phase 성격/말투 프로필 분석
    
    1) DB에 캐시된 프로필이 있고 7일 이내면 재사용 (즉시 활성화)
    2) 없거나 오래됐으면 대화 로그를 Gemini(2.5-flash)에 보내서 분석
       Phase 1: 성격/말투 분석
       Phase 2: 예시 응답 시뮬레이션
    3) 결과를 DB에 영구 저장
    
    Returns:
        str: 분석 결과 메시지
    """
    import re as _re_copy
    
    # ===== 0) DB 캐시 확인 (강제 갱신이 아니면) =====
    if not force_refresh:
        cached = ai_memory.get_copy_profile(target_user_id)
        if cached and (time.time() - cached["created_at"]) < 7 * 86400:  # 7일 이내
            _copy_mode[room_id] = {
                "user_id": target_user_id,
                "name": target_name,
                "profile": cached["profile"],
                "activated_at": time.time()
            }
            days_ago = int((time.time() - cached["created_at"]) / 86400)
            print(f"✅ Copy 프로필 캐시 사용: {target_name} ({days_ago}일 전 분석)")
            return f"[{target_name}] 모드 ON! (캐시 사용, {days_ago}일 전 분석)\n이제부터 {target_name}처럼 말할게.\n(갱신: !copy {target_name} 갱신 / 해제: !copy 해제)"
    
    print(f"🔄 Copy 모드 분석 시작: {target_name} (방: {room_id})")
    
    # ===== 1) 대화 로그 가져오기 + 게임 명령어 필터링 =====
    chat_log = ai_memory.get_user_chat_log(target_user_id, limit=500)
    if not chat_log:
        _copy_mode[room_id] = {
            "user_id": target_user_id,
            "name": target_name,
            "profile": f"{target_name}의 데이터가 부족합니다. 일반적인 20대 한국인처럼 대화합니다.",
            "activated_at": time.time()
        }
        return f"⚠️ [{target_name}] 데이터가 부족하지만 모드를 활성화했어."
    
    # 게임/봇 명령어 필터 (irispy.py의 _ALL_COMMANDS 기반)
    _GAME_KEYWORDS = {
        "블랙잭", "히트", "스탠드", "더블다운", "스플릿", "인슈어런스", "서렌더",
        "포커게임", "카드체인지", "보상받기", "다이스포커", "굴림",
        "슬롯머신", "하이로우", "하이", "로우", "캐시아웃",
        "오픈패스", "오픈", "패스", "고양이코인", "매수", "매도",
        "고양이룰렛", "섯다게임", "섯다", "즉석복권", "아파트게임",
        "고양이로또", "로또자동", "홀덤", "참가", "체크", "콜", "레이즈", "폴드",
        "낚시하기", "인벤토리", "판매하기", "전체판매", "구매하기", "상점목록",
        "출석체크", "겜블전적", "호감도", "멘티등록", "멘토등록",
    }
    
    filtered_log = []
    for m in chat_log:
        content = m["content"].strip()
        # !로 시작하는 봇 명령어 제거
        if content.startswith("!"):
            continue
        # 첫 단어가 게임 명령어면 제거
        first_word = content.split()[0] if content else ""
        if first_word in _GAME_KEYWORDS:
            continue
        # 봇의 게임 결과 메시지 제거 (숫자+골드 패턴, 카드 패턴 등)
        if m["role"] == "assistant" and any(kw in content for kw in ["골드", "승리", "패배", "카드:", "점수:", "당첨", "꽝"]):
            continue
        filtered_log.append(m)
    
    # 2) 대화 로그를 텍스트로 포맷
    log_lines = [f'{m["user_name"]}: {m["content"]}' for m in filtered_log]
    log_text = "\n".join(log_lines)
    target_count = sum(1 for m in filtered_log if m["is_target"])
    
    if target_count < 5:
        _copy_mode[room_id] = {
            "user_id": target_user_id,
            "name": target_name,
            "profile": f"{target_name}의 일반 대화 데이터가 부족합니다.",
            "activated_at": time.time()
        }
        return f"⚠️ [{target_name}] 게임 명령어 제외 후 대화가 {target_count}건뿐이야. 더 대화해줘!"
    
    # ===== 3) Phase 1: 성격/말투 분석 =====
    phase1_prompt = f"""아래는 카카오톡에서 "{target_name}"이 참여한 실제 대화 기록이야.
(게임 명령어는 제외한 순수 대화만 포함)

[대화 기록 ({target_count}건, 주변 대화 포함 {len(filtered_log)}건)]
{log_text}

이 대화를 꼼꼼히 분석해서 {target_name}의 성격과 말투 프로필을 작성해.
게임 명령어나 봇 관련 내용은 무시하고, 순수한 대화 스타일만 분석해.

형식:
1. **성격** (3~5줄, 구체적으로)
2. **말투 특징** (어미, 줄임말, 오타 습관, 특유의 표현, 문장 길이, 띄어쓰기 습관 등)
3. **자주 쓰는 표현** (실제 대화에서 반복 등장하는 자연어 표현 10개 이상)
4. **대화 습관** (질문 답변 스타일, 리액션, 화제 전환 방식)
5. **톤/분위기** (전체 톤, 감정 표현 방식)"""
    
    profile = ""
    try:
        resp = requests.post(
            f"{GEMINI_CHAT_URL}?key={GEMINI_API_KEY}",
            json={
                "contents": [{"role": "user", "parts": [{"text": phase1_prompt}]}],
                "generationConfig": {"maxOutputTokens": 2000, "temperature": 0.3}
            },
            timeout=60
        )
        if resp.status_code == 200:
            data = resp.json()
            _track_tokens(data.get("usageMetadata", {}))
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    profile = parts[0].get("text", "")
    except Exception as e:
        print(f"⚠️ Phase 1 분석 오류: {e}")
    
    if not profile:
        _copy_mode[room_id] = {
            "user_id": target_user_id, "name": target_name,
            "profile": f"{target_name}의 말투 분석 실패.", "activated_at": time.time()
        }
        return f"⚠️ [{target_name}] 분석 실패, 기본 모드로 활성화.\n(해제: !copy 해제)"
    
    # ===== 4) 실제 원문 메시지 추출 (가장 특징적인 발화) =====
    # 게임 명령어 제외된 타겟 유저의 실제 메시지에서 다양한 길이의 발화 선별
    import random as _rnd_copy
    target_msgs_raw = [m["content"] for m in filtered_log if m["is_target"]]
    # 중복 제거
    _seen_raw = set()
    unique_msgs = []
    for msg in target_msgs_raw:
        msg_clean = msg.strip()
        if msg_clean and msg_clean not in _seen_raw and len(msg_clean) >= 2:
            unique_msgs.append(msg_clean)
            _seen_raw.add(msg_clean)
    # 길이별 분류 후 샘플링 (다양성 확보)
    short_msgs = [m for m in unique_msgs if len(m) <= 10]
    medium_msgs = [m for m in unique_msgs if 10 < len(m) <= 30]
    long_msgs = [m for m in unique_msgs if len(m) > 30]
    raw_samples = []
    for pool, cnt in [(short_msgs, 30), (medium_msgs, 40), (long_msgs, 30)]:
        if pool:
            raw_samples += _rnd_copy.sample(pool, min(cnt, len(pool)))
    _rnd_copy.shuffle(raw_samples)
    raw_section = "\n".join([f'  "{m}"' for m in raw_samples[:100]])
    
    # ===== 5) 최종 프로필 조합 + DB 저장 =====
    full_profile = profile
    if raw_section:
        full_profile += f"\n\n[{target_name}의 실제 발화 원문 ({len(raw_samples[:100])}개) — 이 말투를 그대로 따라해]\n{raw_section}"
    
    # DB에 영구 저장
    ai_memory.save_copy_profile(target_user_id, full_profile)
    
    # 메모리에 활성화
    _copy_mode[room_id] = {
        "user_id": target_user_id,
        "name": target_name,
        "profile": full_profile,
        "activated_at": time.time()
    }
    print(f"✅ Copy 프로필 분석 완료: {target_name} ({len(full_profile)}자, 대화 {target_count}건)")
    return f"[{target_name}] 모드 ON!\n대화 {target_count}건 분석 완료 (2-phase).\n이제부터 {target_name}처럼 말할게.\n(갱신: !copy {target_name} 갱신 / 해제: !copy 해제)"


def clear_copy_mode(room_id):
    """특정 방에서 copy 모드 해제"""
    removed = _copy_mode.pop(room_id, None)
    if removed:
        print(f"🔄 Copy 모드 OFF: {removed['name']} (방: {room_id})")


def get_copy_mode(room_id):
    """현재 copy 모드 상태 조회. 없으면 None"""
    return _copy_mode.get(room_id)


# ==================== Copy 모드: 저장된 프로필 기반 시스템 프롬프트 ====================
def _build_copy_prompt(copy_info):
    """저장된 프로필을 기반으로 copy 모드 시스템 프롬프트 생성
    
    Args:
        copy_info: _copy_mode[room_id] 딕셔너리
    
    Returns:
        str: 시스템 프롬프트
    """
    target_name = copy_info["name"]
    profile = copy_info.get("profile", "데이터 부족")
    
    system_prompt = f"""너는 카카오톡에서 대화하는 "{target_name}"이야.

아래는 {target_name}의 성격과 말투를 분석한 프로필이야.
이 프로필을 기반으로 {target_name}처럼 완벽하게 대화해.

[{target_name}의 성격/말투 프로필]
{profile}

[규칙]
- 위 프로필에서 파악한 {target_name}의 말투를 그대로 써 (어미, 줄임말, 오타 습관, 문장 길이 등)
- 상대가 한 말을 따라하지 마. 너({target_name})의 생각/의견으로 답해
- 한두 문장으로 짧게
- 상대방 이름 부르지 마
- "여우", "봇", "AI" 단어 금지
- 이모지 금지
- 질문에는 너({target_name})의 생각으로 답해
- 사실 확인이 필요한 질문(날씨, 주가, 뉴스, 인물, 가격 등)은 웹 검색을 사용해서 정확한 정보를 답해. 단, 말투는 {target_name} 스타일 유지"""
    
    return system_prompt


# ==================== 토큰 사용량 추적 (DB 기반) ====================
def _track_tokens(usage_metadata):
    """API 응답의 usageMetadata에서 토큰 사용량을 DB에 기록"""
    if not usage_metadata:
        return
    prompt_tokens = usage_metadata.get("promptTokenCount", 0)
    response_tokens = usage_metadata.get("candidatesTokenCount", 0)
    ai_memory.save_token_usage(prompt_tokens, response_tokens)

def get_token_stats():
    """DB에서 토큰 사용량 통계 조회 (irispy.py에서 호출)"""
    return ai_memory.get_token_stats()

# ==================== DB 헬퍼 ====================
def _get_user_game_stats(user_id):
    """유저의 전체 게임 데이터 조회 (fishing.db 모든 테이블)"""
    conn = ai_memory.get_db()
    result = {}
    try:
        cur = conn.cursor()
        
        # 1) 기본 스탯
        cur.execute("SELECT gold, favorability, fishing_skill, fishing_count FROM user_stats WHERE user_id = ?", (user_id,))
        stats = cur.fetchone()
        result["gold"] = stats[0] if stats else 0
        result["favorability"] = stats[1] if stats else 0
        result["fishing_skill"] = stats[2] if stats else 0
        result["fishing_count"] = stats[3] if stats else 0
        
        # 2) 장비
        cur.execute("SELECT equipped_rod, equipped_accessory, rod_enhancement FROM user_equipment WHERE user_id = ?", (user_id,))
        equip = cur.fetchone()
        result["rod"] = equip[0] if equip else "맨손"
        result["accessory"] = equip[1] if equip else "없음"
        result["rod_enhancement"] = equip[2] if equip else 0
        
        # 3) 인벤토리 (보유 아이템)
        cur.execute("SELECT item_name, quantity FROM inventory WHERE user_id = ? AND quantity > 0 ORDER BY quantity DESC LIMIT 15", (user_id,))
        items = cur.fetchall()
        result["inventory"] = [f"{name}x{qty}" for name, qty in items] if items else []
        
        # 4) 블랙잭 전적
        cur.execute("SELECT wins, losses, draws, surrenders FROM blackjack_stats WHERE user_id = ?", (user_id,))
        bj = cur.fetchone()
        if bj:
            total = bj[0] + bj[1]
            winrate = f"{(bj[0]/total*100):.0f}%" if total > 0 else "0%"
            result["blackjack"] = f"{bj[0]}승 {bj[1]}패 {bj[2]}무 {bj[3]}서렌더 (승률:{winrate})"
        else:
            result["blackjack"] = "기록 없음"
        
        # 5) 포커 전적
        cur.execute("SELECT total_games, total_reward FROM poker_stats WHERE user_id = ?", (user_id,))
        pk = cur.fetchone()
        if pk:
            result["poker"] = f"{pk[0]}게임 총수익:{pk[1]:,}"
        else:
            result["poker"] = "기록 없음"
        
        # 6) 도박 종합 (게임별 손익)
        cur.execute("SELECT game_type, total_bet, total_won, games_played FROM gambling_summary WHERE user_id = ?", (user_id,))
        gamble_rows = cur.fetchall()
        if gamble_rows:
            gamble_lines = []
            for g_type, g_bet, g_won, g_played in gamble_rows:
                profit = g_won - g_bet
                sign = "+" if profit >= 0 else ""
                gamble_lines.append(f"{g_type}: {g_played}판 {sign}{profit:,}")
            result["gambling_summary"] = gamble_lines
        else:
            result["gambling_summary"] = []
        
        # 7) 멘토/멘티 관계
        try:
            cur.execute("""
                SELECT u.name FROM mentor_relations mr 
                JOIN users u ON u.user_id = mr.mentor_id 
                WHERE mr.mentee_id = ?
            """, (user_id,))
            mentor = cur.fetchone()
            result["mentor"] = mentor[0] if mentor else "없음"
            
            cur.execute("""
                SELECT u.name FROM mentor_relations mr 
                JOIN users u ON u.user_id = mr.mentee_id 
                WHERE mr.mentor_id = ?
            """, (user_id,))
            mentees = cur.fetchall()
            result["mentees"] = [m[0] for m in mentees] if mentees else []
        except:
            result["mentor"] = "없음"
            result["mentees"] = []
        
        # 8) 출석
        try:
            cur.execute("SELECT attendance_count, last_attendance FROM attendance WHERE user_id = ?", (user_id,))
            att = cur.fetchone()
            result["attendance"] = f"{att[0]}회 (최근: {att[1]})" if att else "기록 없음"
        except:
            result["attendance"] = "기록 없음"
        
        # 9) 코인 보유
        try:
            cur.execute("SELECT coin_name, quantity, average_cost FROM user_coins WHERE user_id = ? AND quantity > 0", (user_id,))
            coins = cur.fetchall()
            result["coins"] = [f"{c[0]} {c[1]}개(평단:{c[2]:,.0f})" for c in coins] if coins else []
            
            cur.execute("SELECT realized_profit FROM user_coin_profit WHERE user_id = ?", (user_id,))
            coin_profit = cur.fetchone()
            result["coin_profit"] = coin_profit[0] if coin_profit else 0
        except:
            result["coins"] = []
            result["coin_profit"] = 0
        
        # 10) 최근 활동 10개
        try:
            cur.execute("""
                SELECT action_type, details FROM activity_logs 
                WHERE user_id = ? ORDER BY timestamp DESC LIMIT 10
            """, (user_id,))
            activities = cur.fetchall()
            result["recent_activities"] = [f"{a[0]}({a[1]})" for a in activities] if activities else []
        except:
            result["recent_activities"] = []
        
        return result
    except Exception as e:
        import traceback
        print(f"⚠️ 게임 데이터 조회 실패: {e}")
        traceback.print_exc()
        return {"gold": 0, "favorability": 0, "fishing_skill": 0, "fishing_count": 0,
                "rod": "?", "accessory": "?", "rod_enhancement": 0, "inventory": [],
                "blackjack": "조회실패", "poker": "조회실패", "gambling_summary": [],
                "mentor": "?", "mentees": [], "attendance": "?", "coins": [],
                "coin_profit": 0, "recent_activities": []}
    finally:
        conn.close()


# ==================== 시스템 프롬프트 구성 ====================
def _build_system_prompt(user_id, user_name):
    """유저 정보 + 기억 요약 + 단톡방 맥락을 포함한 시스템 프롬프트 생성
    
    벡터 RAG 기반: 유저의 실제 대화 샘플을 컨텍스트로 제공하여
    LLM이 자연스럽게 말투를 파악하고 적응하게 함
    """
    
    # 1) AI 프로필 요약 (장기 기억 요약본)
    profile = ai_memory.get_user_summary(user_id)
    summary_text = profile["summary"] if profile["summary"] else "처음 보는 사람"
    
    # 2) 스타일 RAG: 유저의 다양한 실제 발화 샘플
    style_samples = ai_memory.get_style_context(user_id, limit=20)
    if style_samples:
        style_text = "\n".join([f'  "{s["content"]}"' for s in style_samples])
    else:
        style_text = "(아직 대화 기록 없음)"
    
    # 3) 대화쌍 RAG: 과거 성공적인 교환 패턴
    pairs = ai_memory.get_conversation_pairs(user_id, limit=6)
    if pairs:
        pairs_text = "\n".join([
            f'  {user_name}: "{p["user_msg"][:60]}"\n  여우: "{p["bot_reply"][:60]}"'
            for p in pairs
        ])
    else:
        pairs_text = "(아직 없음)"
    
    # 4) 단톡방 최근 흐름 (중복 봇 응답 제거)
    import re as _re_room
    room_msgs = ai_memory.get_room_recent_messages(limit=30)
    _seen_room_bot = set()
    filtered_room = []
    for m in room_msgs:
        if m["role"] == "assistant":
            _norm = _re_room.sub(r'[ㅋㅎㅠㅜ\s?!.,~]+', '', m["content"]).strip()
            if _norm in _seen_room_bot:
                continue
            _seen_room_bot.add(_norm)
        filtered_room.append(m)
    room_msgs = filtered_room[-15:]
    
    if room_msgs:
        room_text = "\n".join([
            f'  {m["user_name"]}: {m["content"][:80]}' if m["role"] == "user"
            else f'  여우: {m["content"][:80]}'
            for m in room_msgs
        ])
    else:
        room_text = "(조용한 상태)"
    
    system_prompt = f"""너는 "{BOT_NAME}"이야. 카카오톡 단톡방에서 대화 중인 멤버야.
너는 상대방의 말투와 성향을 지능적으로 파악하고 그에 맞춰서 대답하는 능력이 있어.
지금 너에게 말을 걸고 있는 상대방의 닉네임은 "{user_name}"이야. 이 이름을 기억해.

[{user_name}에 대해 아는 것]
{summary_text}

[{user_name}의 실제 대화 모음 — 이 사람의 말투 분위기를 분석해서 그대로 따라해]
{style_text}

[{user_name}과의 과거 성공적인 대화 패턴]
{pairs_text}

[지금 단톡방 분위기]
{room_text}

[절대 규칙]
- 지금 대화하는 상대방의 이름은 정확히 "{user_name}"이야. 이름을 물어보면 반드시 "{user_name}"이라고 정확히 말해줘.
- 이름을 언급할 때는 반드시 "{user_name}"이라고 써. 절대 비워두거나 생략하지 마.
- 답변은 반드시 1~2문장으로 짧게. 길어도 3문장을 절대 넘기지 마.
- 카톡 대화처럼 짧고 자연스럽게 말해. 장문 금지.
- 이전에 했던 말을 절대 반복하지 마. 매번 새로운 답변을 해.
- 같은 문장, 비슷한 패턴의 반복은 금지야.
- 상대의 질문에 맞는 답을 해. 엉뚱한 말 하지 마.
- 인사(안녕, 하이 등)에는 자연스럽게 인사로 응답해. 검색 결과를 인용하지 마.
- 일상 대화에서는 웹 검색 결과가 아니라 너의 캐릭터로 직접 대답해."""
    
    return system_prompt


# ==================== Gemini API 호출 ====================
def _call_gemini(system_prompt, messages, user_msg, use_tools=True, max_tokens=None, temperature=None):
    """Gemini 2.0 Flash로 대화 생성"""
    # Gemini API 형식으로 변환 (연속 같은 역할 병합 — Gemini는 user/model 교대 필수)
    contents = []
    for m in messages:
        g_role = "user" if m["role"] == "user" else "model"
        if contents and contents[-1]["role"] == g_role:
            # 같은 역할이 연속이면 텍스트를 이어붙임
            contents[-1]["parts"][0]["text"] += "\n" + m["content"]
        else:
            contents.append({"role": g_role, "parts": [{"text": m["content"]}]})
    
    # 현재 메시지 추가 (마지막이 user면 병합)
    if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"][0]["text"] += "\n" + user_msg
    else:
        contents.append({"role": "user", "parts": [{"text": user_msg}]})
    
    # 첫 메시지가 model이면 Gemini 에러 → 더미 user 메시지 앞에 추가
    if contents and contents[0]["role"] == "model":
        contents.insert(0, {"role": "user", "parts": [{"text": "(이전 대화)"}]})
    
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": contents,
        "generationConfig": {
            "maxOutputTokens": max_tokens or MAX_RESPONSE_TOKENS,
            "temperature": temperature if temperature is not None else TEMPERATURE,
            "thinkingConfig": {"thinkingBudget": 0}  # thinking 비활성화 (응답 토큰 절약)
        },
    }
    # copy 모드에서는 Google Search 비활성화 (간섭 방지)
    if use_tools:
        payload["tools"] = [{"google_search": {}}]
    
    try:
        resp = requests.post(
            f"{GEMINI_CHAT_URL}?key={GEMINI_API_KEY}",
            json=payload,
            timeout=30
        )
        
        if resp.status_code == 200:
            data = resp.json()
            _track_tokens(data.get("usageMetadata", {}))
            candidates = data.get("candidates", [])
            if candidates:
                candidate = candidates[0]
                finish_reason = candidate.get("finishReason", "")
                parts = candidate.get("content", {}).get("parts", [])
                if parts:
                    return parts[0].get("text", "(빈 응답)")
                if finish_reason:
                    print(f"⚠️ Gemini 응답 차단: finishReason={finish_reason}, candidate={str(candidate)[:300]}")
                    if finish_reason == "SAFETY":
                        return "안전 필터에 의해 응답이 차단됐어. 다른 방식으로 질문해줘!"
                    elif finish_reason == "RECITATION":
                        return "저작권 관련 필터에 걸렸어. 다른 방식으로 질문해줘!"
                    return f"(응답 차단: {finish_reason})"
            print(f"⚠️ Gemini 파싱 실패 - 전체 응답: {str(data)[:500]}")
            return "(AI 응답 파싱 실패)"
        else:
            err_body = resp.text[:400]
            print(f"⚠️ Gemini API 오류 [{resp.status_code}]: {err_body}")
            if resp.status_code == 429:
                return f"[API 오류 429] 요청 한도 초과\n{err_body[:200]}"
            elif resp.status_code == 403:
                return f"[API 오류 403] 키 권한 문제\n{err_body[:200]}"
            else:
                return f"[API 오류 {resp.status_code}]\n{err_body[:200]}"
    
    except requests.exceptions.Timeout:
        return "음... 생각이 좀 오래 걸리네. 다시 한번 말해줄래?"
    except Exception as e:
        print(f"⚠️ Gemini 호출 실패: {e}")
        return f"(연결 오류: {type(e).__name__})"


# ==================== 자동 요약 생성 ====================
def _maybe_generate_summary(user_id, user_name):
    """대화가 일정량 쌓이면 자동으로 유저 프로필 요약 생성"""
    profile = ai_memory.get_user_summary(user_id)
    
    # 마지막 요약 이후 SUMMARY_INTERVAL 이상 대화했으면 요약 갱신
    if profile["total_chats"] > 0 and profile["total_chats"] % SUMMARY_INTERVAL == 0:
        # 최근 대화 50개 가져오기
        recent = ai_memory.get_recent_conversations(user_id, limit=50)
        if not recent:
            return
        
        conv_text = "\n".join([f"{'유저' if m['role']=='user' else '여우'}: {m['content']}" for m in recent])
        old_summary = profile["summary"] if profile["summary"] else "없음"
        
        summary_prompt = f"""다음은 "{user_name}"과의 최근 대화 기록이야.
기존 요약과 새 대화를 합쳐서, 이 유저의 인물 프로필을 7줄 이내로 작성해줘.

[기존 요약]
{old_summary}

[최근 대화]
{conv_text}

반드시 아래 형식 그대로 작성해:
- 성격: (이 사람은 어떤 성격인지)
- 관심사: (자주 얘기하는 주제, 좋아하는 것)
- 대화 스타일: (말투 느낌, 대화 습관, 이 사람만의 특징적인 표현)
- 나(여우)와의 관계: (어떤 사이인지, 주로 어떤 대화를 하는지)
- 기억할 만한 일: (인상적인 에피소드 1~2개)"""
        
        try:
            resp = requests.post(
                f"{GEMINI_CHAT_URL}?key={GEMINI_API_KEY}",
                json={
                    "contents": [{"role": "user", "parts": [{"text": summary_prompt}]}],
                    "generationConfig": {"maxOutputTokens": 300, "temperature": 0.3}
                },
                timeout=30
            )
            
            if resp.status_code == 200:
                data = resp.json()
                # 요약 생성도 토큰 사용량 추적
                _track_tokens(data.get("usageMetadata", {}))
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        new_summary = parts[0].get("text", "")
                        if new_summary:
                            ai_memory.save_user_summary(user_id, new_summary)
                            print(f"📝 {user_name} 프로필 요약 갱신 완료")
        except Exception as e:
            print(f"⚠️ 요약 생성 실패: {e}")


# ==================== 중복 메시지 제거 헬퍼 ====================
def _dedup_messages(messages):
    """연속으로 같은 내용의 assistant 응답이 반복되면 첫 번째만 유지"""
    import re as _re_dd
    if not messages:
        return messages
    deduped = []
    _seen_bot = set()  # 최근 본 봇 응답 (정규화)
    for msg in messages:
        if msg["role"] == "assistant":
            _norm = _re_dd.sub(r'[ㅋㅎㅠㅜ\s?!.,~]+', '', msg["content"]).strip()
            if _norm in _seen_bot:
                continue  # 중복 봇 응답 건너뛰기
            _seen_bot.add(_norm)
        else:
            # user 메시지가 오면 봇 중복 추적 초기화 (다른 맥락)
            _seen_bot.clear()
        deduped.append(msg)
    return deduped


# ==================== 메인 대화 함수 ====================
def chat(user_id, user_name, message, room_id=None):
    """AI와 대화 (장기 기억 + 단기 기억 + 벡터 RAG 결합)
    
    Args:
        user_id: 유저 고유 ID
        user_name: 유저 닉네임
        message: 유저 메시지
        room_id: 방 ID (copy 모드 확인용, None이면 일반 모드)
    
    Returns:
        str: AI 응답 텍스트
    """
    
    # 폴백 이름이면 DB에서 실제 이름 복구 시도
    if not user_name or user_name.startswith("사용자_"):
        try:
            conn = ai_memory.get_db()
            cur = conn.cursor()
            cur.execute("SELECT name FROM users WHERE user_id = ?", (user_id,))
            row = cur.fetchone()
            conn.close()
            if row and row[0] and not row[0].startswith("사용자_"):
                user_name = row[0]
                print(f"[AI chat] DB에서 닉네임 복구: {user_name}")
        except Exception:
            pass
    
    # copy 모드 체크
    copy_info = get_copy_mode(room_id) if room_id else None
    
    if copy_info:
        # ===== COPY 모드: 대량 대화 로그 기반 말투 재현 =====
        target_uid = copy_info["user_id"]
        target_name = copy_info["name"]
        
        # copy 모드에서 메시지의 봇 이름 제거
        import re as _re
        message = _re.sub(r'여우야|여우아|여우', '', message).strip()
        if not message:
            message = "뭐해?"
        
        # 저장된 프로필 기반 시스템 프롬프트 (가벼움)
        memories = []
        system_prompt = _build_copy_prompt(copy_info)
        
        # 최근 단톡방 대화를 시스템 프롬프트에 텍스트로 추가
        room_recent = ai_memory.get_room_recent_messages(limit=20)
        room_lines = []
        for m in room_recent:
            clean = _re.sub(r'여우야|여우아|여우', '', m["content"]).strip()
            if not clean:
                continue
            if m["role"] == "user":
                room_lines.append(f'{m["user_name"]}: {clean}')
            else:
                room_lines.append(f'여우(봇): {clean}')
        
        if room_lines:
            system_prompt += f"\n\n[지금 단톡방에서 오가는 대화]\n" + "\n".join(room_lines)
        
        # 본인과의 직접 대화 히스토리 (대화 맥락 유지)
        raw_recent = ai_memory.get_recent_conversations(user_id, limit=10)
        recent = [{"role": m["role"], "content": m["content"]} for m in raw_recent]
    else:
        # ===== 일반 모드: 여우 성격 (개선된 자율성) =====
        
        # 1) 장기 기억에서 관련 대화 검색
        memories = ai_memory.recall_memories(user_id, message, top_k=5)
        
        # 2) 최근 대화 (단기 기억) 가져오기 + 연속 중복 assistant 응답 제거
        raw_recent = ai_memory.get_recent_conversations(user_id, limit=20)
        recent = _dedup_messages(raw_recent)[-12:]
        
        # 과거 봇 응답에서 빈 따옴표("") 패턴 정리 — AI가 패턴을 따라하는 것 방지
        for m in recent:
            if m["role"] == "assistant" and '""' in m["content"]:
                m["content"] = m["content"].replace('""', user_name)
        
        # 3) RAG 기반 시스템 프롬프트 구성 (스타일 샘플 + 대화쌍 + 단톡방 흐름 포함)
        system_prompt = _build_system_prompt(user_id, user_name)
        
        # 장기 기억이 있으면 시스템 프롬프트에 추가
        if memories:
            memory_lines = []
            for m in memories:
                prefix = "유저" if m["role"] == "user" else BOT_NAME
                memory_lines.append(f"- ({m['days_ago']}일 전, 유사도:{m['similarity']:.0%}) {prefix}: {m['content'][:80]}")
            system_prompt += f"\n\n[관련된 과거 대화 기억]\n" + "\n".join(memory_lines)
    
    # 4) Gemini 호출 + 마크다운 변환
    if copy_info:
        # copy 모드: Google Search 항상 활성화 (모델이 필요할 때만 자동 사용)
        reply = md_to_text(_call_gemini(system_prompt, recent, message, use_tools=True, max_tokens=150, temperature=0.7))
        
        # 앵무새 감지: 응답이 사용자 메시지와 거의 같으면 재시도
        import re as _re_parrot
        _msg_clean = _re_parrot.sub(r'[ㅋㅎ\s?!.,~]+', '', message)
        _reply_clean = _re_parrot.sub(r'[ㅋㅎ\s?!.,~]+', '', reply)
        if _msg_clean and _reply_clean and (_msg_clean in _reply_clean or _reply_clean in _msg_clean):
            retry_msg = f"상대가 '{message}'라고 했어. 이 말을 따라하지 말고, 너({copy_info['name']})의 생각을 말해."
            reply = md_to_text(_call_gemini(system_prompt, recent, retry_msg, use_tools=True, max_tokens=150, temperature=0.9))
    else:
        reply = md_to_text(_call_gemini(system_prompt, recent, message, use_tools=True))
        
        # 반복 응답 감지: 최근 assistant 응답과 동일하면 재생성
        import re as _re_repeat
        _reply_norm = _re_repeat.sub(r'[ㅋㅎㅠㅜ\s?!.,~]+', '', reply).strip()
        _recent_bot_msgs = [m["content"] for m in recent if m["role"] == "assistant"][-5:]
        _is_repeat = False
        for _prev in _recent_bot_msgs:
            _prev_norm = _re_repeat.sub(r'[ㅋㅎㅠㅜ\s?!.,~]+', '', _prev).strip()
            if _prev_norm and _reply_norm and (_prev_norm == _reply_norm or _reply_norm in _prev_norm or _prev_norm in _reply_norm):
                _is_repeat = True
                break
        
        if _is_repeat:
            # 1차 재시도: 반복하지 말라고 명시 + temperature 높임
            anti_repeat_msg = f"(시스템: 너는 방금 '{reply}'라고 했어. 이 말을 절대 반복하지 마. 완전히 다른 새로운 말을 해.) {message}"
            reply = md_to_text(_call_gemini(system_prompt, recent, anti_repeat_msg, use_tools=True, temperature=1.2))
            
            # 2차 체크: 여전히 반복이면 한번 더 시도
            _reply_norm2 = _re_repeat.sub(r'[ㅋㅎㅠㅜ\s?!.,~]+', '', reply).strip()
            for _prev in _recent_bot_msgs:
                _prev_norm = _re_repeat.sub(r'[ㅋㅎㅠㅜ\s?!.,~]+', '', _prev).strip()
                if _prev_norm and _reply_norm2 and (_prev_norm == _reply_norm2 or _reply_norm2 in _prev_norm or _prev_norm in _reply_norm2):
                    reply = md_to_text(_call_gemini(system_prompt, [], f"'{message}'에 대해 자연스럽게 대답해줘. 이전 대화와 전혀 다르게.", use_tools=True, temperature=1.5))
                    break
    
    # 5) copy 모드면 이모지/이모티콘 강제 제거
    if copy_info:
        reply = _strip_emojis(reply)
    
    # 5-0) AI가 빈 따옴표로 이름을 출력하는 버그 강제 수정
    import re as _re_quotes
    if user_name:
        reply = _re_quotes.sub(r'["""\u201c\u201d]{2}|[\'\'\u2018\u2019]{2}|「」|\'{2}|"{2}', user_name, reply)
    
    # 5-1) 반복 문장 제거 (같은 문장이 2번 이상 나오면 첫 번째만 유지)
    import re as _re2
    sentences = _re2.split(r'(?<=[.!?~ㅋㅎ])\s+', reply)
    seen = set()
    unique_sentences = []
    for s in sentences:
        s_clean = s.strip()
        if not s_clean:
            continue
        # 정규화해서 비교 (공백, ㅋㅎ 개수 무시)
        s_norm = _re2.sub(r'[ㅋㅎ\s]+', '', s_clean)
        if s_norm not in seen:
            seen.add(s_norm)
            unique_sentences.append(s_clean)
    reply = ' '.join(unique_sentences).strip()
    
    # C) 연속 공백 정리
    reply = _re2.sub(r'\s{2,}', ' ', reply).strip()
    
    # 제거 후 빈 응답이면 원복
    if not reply:
        reply = md_to_text(_call_gemini(system_prompt, recent, message, use_tools=True))
    
    # 6) AI 응답 장기 기억에 저장 (copy 모드도 저장 — 프로필 기반이므로 안전)
    ai_memory.store_memory(user_id, user_name, "assistant", reply)
    
    # 7) 주기적 요약 생성 (백그라운드) - 일반 모드에서만
    if not copy_info:
        threading.Thread(
            target=_maybe_generate_summary,
            args=(user_id, user_name),
            daemon=True
        ).start()
    
    return reply


# ==================== 컨텍스트 디버그 ====================
def debug_context(user_id, user_name, message, room_id=None):
    """디버그용: Gemini에 전달될 컨텍스트를 텍스트로 반환 (API 호출 없음)
    
    Args:
        user_id: 유저 고유 ID
        user_name: 유저 닉네임
        message: 테스트할 메시지
        room_id: 방 ID
    
    Returns:
        str: 컨텍스트 디버그 텍스트
    """
    import re as _re_dbg
    
    lines = []
    
    # copy 모드 체크
    copy_info = get_copy_mode(room_id) if room_id else None
    
    if copy_info:
        target_uid = copy_info["user_id"]
        target_name = copy_info["name"]
        profile = copy_info.get("profile", "(프로필 없음)")
        lines.append(f"[모드] COPY ({target_name}) - 프로필 캐시 방식")
        system_prompt = _build_copy_prompt(copy_info)
        recent = []
    else:
        lines.append("[모드] 일반 (여우)")
        log_count = 0
        system_prompt = _build_system_prompt(user_id, user_name)
        memories = ai_memory.recall_memories(user_id, message, top_k=5)
        if memories:
            memory_lines_dbg = []
            for m in memories:
                prefix = "유저" if m["role"] == "user" else BOT_NAME
                memory_lines_dbg.append(f"- ({m['days_ago']}일전,{m['similarity']:.0%}) {prefix}: {m['content'][:80]}")
            system_prompt += f"\n\n[관련된 과거 대화 기억]\n" + "\n".join(memory_lines_dbg)
        raw_recent = ai_memory.get_recent_conversations(user_id, limit=20)
        recent = _dedup_messages(raw_recent)[-12:]
    
    # COPY 모드: 프로필 + 시스템 프롬프트 표시
    if copy_info:
        lines.append(f"\n{'='*20}")
        lines.append(f"[캐시된 프로필] ({len(profile)}자)")
        lines.append(f"{'='*20}")
        # 프로필 전문 표시 (이제 짧으니까)
        if len(profile) > 1500:
            lines.append(profile[:1500] + "\n...(이하 생략)...")
        else:
            lines.append(profile)
        
        lines.append(f"\n[시스템 프롬프트 총 길이] {len(system_prompt)}자")
    else:
        # 일반 모드: 시스템 프롬프트 요약
        lines.append(f"\n{'='*20}")
        lines.append(f"[시스템 프롬프트] ({len(system_prompt)}자)")
        lines.append(f"{'='*20}")
        if len(system_prompt) > 800:
            lines.append(system_prompt[:400])
            lines.append(f"  ... (중략 {len(system_prompt)-800}자) ...")
            lines.append(system_prompt[-400:])
        else:
            lines.append(system_prompt)
        
        # 대화 히스토리
        lines.append(f"\n{'='*20}")
        lines.append(f"[대화 히스토리] ({len(recent)}개)")
        lines.append(f"{'='*20}")
        for i, m in enumerate(recent):
            role_tag = "USR" if m["role"] == "user" else "BOT"
            lines.append(f"  {i+1}. [{role_tag}] {m['content'][:100]}")
        
        # 역할 교대 시뮬레이션
        merged_roles = []
        for m in recent:
            g_role = "user" if m["role"] == "user" else "model"
            if merged_roles and merged_roles[-1] == g_role:
                merged_roles[-1] = f"{g_role}(병합)"
            else:
                merged_roles.append(g_role)
        if merged_roles and merged_roles[-1].startswith("user"):
            merged_roles[-1] = "user(병합+현재)"
        else:
            merged_roles.append("user(현재)")
        lines.append(f"\n[역할 교대]")
        lines.append(" → ".join(merged_roles))
        
        # 장기 기억
        mem = ai_memory.recall_memories(user_id, message, top_k=5)
        lines.append(f"\n[장기 기억 검색] \"{message}\" → {len(mem)}건")
        for m in mem:
            role_tag = "USR" if m["role"] == "user" else "BOT"
            lines.append(f"  [{role_tag}] ({m['days_ago']}일전, 유사도:{m['similarity']:.0%}) {m['content'][:80]}")
    
    lines.append(f"\n[입력 메시지] \"{message}\"")
    
    return "\n".join(lines)


# ==================== 선제 대화 전용 함수 ====================
# 최근 선제 대화 기록 (유저별로 마지막 3개 저장, 반복 방지용)
_proactive_history = {}  # {user_id: ["이전 선제 대화1", "이전 선제 대화2", ...]}

# 선제 대화 화제 목록 (랜덤으로 선택)
_PROACTIVE_TOPICS = [
    # 안부/일상
    "안부를 물어봐", "오늘 뭐 했는지 물어봐", "밥 먹었는지 물어봐",
    "요즘 어떻게 지내는지 물어봐", "오늘 날씨 얘기를 꺼내봐",
    # 장난/유머
    "장난스럽게 놀려봐", "웃긴 드립을 쳐봐", "황당한 질문을 던져봐",
    "가볍게 시비를 걸어봐 (장난으로)", "갑자기 엉뚱한 선언을 해봐",
    # 관심/질문
    "요즘 뭐에 빠져 있는지 물어봐", "좋아하는 음식 얘기를 꺼내봐",
    "최근에 뭐 재밌는 거 봤는지 물어봐", "게임이나 취미 얘기를 해봐",
    "요즘 듣는 노래가 뭔지 물어봐", "주말에 뭐 할 건지 물어봐",
    # 감성/공감
    "가벼운 고민 상담을 해줘", "칭찬이나 응원을 해줘",
    "감성적인 한마디를 해봐", "최근에 느낀 걸 공유해봐",
    # 화제 이어가기
    "최근 대화에서 나왔던 화제를 이어가봐", "전에 한 대화의 후속 질문을 해봐",
    # TMI/잡담
    "가볍게 TMI를 공유해봐", "갑자기 궁금한 걸 물어봐",
    "아무 맥락 없이 신기한 사실을 알려줘", "자기 취향을 고백해봐",
    "갑자기 추천을 해줘 (음식, 영화, 노래 등)", "오늘 기분이 어떤지 말해봐",
    # 반응 유도
    "논쟁거리를 던져봐 (가벼운 거)", "이거 아냐고 물어봐 (신기한 사실)",
    "밸런스 게임을 제안해봐", "갑자기 퀴즈를 내봐",
]

def proactive_chat(user_id, user_name):
    """선제 대화 전용 - 최근 단톡방 대화 흐름을 읽고 맥락에 맞게 끼어듦
    
    Args:
        user_id: 대상 유저 ID
        user_name: 대상 유저 닉네임
    
    Returns:
        str: AI 선제 대화 응답
    """
    import random as _rand
    
    # 1) 단톡방 최근 대화 흐름 가져오기 (핵심: 전체 방 대화)
    room_msgs = ai_memory.get_room_recent_messages(limit=50)
    
    # 2) 해당 유저와의 최근 대화 (개인 맥락)
    recent = ai_memory.get_recent_conversations(user_id, limit=8)
    
    # 3) 단톡방 대화를 텍스트로 구성
    if room_msgs:
        room_text = "\n".join([
            f'  {m["user_name"]}: {m["content"][:100]}' if m["role"] == "user"
            else f'  여우: {m["content"][:100]}'
            for m in room_msgs
        ])
    else:
        room_text = "(조용한 상태)"
    
    # 4) 시스템 프롬프트 구성
    system_prompt = _build_system_prompt(user_id, user_name)
    
    # 5) 이전 선제 대화 반복 방지
    prev_list = _proactive_history.get(user_id, [])
    if prev_list:
        avoid_text = "\n".join([f"- {p[:60]}" for p in prev_list])
        system_prompt += f"\n\n[최근에 네가 먼저 했던 말 — 이것과 비슷한 말 금지]\n{avoid_text}"
    
    # 6) 선제 대화 프롬프트 (대화 흐름 기반)
    # 대화가 있으면 맥락 기반, 없으면 자유 화제
    if room_msgs and len(room_msgs) >= 2:
        proactive_prompt = f"""(시스템: 아래는 단톡방의 최근 대화 흐름이야.

{room_text}

지금 {user_name}에게 자연스럽게 말을 걸어줘.
- 위 대화 흐름을 읽고 맥락에 맞는 한마디를 해
- 대화 주제에 대한 너의 의견, 리액션, 질문, 공감 등 자유롭게
- 누군가 한 말에 대해 반응해도 되고, 흐름을 이어가도 됨
- 짧고 자연스럽게. 한두 문장이면 충분해
- 이전에 했던 말과 비슷한 패턴 금지)"""
    else:
        # 대화가 없으면 자유 화제
        topic = _rand.choice(_PROACTIVE_TOPICS)
        proactive_prompt = f"(시스템: 단톡방이 조용해. {user_name}에게 먼저 말을 걸어줘. {topic}. 짧고 자연스럽게 한마디만.)"
    
    # 7) Gemini 호출
    reply = md_to_text(_call_gemini(system_prompt, recent, proactive_prompt))
    
    # 7-1) 선제 대화 반복 감지: 최근 봇 응답 및 히스토리와 비교
    import re as _re_pro
    _reply_norm = _re_pro.sub(r'[ㅋㅎㅠㅜ\s?!.,~]+', '', reply).strip()
    _prev_list = _proactive_history.get(user_id, [])
    _recent_bot = [m["content"] for m in recent if m.get("role") == "assistant"][-5:]
    _all_prev = _prev_list + _recent_bot
    
    _is_repeat = False
    for _prev in _all_prev:
        _prev_norm = _re_pro.sub(r'[ㅋㅎㅠㅜ\s?!.,~]+', '', _prev).strip()
        if _prev_norm and _reply_norm and (_prev_norm == _reply_norm or _reply_norm in _prev_norm or _prev_norm in _reply_norm):
            _is_repeat = True
            break
    
    if _is_repeat:
        anti_prompt = f"(시스템: '{reply}'는 이미 한 말이야. 완전히 다른 새로운 말을 해. 절대 반복 금지.) {proactive_prompt}"
        reply = md_to_text(_call_gemini(system_prompt, recent, anti_prompt, temperature=1.2))
    
    # 8) 선제 대화 응답을 장기기억에 저장
    ai_memory.store_memory(user_id, user_name, "assistant", reply)
    
    # 9) 선제 대화 히스토리에 기록 (최대 8개 유지)
    if user_id not in _proactive_history:
        _proactive_history[user_id] = []
    _proactive_history[user_id].append(reply)
    if len(_proactive_history[user_id]) > 10:
        _proactive_history[user_id] = _proactive_history[user_id][-8:]
    
    return reply


# ==================== 일본어 선생 모드 ====================
_user_jlpt_level = {}  # {user_id: int(1~5)}
_japanese_chat_history = {}  # {user_id: [{"role": ..., "content": ...}, ...]}

_JLPT_PROMPTS = {
    5: """JLPT N5 (입문) 수준으로 가르쳐줘.
- 히라가나/카타카나 위주, 아주 기초적인 한자만 사용
- 짧은 문장, 기본 인사/자기소개/숫자/날짜 수준
- 모든 일본어에 후리가나(읽는법)를 괄호로 표기
- 발음을 한글 표기로 함께 제공 (예: ありがとう → 아리가토우)
- 한국어 해석을 항상 함께 제공""",
    4: """JLPT N4 (초급) 수준으로 가르쳐줘.
- 기초 한자 ~300자, 기본 문법(て형, ない형, た형 등)
- 일상 회화 수준의 문장
- 새로운 한자나 어려운 단어에 후리가나 표기
- 발음을 한글 표기로 함께 제공 (예: 食べます → 타베마스)
- 한국어 해석을 함께 제공""",
    3: """JLPT N3 (중급) 수준으로 가르쳐줘.
- 한자 ~600자, 중급 문법(가정형, 수동형, 사역형 등)
- 자연스러운 일상/업무 회화 수준
- 어려운 단어에만 후리가나 표기
- 핵심 표현 위주로 한국어 해석 제공""",
    2: """JLPT N2 (중상급) 수준으로 가르쳐줘.
- 한자 ~1000자, 고급 문법과 경어 포함
- 뉴스/비즈니스 수준의 문장 사용 가능
- 후리가나 최소화, 난이도 높은 한자에만 표기
- 문맥상 필요할 때만 한국어 보충""",
    1: """JLPT N1 (상급) 수준으로 가르쳐줘.
- 제한 없는 한자/문법 사용, 관용구/사자성어/문어체 포함
- 원어민에 가까운 자연스러운 일본어
- 후리가나 없이 진행
- 기본적으로 일본어로만 대화하고, 요청 시에만 한국어 해석 제공""",
}


def set_jlpt_level(user_id, level):
    """유저의 JLPT 레벨 설정 (1~5)"""
    if level < 1 or level > 5:
        return None
    _user_jlpt_level[user_id] = level
    _japanese_chat_history.pop(user_id, None)
    return level


def get_jlpt_level(user_id):
    """유저의 현재 JLPT 레벨 반환 (기본 N5)"""
    return _user_jlpt_level.get(user_id, 5)


def japanese_chat(user_id, user_name, message):
    """일본어 선생 페르소나로 대화"""
    level = get_jlpt_level(user_id)
    level_prompt = _JLPT_PROMPTS[level]

    system_prompt = f"""너는 친절하고 유능한 일본어 선생님이야. 이름은 "키라라(きらら) 선생님".
카카오톡으로 학생에게 일본어를 가르치고 있어.
지금 대화하는 학생의 이름은 "{user_name}"이야.

[현재 학생의 레벨: JLPT N{level}]
{level_prompt}

[수업 방침]
- 학생이 일본어로 질문하면 일본어 실력을 칭찬하거나 자연스럽게 교정해줘
- 학생이 한국어로 질문하면 해당 내용을 일본어로 어떻게 말하는지 가르쳐줘
- 문법 설명은 예문과 함께 간결하게
- 답변은 카톡 대화에 맞게 적당한 길이로 (너무 길지 않게)
- 학생이 틀린 부분이 있으면 부드럽게 교정해줘
- 가끔 관련된 단어나 표현을 추가로 알려줘"""

    if user_id not in _japanese_chat_history:
        _japanese_chat_history[user_id] = []

    recent = _japanese_chat_history[user_id][-10:]

    reply = md_to_text(_call_gemini(system_prompt, recent, message, use_tools=False, max_tokens=1500, temperature=0.7))

    _japanese_chat_history.setdefault(user_id, []).append({"role": "user", "content": message})
    _japanese_chat_history[user_id].append({"role": "assistant", "content": reply})
    if len(_japanese_chat_history[user_id]) > 30:
        _japanese_chat_history[user_id] = _japanese_chat_history[user_id][-20:]

    return reply


def japanese_translate(user_id, text):
    """한국어(또는 기타 언어) 텍스트를 일본어로 번역 (한→일)"""
    level = get_jlpt_level(user_id)

    system_prompt = f"""너는 전문 한일 번역가야.
주어진 텍스트를 자연스러운 일본어로 번역해줘.

[출력 형식]
1. 일본어 번역문
2. 읽는 법 (히라가나)
3. 발음 (한글 표기, 예: たべます → 타베마스)
4. 단어별 해설 (핵심 단어 2~4개만, 간결하게)

[규칙]
- 의역보다 자연스러운 일본어 표현을 우선
- JLPT N{level} 수준의 학습자가 이해할 수 있도록 설명
- 카톡 메시지에 맞게 간결하게 작성
- 여러 표현이 가능하면 가장 자연스러운 것 하나만 제시"""

    reply = md_to_text(_call_gemini(system_prompt, [], text, use_tools=False, max_tokens=1000, temperature=0.3))
    return reply


def japanese_to_korean(user_id, text):
    """일본어 텍스트를 한국어로 번역 (일→한)"""
    level = get_jlpt_level(user_id)

    system_prompt = f"""너는 전문 일한 번역가야.
주어진 일본어 텍스트를 자연스러운 한국어로 번역해줘.

[출력 형식]
1. 한국어 번역문
2. 원문 읽는 법 (히라가나)
3. 핵심 단어/문법 해설 (2~4개만, 간결하게)

[규칙]
- 자연스러운 한국어 표현을 우선
- JLPT N{level} 수준의 학습자가 이해할 수 있도록 문법/단어 설명
- 카톡 메시지에 맞게 간결하게 작성
- 한자가 있으면 읽는 법도 알려줘"""

    reply = md_to_text(_call_gemini(system_prompt, [], text, use_tools=False, max_tokens=1000, temperature=0.3))
    return reply
