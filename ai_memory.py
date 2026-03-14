"""
AI 장기 기억 모듈 (ai_memory.py)
- Gemini Embedding API로 대화를 벡터로 변환
- SQLite(fishing.db)에 벡터 저장
- numpy 코사인 유사도로 의미 기반 검색
- irispy.py / ai_chat.py에서 import하여 사용
"""

import sqlite3
import json
import time
import requests
import numpy as np

# ==================== Gemini API 설정 ====================
GEMINI_API_KEY = "AIzaSyDDvj9u8bUoWEREIvvONVTEif_ugWj-mQE"
GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent"

# 기억 설정
MAX_MEMORIES_PER_USER = 5000   # 유저당 최대 기억 수
MEMORY_RETENTION_DAYS = 180    # 기억 보존 기간 (일)
SIMILARITY_THRESHOLD = 0.35    # 최소 유사도 (이 이하는 무관한 기억으로 판단)

# ==================== DB 연결 ====================
def get_db():
    """fishing.db에 연결 (기존 DB와 동일)"""
    conn = sqlite3.connect('fishing.db', check_same_thread=False, timeout=30, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_memory_tables():
    """AI 기억 관련 테이블 생성 (봇 시작 시 1회 호출)"""
    conn = get_db()
    
    # 벡터 기억 테이블
    conn.execute('''CREATE TABLE IF NOT EXISTS ai_memory (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        user_name TEXT,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        embedding TEXT,
        created_at REAL DEFAULT 0
    )''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_aimem_user ON ai_memory(user_id)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_aimem_time ON ai_memory(created_at)')
    
    # 유저별 AI 프로필 (요약 메모 + 통계 + 센트로이드 캐시)
    conn.execute('''CREATE TABLE IF NOT EXISTS ai_user_profiles (
        user_id TEXT PRIMARY KEY,
        summary TEXT DEFAULT '',
        total_chats INTEGER DEFAULT 0,
        last_chat_at REAL DEFAULT 0,
        last_summary_at REAL DEFAULT 0,
        centroid TEXT DEFAULT NULL,
        embed_count INTEGER DEFAULT 0
    )''')
    
    # 기존 테이블에 centroid/embed_count 컬럼이 없으면 추가 (마이그레이션)
    try:
        conn.execute("SELECT centroid FROM ai_user_profiles LIMIT 1")
    except sqlite3.OperationalError:
        conn.execute("ALTER TABLE ai_user_profiles ADD COLUMN centroid TEXT DEFAULT NULL")
        conn.execute("ALTER TABLE ai_user_profiles ADD COLUMN embed_count INTEGER DEFAULT 0")
        print("📦 ai_user_profiles에 centroid, embed_count 컬럼 추가 완료")
    
    # copy_profile 컬럼 마이그레이션
    try:
        conn.execute("SELECT copy_profile FROM ai_user_profiles LIMIT 1")
    except sqlite3.OperationalError:
        conn.execute("ALTER TABLE ai_user_profiles ADD COLUMN copy_profile TEXT DEFAULT NULL")
        conn.execute("ALTER TABLE ai_user_profiles ADD COLUMN copy_profile_at REAL DEFAULT 0")
        print("📦 ai_user_profiles에 copy_profile, copy_profile_at 컬럼 추가 완료")
    
    # API 토큰 사용량 기록 테이블
    conn.execute('''CREATE TABLE IF NOT EXISTS api_token_usage (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prompt_tokens INTEGER DEFAULT 0,
        response_tokens INTEGER DEFAULT 0,
        created_at REAL DEFAULT 0
    )''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_token_time ON api_token_usage(created_at)')
    
    conn.close()
    print("🧠 AI 장기 기억 테이블 초기화 완료")


# ==================== 임베딩 (텍스트 → 벡터) ====================
def get_embedding(text):
    """Gemini Embedding API로 텍스트를 768차원 벡터로 변환"""
    try:
        resp = requests.post(
            f"{GEMINI_EMBED_URL}?key={GEMINI_API_KEY}",
            json={
                "model": "models/gemini-embedding-001",
                "content": {"parts": [{"text": text}]}
            },
            timeout=10
        )
        if resp.status_code == 200:
            return resp.json()["embedding"]["values"]
        else:
            print(f"⚠️ 임베딩 API 오류: {resp.status_code} - {resp.text[:200]}")
            return None
    except Exception as e:
        print(f"⚠️ 임베딩 실패: {e}")
        return None


# ==================== 코사인 유사도 ====================
def cosine_similarity(a, b):
    """두 벡터 간 코사인 유사도 계산 (-1 ~ 1)"""
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


# ==================== 센트로이드 증분 업데이트 ====================
def _update_centroid_incremental(conn, user_id, new_embedding):
    """새 임베딩이 들어올 때 센트로이드를 증분 업데이트
    
    공식: new_centroid = (old_centroid × N + new_vector) / (N + 1)
    매번 전체를 다시 계산하지 않고, 새 벡터 하나만 반영.
    """
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT centroid, embed_count FROM ai_user_profiles WHERE user_id = ?",
            (user_id,)
        )
        row = cur.fetchone()
        
        new_vec = np.array(new_embedding, dtype=np.float32)
        
        if row and row[0] and row[1] and row[1] > 0:
            # 기존 센트로이드가 있으면 증분 업데이트
            old_centroid = np.array(json.loads(row[0]), dtype=np.float32)
            n = row[1]
            updated_centroid = (old_centroid * n + new_vec) / (n + 1)
            
            conn.execute(
                "UPDATE ai_user_profiles SET centroid = ?, embed_count = ? WHERE user_id = ?",
                (json.dumps(updated_centroid.tolist()), n + 1, user_id)
            )
        else:
            # 처음이면 새 벡터가 곧 센트로이드
            conn.execute("""
                INSERT INTO ai_user_profiles (user_id, centroid, embed_count)
                VALUES (?, ?, 1)
                ON CONFLICT(user_id) DO UPDATE SET
                    centroid = ?,
                    embed_count = 1
            """, (user_id, json.dumps(new_vec.tolist()), json.dumps(new_vec.tolist())))
    except Exception as e:
        print(f"⚠️ 센트로이드 증분 업데이트 실패: {e}")


# ==================== 기억 저장 ====================
def store_memory(user_id, user_name, role, content):
    """대화를 벡터화하여 장기 기억에 저장
    
    Args:
        user_id: 유저 고유 ID
        user_name: 유저 닉네임
        role: 'user' 또는 'assistant'
        content: 대화 내용
    
    Returns:
        True: 저장 성공, False: 실패
    """
    # 너무 짧은 메시지는 저장하지 않음 (의미 없는 벡터 방지)
    if len(content.strip()) < 3:
        return False
    
    embedding = get_embedding(content)
    emb_json = json.dumps(embedding) if embedding else None
    
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO ai_memory (user_id, user_name, role, content, embedding, created_at) VALUES (?,?,?,?,?,?)",
            (user_id, user_name, role, content, emb_json, time.time())
        )
        
        # 유저 프로필 통계 업데이트
        conn.execute("""
            INSERT INTO ai_user_profiles (user_id, total_chats, last_chat_at) 
            VALUES (?, 1, ?)
            ON CONFLICT(user_id) DO UPDATE SET 
                total_chats = total_chats + 1,
                last_chat_at = ?
        """, (user_id, time.time(), time.time()))
        
        # 센트로이드 증분 업데이트 (유저 발화 + 임베딩 성공 시)
        if role == "user" and embedding and len(content.strip()) >= 5:
            _update_centroid_incremental(conn, user_id, embedding)
        
        # 오래된 기억 정리 (유저당 MAX 초과 시)
        conn.execute("""
            DELETE FROM ai_memory WHERE id IN (
                SELECT id FROM ai_memory WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT -1 OFFSET ?
            )
        """, (user_id, MAX_MEMORIES_PER_USER))
        
        return True
    except Exception as e:
        print(f"⚠️ 기억 저장 실패: {e}")
        return False
    finally:
        conn.close()


# ==================== 장기 기억 검색 ====================
def recall_memories(user_id, query, top_k=5):
    """질문과 의미적으로 유사한 과거 대화를 검색
    
    Args:
        user_id: 검색 대상 유저 ID
        query: 검색 질문
        top_k: 반환할 최대 결과 수
    
    Returns:
        list: [{"content", "role", "similarity", "days_ago"}, ...]
    """
    query_vec = get_embedding(query)
    if not query_vec:
        return []
    
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT content, role, embedding, created_at FROM ai_memory WHERE user_id = ? AND embedding IS NOT NULL",
            (user_id,)
        )
        rows = cur.fetchall()
    finally:
        conn.close()
    
    if not rows:
        return []
    
    now = time.time()
    scored = []
    
    for content, role, emb_json, ts in rows:
        try:
            emb = json.loads(emb_json)
        except (json.JSONDecodeError, TypeError):
            continue
        
        sim = cosine_similarity(query_vec, emb)
        
        # 최소 유사도 필터
        if sim < SIMILARITY_THRESHOLD:
            continue
        
        age_days = (now - ts) / 86400
        # 최신성 보너스: 최근 대화일수록 약간의 가산점
        recency_bonus = max(0.0, 0.05 * (1 - age_days / MEMORY_RETENTION_DAYS))
        
        scored.append({
            "content": content,
            "role": role,
            "similarity": sim,
            "score": sim + recency_bonus,
            "days_ago": int(age_days),
            "timestamp": ts
        })
    
    # 종합 점수 기준 정렬
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# ==================== 최근 대화 가져오기 (단기 기억) ====================
def get_recent_conversations(user_id, limit=10):
    """최근 N개 대화 가져오기 (시간순)
    
    Returns:
        list: [{"role": "user"/"assistant", "content": "..."}, ...]
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT role, content FROM ai_memory WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, limit)
        )
        rows = cur.fetchall()
    finally:
        conn.close()
    
    # 시간 역순 → 시간순으로 뒤집기
    return [{"role": r, "content": c} for r, c in reversed(rows)]


# ==================== 유저 프로필/요약 ====================
def get_user_summary(user_id):
    """유저의 AI 프로필 요약 가져오기"""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("SELECT summary, total_chats, last_chat_at FROM ai_user_profiles WHERE user_id = ?", (user_id,))
        row = cur.fetchone()
        if row:
            return {"summary": row[0], "total_chats": row[1], "last_chat_at": row[2]}
        return {"summary": "", "total_chats": 0, "last_chat_at": 0}
    finally:
        conn.close()


def save_user_summary(user_id, summary):
    """유저 프로필 요약 저장 (Gemini가 생성한 요약)"""
    conn = get_db()
    try:
        conn.execute("""
            INSERT INTO ai_user_profiles (user_id, summary, last_summary_at) 
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET 
                summary = ?,
                last_summary_at = ?
        """, (user_id, summary, time.time(), summary, time.time()))
    finally:
        conn.close()


# ==================== Copy 프로필 DB 저장/조회 ====================
def get_copy_profile(user_id):
    """DB에서 캐시된 copy 프로필 조회
    
    Returns:
        dict: {"profile": str, "created_at": float} or None
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("SELECT copy_profile, copy_profile_at FROM ai_user_profiles WHERE user_id = ?", (user_id,))
        row = cur.fetchone()
        if row and row[0]:
            return {"profile": row[0], "created_at": row[1]}
        return None
    finally:
        conn.close()


def save_copy_profile(user_id, profile):
    """copy 프로필을 DB에 저장"""
    conn = get_db()
    try:
        conn.execute("""
            INSERT INTO ai_user_profiles (user_id, copy_profile, copy_profile_at) 
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET 
                copy_profile = ?,
                copy_profile_at = ?
        """, (user_id, profile, time.time(), profile, time.time()))
    finally:
        conn.close()


# ==================== 기억 통계 ====================
def get_memory_stats(user_id):
    """유저의 기억 통계"""
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM ai_memory WHERE user_id = ?", (user_id,))
        total = cur.fetchone()[0]
        
        cur.execute("SELECT MIN(created_at), MAX(created_at) FROM ai_memory WHERE user_id = ?", (user_id,))
        row = cur.fetchone()
        oldest = row[0] if row[0] else 0
        newest = row[1] if row[1] else 0
        
        return {
            "total_memories": total,
            "oldest_days": int((time.time() - oldest) / 86400) if oldest else 0,
            "newest_days": int((time.time() - newest) / 86400) if newest else 0
        }
    finally:
        conn.close()


# ==================== 기억 삭제 ====================
def forget_all(user_id):
    """유저의 모든 AI 기억 삭제"""
    conn = get_db()
    try:
        conn.execute("DELETE FROM ai_memory WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM ai_user_profiles WHERE user_id = ?", (user_id,))
        return True
    except Exception as e:
        print(f"⚠️ 기억 삭제 실패: {e}")
        return False
    finally:
        conn.close()


# ==================== 오래된 기억 정리 ====================
def cleanup_old_memories():
    """보존 기간 초과한 기억 일괄 삭제"""
    cutoff = time.time() - (MEMORY_RETENTION_DAYS * 86400)
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM ai_memory WHERE created_at < ?", (cutoff,))
        deleted = cur.rowcount
        if deleted > 0:
            print(f"🧹 오래된 기억 {deleted}건 정리 완료")
        return deleted
    finally:
        conn.close()


# ==================== API 토큰 사용량 ====================
def save_token_usage(prompt_tokens, response_tokens):
    """API 호출 1건의 토큰 사용량을 DB에 기록"""
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO api_token_usage (prompt_tokens, response_tokens, created_at) VALUES (?,?,?)",
            (prompt_tokens, response_tokens, time.time())
        )
    except Exception as e:
        print(f"⚠️ 토큰 사용량 저장 실패: {e}")
    finally:
        conn.close()


def get_token_stats():
    """토큰 사용량 통계 조회 (전체 누적 + 오늘 + RPM/RPD)
    
    Returns:
        dict: {
            "total_prompt", "total_response", "total_requests",
            "today_prompt", "today_response", "today_requests",
            "last_prompt", "last_response",
            "rpm", "rpd", "first_record_at"
        }
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        now = time.time()
        
        # 1) 전체 누적
        cur.execute("SELECT COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(response_tokens),0), COUNT(*) FROM api_token_usage")
        row = cur.fetchone()
        total_prompt, total_response, total_requests = row
        
        # 2) 오늘 (최근 24시간)
        day_ago = now - 86400
        cur.execute("SELECT COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(response_tokens),0), COUNT(*) FROM api_token_usage WHERE created_at > ?", (day_ago,))
        row = cur.fetchone()
        today_prompt, today_response, today_requests = row
        
        # 3) 최근 1분 (RPM)
        min_ago = now - 60
        cur.execute("SELECT COUNT(*) FROM api_token_usage WHERE created_at > ?", (min_ago,))
        rpm = cur.fetchone()[0]
        
        # 4) 마지막 요청
        cur.execute("SELECT prompt_tokens, response_tokens FROM api_token_usage ORDER BY created_at DESC LIMIT 1")
        last = cur.fetchone()
        last_prompt = last[0] if last else 0
        last_response = last[1] if last else 0
        
        # 5) 최초 기록 시간
        cur.execute("SELECT MIN(created_at) FROM api_token_usage")
        first = cur.fetchone()[0]
        
        return {
            "total_prompt": total_prompt,
            "total_response": total_response,
            "total_requests": total_requests,
            "today_prompt": today_prompt,
            "today_response": today_response,
            "today_requests": today_requests,
            "rpm": rpm,
            "rpd": today_requests,
            "last_prompt": last_prompt,
            "last_response": last_response,
            "first_record_at": first if first else now,
        }
    except Exception as e:
        print(f"⚠️ 토큰 통계 조회 실패: {e}")
        return {
            "total_prompt": 0, "total_response": 0, "total_requests": 0,
            "today_prompt": 0, "today_response": 0, "today_requests": 0,
            "rpm": 0, "rpd": 0,
            "last_prompt": 0, "last_response": 0,
            "first_record_at": time.time(),
        }
    finally:
        conn.close()


# ==================== 말투 샘플 추출 ====================
def get_speech_samples(user_id, limit=30):
    """유저의 실제 대화 샘플을 가져와서 말투 모방에 활용
    
    Args:
        user_id: 유저 ID
        limit: 가져올 최대 샘플 수
    
    Returns:
        list: [{"content": str, "created_at": float}, ...]
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        # 유저의 발화만 가져옴 (assistant 제외), 최근 것 위주
        cur.execute("""
            SELECT content, created_at FROM ai_memory 
            WHERE user_id = ? AND role = 'user' AND length(content) >= 5
            ORDER BY created_at DESC LIMIT ?
        """, (user_id, limit))
        rows = cur.fetchall()
        return [{"content": c, "created_at": t} for c, t in rows]
    finally:
        conn.close()


# ==================== 스타일 RAG: 다양한 말투 샘플 ====================
def get_style_context(user_id, limit=25):
    """유저의 다양한 말투 샘플을 가져옴 (스타일 RAG용)
    
    단순 최근순이 아니라, 최근 절반 + 과거 랜덤 절반으로
    시간 분산 샘플링하여 유저의 전반적 말투가 드러나도록 함.
    
    Args:
        user_id: 유저 ID
        limit: 가져올 최대 샘플 수
    
    Returns:
        list: [{"content": str, "created_at": float}, ...]
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        # 전체 유저 발화 수 확인
        cur.execute(
            "SELECT COUNT(*) FROM ai_memory WHERE user_id = ? AND role = 'user' AND length(content) >= 5",
            (user_id,)
        )
        total = cur.fetchone()[0]
        
        if total <= limit:
            # 샘플이 적으면 전부 반환
            cur.execute("""
                SELECT content, created_at FROM ai_memory 
                WHERE user_id = ? AND role = 'user' AND length(content) >= 5
                ORDER BY created_at DESC
            """, (user_id,))
        else:
            # 최근 절반 + 과거 랜덤 절반 (다양성 확보)
            recent_limit = limit // 2
            old_limit = limit - recent_limit
            cur.execute("""
                SELECT content, created_at FROM (
                    SELECT content, created_at FROM ai_memory 
                    WHERE user_id = ? AND role = 'user' AND length(content) >= 5
                    ORDER BY created_at DESC LIMIT ?
                )
                UNION ALL
                SELECT content, created_at FROM (
                    SELECT content, created_at FROM ai_memory 
                    WHERE user_id = ? AND role = 'user' AND length(content) >= 5
                    AND id NOT IN (
                        SELECT id FROM ai_memory 
                        WHERE user_id = ? AND role = 'user' AND length(content) >= 5
                        ORDER BY created_at DESC LIMIT ?
                    )
                    ORDER BY RANDOM() LIMIT ?
                )
            """, (user_id, recent_limit, user_id, user_id, recent_limit, old_limit))
        
        rows = cur.fetchall()
        return [{"content": c, "created_at": t} for c, t in rows]
    except Exception as e:
        print(f"⚠️ 스타일 컨텍스트 조회 실패: {e}")
        return []
    finally:
        conn.close()


# ==================== 대화쌍 검색 (유저→봇 교환 패턴) ====================
def get_conversation_pairs(user_id, limit=8):
    """유저의 발화와 바로 뒤따르는 봇 응답 쌍을 가져옴
    
    LLM이 "이 유저에게는 이런 식으로 응답했구나"를 파악하는 데 사용.
    
    Args:
        user_id: 유저 ID
        limit: 가져올 최대 쌍 수
    
    Returns:
        list: [{"user_msg": str, "bot_reply": str}, ...]
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT m1.content AS user_msg, m2.content AS bot_reply
            FROM ai_memory m1
            JOIN ai_memory m2 ON m2.user_id = m1.user_id 
                AND m2.role = 'assistant' 
                AND m2.created_at > m1.created_at
                AND m2.created_at - m1.created_at < 300
            WHERE m1.user_id = ? AND m1.role = 'user'
            ORDER BY m1.created_at DESC
            LIMIT ?
        """, (user_id, limit))
        rows = cur.fetchall()
        return [{"user_msg": u, "bot_reply": b} for u, b in rows]
    except Exception as e:
        print(f"⚠️ 대화쌍 조회 실패: {e}")
        return []
    finally:
        conn.close()


# ==================== 역방향 대화쌍 (봇→유저 응답 패턴) ====================
def get_user_response_pairs(user_id, limit=15):
    """봇 발화 뒤에 유저가 응답한 쌍을 가져옴
    
    copy 모드에서 "이 유저가 어떤 말에 어떻게 대답하는지" 패턴을 학습하는 데 사용.
    봇이 말한 것 → 유저가 답한 것 (유저의 응답 스타일)
    
    Args:
        user_id: 유저 ID
        limit: 가져올 최대 쌍 수
    
    Returns:
        list: [{"prompt": str, "response": str}, ...]
              prompt = 봇이 한 말 (또는 다른 맥락)
              response = 유저가 한 응답
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        # 봇이 말한 후 300초 이내에 유저가 응답한 쌍
        cur.execute("""
            SELECT m1.content AS bot_msg, m2.content AS user_reply
            FROM ai_memory m1
            JOIN ai_memory m2 ON m2.user_id = m1.user_id 
                AND m2.role = 'user' 
                AND m2.created_at > m1.created_at
                AND m2.created_at - m1.created_at < 300
            WHERE m1.user_id = ? AND m1.role = 'assistant'
            AND length(m2.content) >= 3
            ORDER BY m1.created_at DESC
            LIMIT ?
        """, (user_id, limit))
        rows = cur.fetchall()
        return [{"prompt": b, "response": u} for b, u in rows]
    except Exception as e:
        print(f"⚠️ 역방향 대화쌍 조회 실패: {e}")
        return []
    finally:
        conn.close()


def get_user_chat_log(target_user_id, limit=500, max_total=1000):
    """타겟 유저의 대화 흐름을 대량으로 가져옴 (주변 대화 + 봇 응답 포함)
    
    copy 모드 분석용: 타겟 유저의 메시지를 기준으로, 전후 90초 이내의
    다른 유저 메시지와 봇 응답도 함께 가져와서 완전한 대화 흐름을 재현.
    
    Args:
        target_user_id: 모사 대상 유저 ID
        limit: 타겟 유저 메시지 최대 건수
        max_total: 주변 대화 포함 총 결과 최대 건수
    
    Returns:
        list: [{"user_name": str, "content": str, "is_target": bool, "role": str}, ...]
              시간순 정렬
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        
        # 1) 타겟 유저의 메시지 시간 목록 가져옴
        cur.execute("""
            SELECT created_at FROM ai_memory 
            WHERE user_id = ? AND role = 'user' AND length(content) >= 2
            ORDER BY created_at DESC LIMIT ?
        """, (target_user_id, limit))
        target_times = [row[0] for row in cur.fetchall()]
        
        if not target_times:
            return []
        
        # 2) 타겟 메시지 각각의 ±90초 범위를 합쳐서 시간 구간 생성
        intervals = []
        for t in sorted(target_times):
            start = t - 90
            end = t + 90
            if intervals and start <= intervals[-1][1]:
                intervals[-1] = (intervals[-1][0], max(intervals[-1][1], end))
            else:
                intervals.append((start, end))
        
        # 3) 각 구간별로 메시지를 가져옴 (봇 응답 포함, 총 max_total 제한)
        result = []
        
        for start, end in intervals:
            if len(result) >= max_total:
                break
            remaining = max_total - len(result)
            cur.execute("""
                SELECT user_name, user_id, role, content, created_at FROM ai_memory 
                WHERE length(content) >= 2
                    AND created_at >= ? AND created_at <= ?
                ORDER BY created_at ASC
                LIMIT ?
            """, (start, end, remaining))
            
            for user_name, user_id, role, content, created_at in cur.fetchall():
                result.append({
                    "user_name": user_name if role == "user" else "여우(봇)",
                    "content": content,
                    "is_target": (user_id == target_user_id),
                    "role": role,
                })
        
        return result
    except Exception as e:
        print(f"⚠️ 대화 로그 조회 실패: {e}")
        return []
    finally:
        conn.close()


def get_room_recent_messages(limit=20):
    """단톡방 전체의 최근 대화를 가져옴 (모든 유저)
    
    Args:
        limit: 가져올 최대 메시지 수
    
    Returns:
        list: [{"user_name": str, "role": str, "content": str}, ...]
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT user_name, role, content FROM ai_memory 
            ORDER BY created_at DESC LIMIT ?
        """, (limit,))
        rows = cur.fetchall()
        # 시간순으로 뒤집기
        return [{"user_name": n, "role": r, "content": c} for n, r, c in reversed(rows)]
    finally:
        conn.close()


def get_active_users_summary(exclude_user_id=None, limit=5):
    """최근 활성 유저들의 프로필 요약을 가져옴 (단톡방 맥락용)
    
    Args:
        exclude_user_id: 제외할 유저 ID (현재 대화 상대)
        limit: 가져올 최대 유저 수
    
    Returns:
        list: [{"user_name": str, "summary": str}, ...]
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        if exclude_user_id:
            cur.execute("""
                SELECT p.user_id, u.name, p.summary 
                FROM ai_user_profiles p
                JOIN users u ON u.user_id = p.user_id
                WHERE p.user_id != ? AND p.summary != '' AND p.last_chat_at > ?
                ORDER BY p.last_chat_at DESC LIMIT ?
            """, (exclude_user_id, time.time() - 86400 * 7, limit))
        else:
            cur.execute("""
                SELECT p.user_id, u.name, p.summary 
                FROM ai_user_profiles p
                JOIN users u ON u.user_id = p.user_id
                WHERE p.summary != '' AND p.last_chat_at > ?
                ORDER BY p.last_chat_at DESC LIMIT ?
            """, (time.time() - 86400 * 7, limit))
        rows = cur.fetchall()
        return [{"user_name": n, "summary": s} for _, n, s in rows]
    except:
        return []
    finally:
        conn.close()


def cleanup_old_token_usage(days=30):
    """오래된 토큰 사용량 기록 정리 (기본 30일 보존)"""
    cutoff = time.time() - (days * 86400)
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM api_token_usage WHERE created_at < ?", (cutoff,))
        deleted = cur.rowcount
        if deleted > 0:
            print(f"🧹 오래된 토큰 기록 {deleted}건 정리 완료")
        return deleted
    finally:
        conn.close()


# ==================== 센트로이드 기반 대표 샘플링 ====================
def get_user_centroid(user_id):
    """유저의 센트로이드(대화 성향 평균 벡터)를 가져옴
    
    1) 캐시(ai_user_profiles.centroid)에 있으면 즉시 반환 (빠름)
    2) 캐시 없으면 전체 임베딩에서 계산 후 캐시에 저장
    
    Args:
        user_id: 유저 ID
    
    Returns:
        numpy array (768,) or None
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        
        # 1) 캐시 확인
        cur.execute(
            "SELECT centroid, embed_count FROM ai_user_profiles WHERE user_id = ?",
            (user_id,)
        )
        row = cur.fetchone()
        if row and row[0] and row[1] and row[1] > 0:
            return np.array(json.loads(row[0]), dtype=np.float32)
        
        # 2) 캐시 없으면 전체 계산
        cur.execute(
            "SELECT embedding FROM ai_memory WHERE user_id = ? AND role = 'user' AND embedding IS NOT NULL AND length(content) >= 5",
            (user_id,)
        )
        rows = cur.fetchall()
        if not rows:
            return None
        
        vectors = []
        for (emb_json,) in rows:
            try:
                vec = json.loads(emb_json)
                vectors.append(vec)
            except (json.JSONDecodeError, TypeError):
                continue
        
        if not vectors:
            return None
        
        # 평균 벡터 계산
        centroid = np.mean(np.array(vectors, dtype=np.float32), axis=0)
        
        # 3) 캐시에 저장 (다음부터는 즉시 반환)
        conn.execute("""
            INSERT INTO ai_user_profiles (user_id, centroid, embed_count)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                centroid = ?,
                embed_count = ?
        """, (user_id, json.dumps(centroid.tolist()), len(vectors),
              json.dumps(centroid.tolist()), len(vectors)))
        
        return centroid
    except Exception as e:
        print(f"⚠️ 센트로이드 조회 실패: {e}")
        return None
    finally:
        conn.close()


def get_representative_samples(user_id, limit=40):
    """센트로이드(평균 벡터)에 가장 가까운 대표적인 발화를 추출
    
    랜덤 샘플링 대신, 유저의 "가장 전형적인 말"을 선별.
    이상치(한 글자, 링크 등)는 중심에서 멀어서 자연히 탈락.
    
    Args:
        user_id: 유저 ID
        limit: 반환할 최대 샘플 수
    
    Returns:
        list: [{"content": str, "similarity": float}, ...]
    """
    centroid = get_user_centroid(user_id)
    if centroid is None:
        # 센트로이드 계산 불가 시 기존 방식으로 폴백
        return get_style_context(user_id, limit=limit)
    
    conn = get_db()
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT content, embedding FROM ai_memory WHERE user_id = ? AND role = 'user' AND embedding IS NOT NULL AND length(content) >= 5",
            (user_id,)
        )
        rows = cur.fetchall()
        
        if not rows:
            return []
        
        # 각 발화와 센트로이드의 유사도 계산
        scored = []
        for content, emb_json in rows:
            try:
                vec = np.array(json.loads(emb_json), dtype=np.float32)
                sim = cosine_similarity(centroid, vec)
                scored.append({"content": content, "similarity": sim})
            except (json.JSONDecodeError, TypeError):
                continue
        
        # 유사도 순 정렬 (센트로이드에 가까운 = 가장 대표적인 발화)
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        
        # 상위 70% = 대표 발화, 나머지 30% = 약간 특이한 발화 (다양성 확보)
        core_count = int(limit * 0.7)
        diverse_count = limit - core_count
        
        core = scored[:core_count]
        
        # 중간 범위에서 다양성 샘플 추출 (너무 먼 이상치는 제외)
        mid_start = core_count
        mid_end = min(len(scored), core_count + max(diverse_count * 3, 30))
        mid_pool = scored[mid_start:mid_end]
        
        if mid_pool and diverse_count > 0:
            import random
            diverse = random.sample(mid_pool, min(diverse_count, len(mid_pool)))
        else:
            diverse = []
        
        return core + diverse
    except Exception as e:
        print(f"⚠️ 대표 샘플링 실패: {e}")
        return get_style_context(user_id, limit=limit)
    finally:
        conn.close()


# ==================== 임베딩 통계 조회 ====================
def get_embedding_stats(user_id=None):
    """임베딩/기억 통계를 조회
    
    Args:
        user_id: 특정 유저 ID (None이면 전체 통계)
    
    Returns:
        dict: 통계 정보
    """
    conn = get_db()
    try:
        cur = conn.cursor()
        
        if user_id:
            # 특정 유저 통계
            cur.execute("SELECT COUNT(*) FROM ai_memory WHERE user_id = ?", (user_id,))
            total = cur.fetchone()[0]
            
            cur.execute("SELECT COUNT(*) FROM ai_memory WHERE user_id = ? AND embedding IS NOT NULL", (user_id,))
            embedded = cur.fetchone()[0]
            
            cur.execute("SELECT COUNT(*) FROM ai_memory WHERE user_id = ? AND role = 'user'", (user_id,))
            user_msgs = cur.fetchone()[0]
            
            cur.execute("SELECT COUNT(*) FROM ai_memory WHERE user_id = ? AND role = 'assistant'", (user_id,))
            bot_msgs = cur.fetchone()[0]
            
            cur.execute("SELECT MIN(created_at), MAX(created_at) FROM ai_memory WHERE user_id = ?", (user_id,))
            row = cur.fetchone()
            first_at = row[0] if row and row[0] else None
            last_at = row[1] if row and row[1] else None
            
            cur.execute("SELECT summary FROM ai_user_profiles WHERE user_id = ?", (user_id,))
            row = cur.fetchone()
            has_summary = bool(row and row[0] and row[0].strip())
            
            return {
                "total": total,
                "embedded": embedded,
                "embed_rate": (embedded / total * 100) if total > 0 else 0,
                "user_msgs": user_msgs,
                "bot_msgs": bot_msgs,
                "first_at": first_at,
                "last_at": last_at,
                "has_summary": has_summary,
            }
        else:
            # 전체 통계
            cur.execute("SELECT COUNT(*) FROM ai_memory")
            total = cur.fetchone()[0]
            
            cur.execute("SELECT COUNT(*) FROM ai_memory WHERE embedding IS NOT NULL")
            embedded = cur.fetchone()[0]
            
            cur.execute("SELECT COUNT(DISTINCT user_id) FROM ai_memory")
            user_count = cur.fetchone()[0]
            
            return {
                "total": total,
                "embedded": embedded,
                "embed_rate": (embedded / total * 100) if total > 0 else 0,
                "user_count": user_count,
            }
    except Exception as e:
        print(f"⚠️ 임베딩 통계 조회 실패: {e}")
        return {}
    finally:
        conn.close()
