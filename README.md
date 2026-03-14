# Iris-insta — Instagram AI 캐릭터 봇

Playwright(Chrome) 기반 인스타그램 AI 캐릭터 봇.
DM 답장, 댓글 답글/좋아요, 게시글/스토리 자동 업로드를 지원합니다.

## 주요 기능

- **DM 자동 답장** — Gemini AI 기반 캐릭터 응답
- **댓글 답글/좋아요** — 내 게시글 댓글에 자동 반응
- **게시글/스토리 업로드** — 예약 자동 포스팅
- **DM 요청 처리** — 팔로워만 수락
- **탐색/해시태그 크롤링** — 인기 게시글 좋아요

## 설치

```bash
pip install -r requirements.txt
playwright install chromium
```

## 설정

`insta_config.example.json`을 `insta_config.json`으로 복사 후 계정 정보를 입력하세요.

```bash
cp insta_config.example.json insta_config.json
```

## 실행

```bash
python insta_bot.py
```

## 파일 구조

| 파일 | 설명 |
|------|------|
| `insta_bot.py` | 메인 봇 (Playwright 자동화) |
| `ai_chat.py` | Gemini AI 대화 모듈 |
| `ai_memory.py` | 벡터 기반 장기 기억 모듈 |
| `insta_config.json` | 봇 설정 (gitignore) |
| `insta_config.example.json` | 설정 템플릿 |
