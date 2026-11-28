# eVOC

온라인 고객 문의를 접수하고, 정책 문서 기반 AI 답변 초안을 제공하는 eVOC 프로젝트입니다.

## Repository structure

```text
frontend/       # 고객·관리자 화면
backend/        # FastAPI 및 PostgreSQL 연동
  app/
  tests/
rag/            # RAG·Local LLM 모듈
  app/
  scripts/
```

## Local infrastructure

PostgreSQL과 Chroma만 Docker Compose로 실행합니다. 프론트엔드·백엔드·AI 서비스 컨테이너는 각 팀의 실행 환경이 정해진 뒤 추가합니다.

```bash
cp .env.example .env
docker compose up -d postgres chroma
docker compose ps
```

PostgreSQL은 `POSTGRES_PORT` 환경 변수(기본 `5432`)로, Chroma는 `CHROMA_PORT` 환경 변수로 접근합니다. 로컬 포트가 이미 사용 중이면 `.env`에서 `CHROMA_PORT`를 변경하고 Docker Compose와 FastAPI가 같은 값을 사용하도록 설정합니다.

종료할 때는 아래 명령을 사용합니다.

```bash
docker compose down
```

## Backend 실행

```bash
cd backend
pip install -e ".[dev,agent]" -e ../rag
pip install -r ../rag/requirements.txt
alembic upgrade head        # 테이블 생성·갱신
python scripts/seed_demo.py # 시연용 기준 데이터 (가상 예시)
uvicorn app.main:app --reload # http://localhost:8000/docs
```

### BGE-M3 warm-up (데모 권장)

RAG 검색은 적재 때와 같은 `BAAI/bge-m3`로 고객 질문을 임베딩한다. 첫 검색에서
모델을 로드하면 고객 응답이 오래 걸릴 수 있으므로, 데모 환경에서는 루트 `.env`에
아래를 설정한다.

```ini
RAG_WARMUP_ON_STARTUP=true
```

이 설정이 켜지면 FastAPI는 시작 단계에서 BGE-M3를 한 번 임베딩한 뒤 요청을 받는다.
Chroma 연결 또는 모델 준비에 실패하면 서버가 시작되지 않으므로, 배포 전에
`/healthz`와 실제 검색을 확인해야 한다. 기본값은 가벼운 로컬 개발·테스트를 위한
`false`다.

### AI 요청 성능 추적

채팅 API 응답의 `data.requestId`로 RAG 검색, 컨텍스트 구성, Ollama 생성, 전체 Agent
시간을 확인할 수 있다. 먼저 최신 마이그레이션을 적용한 뒤 실행한다.

```powershell
cd backend
python -m alembic upgrade head
python scripts/show_ai_trace.py req_xxxxxxxxxxxx
```

`retrieval_latency_ms`는 BGE-M3 질문 임베딩과 Chroma 검색을 함께 측정한다.
세부 BGE/Chroma 분해는 Retrieval 모듈의 공통 계약 확장 후 제공한다.
