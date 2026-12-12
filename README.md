# Multi-Agent Research & Content Pipeline

Full-stack multi-agent AI system built with **LangGraph**, **FastAPI**, and **React**. Decomposes technical topics into parallel research sub-tasks (`Send` Map-Reduce), refines drafts via an iterative `Writer <-> Critic` subgraph, enforces Input/Output Guardrails and online Faithfulness Evals, pauses for Human-in-the-Loop (`interrupt` + `Command`) approval, and streams live traces and metrics over SSE.

## Quick Local Run

### 1. Backend
```bash
cd backend
pip install -r requirements.txt
export GROQ_API_KEY="your_groq_api_key"
uvicorn server:app --reload --port 8000
```

### 2. Offline Evals & Red-Team Suite
```bash
cd backend
python evals.py
```

### 3. Frontend
```bash
cd frontend
npm install
npm run dev
```

## Production Environment Variables

### Backend (Render / Railway / Docker)
* `GROQ_API_KEY`: Your Groq API key.
* `DATABASE_URL`: PostgreSQL connection string (e.g., from Neon or Supabase) for persistent `AsyncPostgresSaver` checkpoints. Omit locally to default to `InMemorySaver`.
* `FRONTEND_URL`: Deployed frontend URL for CORS (e.g., `https://your-app.vercel.app`).

### Frontend (Vercel / Netlify)
* `VITE_API_URL`: Deployed backend URL (e.g., `https://your-api.onrender.com`).
# MULTI-AI-AGENT
