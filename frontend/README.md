# MetNav frontend

React + Vite + TypeScript + Tailwind + React Query.

## Dev

```
npm install
npm run dev
```

The dev server proxies `/api/*` to `VITE_API_BASE` (default
`http://localhost:8000`), so login/upload/predict calls hit the FastAPI
backend without CORS configuration in dev.

## Pages

- `/login` — JWT login (clinician or patient).
- `/` — patient list, with a quick-add form for clinicians.
- `/patients/:id` — 10 category cards, profile coverage, document upload.
- `/patients/:id/recommendation` — archetype, intervention ranking with
  explainable contributions, full agent run with safety + RAG citations.
