# Attendance dashboard (frontend)

React + Vite dashboard for the face-recognition attendance backend. See the
[project README](../README.md) for the full setup.

```powershell
npm install
npm run dev      # http://localhost:5173
npm run build    # production build in dist/
npm run lint     # oxlint
```

The API base URL defaults to `http://localhost:8000/api`. Set `VITE_API_URL`
(e.g. in `.env.local`) to point at another backend. All API calls are in
`src/api.js`.
