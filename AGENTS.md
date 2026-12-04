# AGENTS.md — Physical AI Lab (for coding agents)

Browser-based Physical AI workshop: webcam → hand tracking → MuJoCo simulation → RL → teleoperation → Gemini control. No GPU required; everything has a fallback (demo video, software rendering, cached Gemini responses).

## Run it first
- **Docker (recommended):** `docker-start.bat` (Windows) or `./docker-start.sh` (Mac/Linux) → open http://localhost:8000 in Chrome/Edge.
- **Native:** `setup.bat` / `bash setup.sh`, then `python api/server.py`.
- Docs: `DOCKER_SETUP.md` (Docker), `README.md` (module map), `SETUP_GUIDE.html` (visual guide).

## Hard constraints — do NOT "fix" these
- `mediapipe==0.10.21` — 5 scripts need `mp.solutions` (removed in ≥0.10.22 / 1.x).
- `numpy==1.26.4` — mediapipe 0.10.21 declares `numpy<2`; a 2.x pin makes installs unresolvable.
- Single CPU-only container, localhost-only port, no secrets in git, restart `unless-stopped`.

## Verify your changes
- `python -m pytest tests/ -q` (includes `tests/test_docker_config.py` — extend it when touching Docker files, deps, or asset wiring)
- Docker: `docker compose exec lab python verify_docker.py` · Native: `python verify_install.py`
- Frontend JS: `node --check frontend/js/<file>.js`
- `download_model.py` is idempotent — safe to re-run; it also copies the hand model to `frontend/assets/` for browser serving (both copies are gitignored).

## Layout
- `api/server.py` — FastAPI hub (simulation SSE, training SSE, Gemini, file open). Binds `0.0.0.0`, reads `PORT`.
- `frontend/js/module-*.js` + `frontend/index.html` — Modules 0–6 UI. Camera is browser `getUserMedia`; container never touches the webcam.
- `utils/gym_utils.py` — `make_env` fallback chain starts at the requested mode; `render_mode=None` never probes a display.
- `modules/*/exercise.py` — student exercises: keep the `# TODO` blocks and `raise NotImplementedError` placeholders (fix bugs around them, never fill in solutions).
- `api/server.py` status frames use link lengths L1=0.1 / L2=0.11 (verified against the Reacher model — do not "correct" to 0.1).
