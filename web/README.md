# NeuroNav website

Next.js, React and Motion. Runs on your own computer only (127.0.0.1).

```bash
npm install          # once
npm run build        # once, and after every change
npm run start        # http://127.0.0.1:3100
npm run dev          # while editing: changes show immediately
npm run data         # after new results: rebuilds public/data and public/media from ../outputs
```

| Page | What it shows |
|---|---|
| `/` | What the chair does, with a replay of a recorded run |
| `/technology` | Why it prompts, the six models, what the camera sees, a junction to try, what is real and simulated |
| `/results` | Decisions per certainty threshold, methods, people, adaptation |
| `/live` | The running simulation and its command log; otherwise replays of finished runs |

| Folder | Contents |
|---|---|
| `app/` | Pages, styles (`globals.css`, colours at the top) and the API that reads `../outputs/gazebo` |
| `components/` | Floor plan, sign board, votes, charts, live console |
| `scripts/` | `export_data.py` collects the results; `junction.py` runs the MVP's decision code for "Try a junction" |

`/live` reads the small files the simulation writes to `../outputs/gazebo/live/`. "Try a junction" needs the project's Python
(`$NEURONAV_PYTHON`, `../.venv` or `../../.venv`).
