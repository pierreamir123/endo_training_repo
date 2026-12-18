# CV agent

The Python modules in this folder implement the local API, case sessions, agent, outline review and tracing support. Start the app with `python cv_agent/server.py` from the repository root.

- `docs/` contains the architecture, research notes and editable workflow diagram.
- `scripts/` contains optional evaluation scripts. `eval_medsam.py` evaluates the locally installed checkpoint on a test-split image. `eval_gemini.py` evaluates Gemini using public dataset images.
- `skills/` and `memory/` contain the agent's instructions.
- `web/` contains the dentist interface.
- `cases/` and `training_data/` contain local sensitive data and are ignored by Git.
- `models/` contains local model checkpoints and `vendor/` contains optional third-party source. Both are ignored by Git.

Run `cv_agent/test.ps1 -Offline` for offline checks. Omit `-Offline` for the Docker integration test. See [architecture](docs/ARCHITECTURE.md) for details.
