# CV agent

The Python modules in this folder implement the local API, case sessions, agent, outline review and tracing support. Start the app with `python cv_agent/server.py` from the repository root. Runtime modules remain together because the server, sandbox, scripts and tests import them directly.

```text
cv_agent/
  server.py, sessions.py       API and case history
  agent.py, orchestrator.py    Review workflow and supervision
  review*.py, mask_*.py       Trace and outline review
  segment.py, sam.py, medsam.py  Segmentation models
  sandbox.py                  Isolated code execution
  skills/                     Agent instructions and tracer
  tests/                      Python regression and integration tests
  scripts/                    Optional dataset evaluations
  docs/                       Architecture and diagrams
  web/                        Dentist interface and replay test
  memory/                     Dentist feedback for future reviews
```

- `docs/` contains the architecture, research notes and editable workflow diagram.
- `scripts/` contains optional evaluation scripts. `eval_medsam.py` evaluates the locally installed checkpoint on a test-split image. `eval_gemini.py` and `try_nvidia.py` use public dataset images.
- `tests/` contains Python regression and integration checks. The `test.ps1` entry point runs them along with the browser replay test.
- `skills/` and `memory/` contain the agent's instructions.
- `web/` contains the dentist interface.
- `cases/` and `training_data/` contain local sensitive data and are ignored by Git.
- `models/` contains local model checkpoints and `vendor/` contains optional third-party source. Both are ignored by Git.

Run `cv_agent/test.ps1 -Offline` for offline checks. Omit `-Offline` for the Docker integration test. See [architecture](docs/ARCHITECTURE.md) for details.
