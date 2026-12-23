# Obuntu Pilot on OSWorld 2.1 (EVAL_ONLY)

OSWorld 2.1 (`xlang-ai/OSWorld-V2`, tag `osworld-v2.1`, released 2026-09-16) is the version Anthropic and OpenAI
report now: 108 long tasks in 7 domains, scored as binary success at 500 steps with a partial score beside it.
**Evaluation only:** never train or tune on its tasks, assets or trajectories; tune on the Gym's train families.
Do not mix releases (code, tasks, assets, websites and VM image are pinned together in
`benchmark_releases/osworld-v2.1.json`).

## What the adapter is

`pilot_agent.ObuntuPilotAgent` is an OSWorld agent (`reset()`, `predict(instruction, obs) -> (response, actions)`,
action space `pyautogui`) built from Pilot's own parts, imported from the Obuntu OS checkout (`OBUNTU_OS_DIR`):

| Part | From Pilot | On OSWorld |
|---|---|---|
| model call, prompt, JSON actions, GroundCascade zoom | `computer.providers.local_vlm.LocalVisionPilot` | the same, against a loopback OpenAI-compatible server (Actor Pro by default) |
| element list shown to the model | `perception.format_for_model` | built from OSWorld's accessibility tree (exact boxes) |
| where a click goes | `computer.click_ground` (off / a11y / snap / retry) | the same; a tree hit is a mouse click at the box centre (OSWorld has no AT-SPI action channel) |
| did the click do anything | `computer.verifier` + local pixel diff | the same; one retry on "nothing changed" to a nearby control the model's caption names, never for a step the safety classifier gates, with no extra model call |
| repeating itself | a note to the model after 3 identical turns, a handover to a person after 5 | the same note; at 5 the run ends and OSWorld checks the screen as it is (nobody can take over) |
| actions | Pilot actions | `pyautogui` code; `open_url` = Ctrl+L, type, Enter; `open_app` starts a known GNOME app; Obuntu's `set` is not offered (no such capability there) |

Pilot's per-click log (`clicks.jsonl`) is written into each task folder next to OSWorld's `traj.jsonl`, so
`tools/gym/clicks.py`'s ideas carry over.

## Run conditions to report with every number

Release `osworld-v2.1`; observation `screenshot_a11y_tree`; `--max_steps 500`; screen 1920x1080; model and quant
(e.g. Actor Pro IQ4_XS on `obuntu-pilot-actor`); `--pilot-ground` mode; provider (Docker/Podman on KVM, local);
the judge model if one is used (Claude Sonnet 5.6, `claude-sonnet-5-6`, by the owner's choice); n of 108 and which
tasks were skipped and why; wall time and GPU time per task. Self-run numbers are not the verified leaderboard
(the maintainers rerun the agent for that).

## Setup (local, KVM)

What is needed, none of it in git:

1. The OSWorld checkout at the pinned tag (`~/obuntu-models/benchmarks/osworld-v2/src`), Python 3.12 deps with
   `uv sync --frozen`.
2. A Docker API: OSWorld's Docker provider uses `docker.from_env()`. Rootless Podman can serve it
   (`systemctl --user start podman.socket`, `DOCKER_HOST=unix://$XDG_RUNTIME_DIR/podman/podman.sock`); `/dev/kvm`
   must be usable by the user. The runtime image is pinned by digest in the release manifest.
   Rootless Podman also needs `pasta` (package `passt`). `run_pilot.py` binds the VM's ports to 127.0.0.1 (OSWorld's
   provider opens them on every interface), keeps 8080 free for the model server and uses QEMU's user-mode network.
3. The VM image `osworld-v2-ubuntu-x86.qcow2.zip` (14.9 GB, Hugging Face dataset `xlangai/v2-image`, public).
4. Task classes and assets: gated datasets `xlangai/osworld_v2_tasks` and `xlangai/osworld_v2_assets_gated`
   (access is granted automatically on request; needs the owner's Hugging Face login), then
   `scripts/tools/download_osworld_v2_tasks.py`, `download_osworld_v2_assets.py` (both with
   `--benchmark-release osworld-v2.1`), `OSWORLD_FILE_BASE_URL`.
5. The mocked websites: check out `Task-Web/OSWorld-web@osworld-v2.1` with its submodules as `web/` beside `src/`,
   then `sites.py build`, `sites.py up` and `sites.py check`. Run with `WEBSITE_HOST_SUFFIX=osworld.test` and
   `--sites-network osworld-web`. GitLab is separate (`Task-Web/gitlab`) and not set up here yet.
6. The model server: `obuntu-pilot-actor` on 127.0.0.1:8080 (GPU: take `~/obuntu-models/gpu.lock`).

Then, from the OSWorld checkout:

```bash
OBUNTU_OS_DIR=/path/to/obuntu uv run python /path/to/obuntu-ai/tools/bench/osworld/run_pilot.py \
    --provider_name docker --headless --observation_type screenshot_a11y_tree --max_steps 500 \
    --pilot-ground retry --result_dir ~/obuntu-models/benchmarks/osworld-v2/results --domain all
```

`run_pilot.py` only swaps the agent into OSWorld's own `run.py` (task loading, checkers, resume are theirs).

OSWorld needs `WEBSITE_HOST_SUFFIX` set to start at all, even for tasks that use no website.

## Judge

`claude_judge.py` sends all of OSWorld's LLM checks and its simulated user to Claude Sonnet 5.6 on the Claude
subscription (`claude -p`). This is the default; `--judge osworld` uses OSWorld's own `OSWORLD_EVAL_MODEL_*` settings.
The prompts and answer parsing stay OSWorld's. Report it with every score: the judge is not the one other published
runs used, and `temperature` and `max_tokens` cannot be set through the CLI. `metrics/vlc.py` has one check that calls
OpenAI directly and is not covered. `OBUNTU_JUDGE_LOG=<file>` logs the time and list-price cost of each call.

## Tests

`python3 tools/bench/tests/test_osworld_pilot_agent.py`: offline (fake model server, synthetic tree), no VM.
