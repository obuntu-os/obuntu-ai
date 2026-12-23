# Obuntu Gym: verifiable computer-use tasks

Obuntu Gym is a set of everyday desktop tasks for Obuntu, each with a checker that decides whether the task
was really done. It does two jobs:

* **Benchmark.** The `heldout` split measures how well Pilot (`obuntu-computer run`) or any other agent
  can use Obuntu. Nothing in that split is ever trained on.
* **Training data.** Every run on the `train` split leaves step logs. A checker labels each one as a
  success or a failure, and those labels feed the self-improving loop described below.

Everything runs inside a throwaway VM built by `tools/vm/obuntu_vm.py`. Nothing starts a compositor,
takes a screenshot or sends input on the host.

```bash
python3 tools/gym/gym.py validate                       # schema + checkers + "doing nothing can't pass" lint
python3 tools/gym/gym.py list --split heldout
python3 tools/gym/gym.py run --dry-run --out /tmp/gym-dry  # the whole flow with nothing executed
python3 tools/gym/gym.py run --attempts 3 --split train \
    --agent 'obuntu-computer run --json --no-confirm --backend local-vlm --task-id {task_id} --max-steps {max_steps} -- {goal}'
python3 tools/gym/gym.py report ~/obuntu-models/gym/run-<date>
python3 tools/gym/clicks.py report ~/obuntu-models/gym/run-<date>       # per-click and per-app-type numbers
python3 tools/gym/clicks.py compare RUN_A RUN_B                         # paired A/B (McNemar) between two runs
python3 tools/gym/gym.py export ~/obuntu-models/gym/run-<date> --out ~/obuntu-models/data/gym-<date>
python3 tools/gym/tests/test_gym.py
```

Run output goes to `~/obuntu-models/gym/run-<date>/` by default. `run` refuses to write inside the
repository.

## Layout

| Path | What |
|---|---|
| `tasks/<id>.json` | one task each (schema `obuntu-gym/1`) |
| `checkers.py` | deterministic checkers; each gets a runner `run(cmd) -> (rc, stdout)` |
| `mockweb/server.py` | the offline web apps: Chat, Shop, Social, Wiki, Calendar, To-do and Games on 127.0.0.1:8765 |
| `mockweb/games.py`, `mockweb/world.py` | the six small games; seeded worlds for `/reset seed=N` |
| `gen_tasks.py` | the task generator (72 families, thousands of tasks, written outside git) |
| `clicks.py` | per-click numbers from Pilot's `clicks.jsonl`, by app type and failure cause; paired A/B of two runs |
| `mockweb/pixel.py` | the pure-pixel canvas apps (Home Panel switches, Door Keypad) |
| `guest/oracle.py` | scripted solutions that prove checkers (`run --oracle`) |
| `recorder.py` | records every judged attempt as a trajectory (train / failures / eval), with a dataset card |
| `proven.json` | which generated tasks' checkers are proven in the VM (`gym.py proven`) |
| `guest/gym_guest.py` | runs in the guest: session environment, spawn apps, wait for windows, close new ones |
| `gym.py` | the `list`, `validate`, `run`, `record-verify`, `proven`, `report` and `export` commands |
| `tests/test_gym.py` | unit tests (no VM needed) |

## Task format (`obuntu-gym/1`)

```json
{"schema": "obuntu-gym/1", "id": "dock-autohide-on", "family": "dock-autohide",
 "goal": ["Make the dock hide itself when I'm not using it", "Turn on auto-hide for the dock", "..."],
 "setup": ["obuntu-dock set autohide off"],
 "check": {"type": "json_key_equals", "cmd": "obuntu-dock get", "key": "autohide", "value": "on"},
 "teardown": ["obuntu-dock set autohide off"],
 "tags": ["settings"], "difficulty": 1, "split": "train", "max_steps": 12,
 "requires": ["command -v ..."], "timeout_s": 300, "notes": "..."}
```

* **`goal`** holds at least 3 loose phrasings, written the way people talk. Attempt *k* uses phrasing
  *k mod n* (`--phrasing first` pins it to the first one).
* **`setup`, `teardown` and `requires`** are shell commands run in the guest's Hyprland session. They can
  call `$GYMCTL`, which is `gym_guest.py`: `spawn`, `wait-window`, `open-url`, `make-png`, `mock-reset`
  and so on. If a `requires` command fails, the task is recorded as `skipped_requires`. Examples are
  "no GUI text editor installed" and "no `wlsunset`".
* **`family`** groups variants of the same skill. The heldout split is chosen **by family**, and
  `validate` rejects a family that has tasks in both splits.
* **Config facts used by the checks** all come from the overlay:
  * `~/.config/obuntu/current/shell.json`: `name` and `appearance`, written by `obuntu-theme-set`
  * `obuntu-dock get`: `size` and `autohide` from `dock-settings.json`
  * `obuntu-dock list`
  * `obuntu-bar get <key>`: `clock`, `seconds`, `date` and `autohide`
  * `obuntu-default-apps get terminal`
  * `obuntu-notify-ctl dnd status`
  * night light: the `wlsunset` or `hyprsunset` process that `obuntu-toggle nightlight` starts
  * `hyprctl -j clients`, `hyprctl -j binds`, and `special:minimized` from `obuntu-window`
  * keyboard shortcuts from `desktop/hotkeys.py` (`reset --all`)

Hand-written coverage is 69 tasks in 29 families, with 52 in `train` and 17 in `heldout`:

* **Settings:** theme mode, a named theme, dock auto-hide, dock size, dock pins, top bar, default
  terminal, keyboard shortcuts, Do Not Disturb and night light
* **Windows:** move to a workspace, fullscreen, close and minimise
* **Files:** new folder, rename, move, zip and delete
* **Text editor:** write a note
* **Web:** chat, shop, social, and the planner tasks (wiki lookup then chat, or several apps at once)
* **Install, games, internet:** install a CLI tool, remove one, win a mock game, look up a fact on a
  real site (read-only)

## Checkers

| Checker | What it checks |
|---|---|
| `file_exists` | a file or folder exists |
| `file_absent` | a file or folder is gone |
| `file_contains` | a file's text matches a regex |
| `json_key_equals` | a key in a JSON file, or in a command's JSON output, has the expected value |
| `command_output` | a command's output matches a regex, can be negated or required to exit with a given code |
| `hypr_client` | a window (by class or title regex) is on a given workspace, is fullscreen or floating, or a set number of them exist (`count: 0` means closed) |
| `hypr_bind` | a keyboard shortcut is present or absent, by modifiers, key, dispatcher and arg regex |
| `zip_contains` | a zip archive contains the expected files |
| `mock_state` | a predicate over the mock apps' `/state`, for example `orders[*].items[*]` with `where` conditions |
| `state_equals` | one Agent API capability (`obuntu-state --json ID`, e.g. `bar.autohide`) has a value, one of several, or lies in a range |
| `app_installed` | an app is installed (or, with `present: false`, removed): any listed deb (dpkg `ii`), Flatpak id or command counts |
| `browser_visited` | the guest browser opened a page whose URL (and title) match, after the task started (`$GYMCTL mark-start`); reads the browser's own history database |
| `all_of` / `any_of` / `not` | combine other checks |

Each checker returns `{passed, score, detail}`. Partial credit works like this:

* `all_of` averages its children, which can carry a `weight`.
* A failing `guard` child sets the score to 0. Guards catch the wrong-recipient message, the extra file
  deleted, or the other shortcuts broken.
* `mock_state` can list `partial` predicates. For example, the right item and size in the basket with no
  order placed is worth 0.5.
* A checker that crashes counts as a failure, never a pass.

## The mock web suite

`mockweb/server.py` is one stdlib process on `127.0.0.1:8765` with these pages:

* `/chat`: contacts (Priya, Sam, Alex, Ravi, Maya, Leo, Nina, Omar and Design Team), a message box
  and a **Send** button
* `/shop`: search, products with a **Size** select, basket, and **Checkout** with a pretend card form
  that is already filled in. There is no payment code at all.
* `/social`: a "What's new?" box and a **Post** button
* `/wiki`: articles about the *fictional* Hollin Hills (Lake Verrin is 212 m deep, among others). The
  answers can't come from a model's memory, so the agent has to read the page.

The pages are plain HTML with labels and named buttons, so the browser's AT-SPI tree exposes them.
State is kept in one JSON file and served at `GET /state`. `POST /reset` restores the seed state. Every
write records the client's User-Agent, and the web checks require a browser UA (`Mozilla`), so a script
that posts directly to the server earns nothing. The mock suite itself needs no internet (the guest's NAT network is used only by the install and
real-site tasks, which declare it in `requires`). Agents reach a host model
server at `10.0.2.2` (QEMU slirp), for example through `--backend local-vlm` and its endpoint
environment variables in the `--agent` template.

Since the generated pool it also has `/calendar`, `/todo` and `/games` (six small original games:
Doubles, Minefield, Noughts and Crosses, Pairs, Word Lock, Higher or Lower; `/state` shows outcomes
only, never the hidden board or word). `POST /reset` with `seed=N` builds a seeded world (`world.py`:
extra fictional wiki articles, chat messages with codes, posts, events, to-dos).

## The generated task pool (`gen_tasks.py`)

The hand-written tasks in `tasks/` are the reviewed core. `gen_tasks.py` turns 72 template families into
thousands of varied tasks (default 80 per family, about 3,900) **outside git**:

```bash
python3 tools/gym/gen_tasks.py --list                       # families, split, what each covers
python3 tools/gym/gen_tasks.py                              # -> ~/obuntu-models/gym/tasks-gen/{train,heldout}/
python3 tools/gym/gym.py validate --tasks '~/obuntu-models/gym/tasks-gen/*/*.json'
```

Families cover files and archives, the text editor, launching and arranging windows, Obuntu settings
(checked through the Agent API), default apps, **installing and removing apps named loosely** ("get me
a photo editor", "take cowsay off my machine"), the mock Chat/Shop/Social/Wiki/Calendar/To-do apps,
multi-app chains, the mock **games** (win checks), and **real websites, read-only** (a small allowlist:
Wikipedia, OpenStreetMap, the Python docs, Project Gutenberg, the Wayback Machine; never logins, posts,
purchases, forms or downloads; checked by browser history and stable answers). Generation is
deterministic for a given `--seed`.

Install/remove tasks note whether the package was in the base image and put it back in teardown, so
a later task in the same VM (say, one that needs a text editor) still finds it.

**Pure-pixel apps.** `/pixel/switches` (Home Panel: small on/off toggles by label) and `/pixel/keypad` (Door Keypad:
30 px keys, sometimes scrambled) are drawn on one `<canvas>`: no accessibility tree or DOM names the controls, so an
agent has only the picture, as with canvas apps, games and Electron apps without accessibility. The layout moves with
the seed. Families `gen-pixel-switches` (train) and `gen-pixel-keypad` (heldout), tag `pixel`.

**Held-out families (never trained on).** The split is by family. These 13 generated families are
heldout, and `gen_tasks.py` writes them to `heldout/` with an `EVAL_ONLY` marker:
`gen-files-rename`, `gen-text-delete-line`, `gen-window-fullscreen`, `gen-dock-size`, `gen-night-light`,
`gen-theme-named`, `gen-install-launch`, `gen-shop-cheapest`, `gen-social-post`,
`gen-multi-chat-to-calendar`, `gen-game-wordlock`, `gen-real-osm`, `gen-pixel-keypad`. Six of them practise the same
skill as a hand-written heldout family; the other six are whole skills (install-then-launch, price
comparison, a Chat invite into the Calendar, word guessing, a map site, deleting a line) that appear
in no train family, to measure generalisation.

No benchmark tasks (OSWorld, WebArena and the like) or their content are used anywhere in the pool.

## Proving the checkers (`--oracle`, `proven`)

Every generated task carries an `oracle`: a scripted solution (shell, the Agent API, or HTTP to the mock
suite through `guest/oracle.py`). A checker is trusted only once it has **failed after setup and passed
after the oracle** in the VM:

```bash
python3 tools/gym/gym.py run --oracle --per-family 5 --cpus 3 --mem 6144 \
    --tasks '~/obuntu-models/gym/tasks-gen/*/*.json' --out ~/obuntu-models/gym/oracle-<date>
python3 tools/gym/gym.py proven ~/obuntu-models/gym/oracle-<date> \
    --tasks '~/obuntu-models/gym/tasks-gen/*/*.json' --out tools/gym/proven.json
python3 tools/gym/gym.py run --proven tools/gym/proven.json --split train --agent ...   # only proven tasks
```

`proven.json` keys each task by a fingerprint of its setup, check, oracle and teardown: change any of
them and the proof turns `stale` until it is re-run. Outcomes are `proven`, `passes_before` (the check
would reward doing nothing), `fails_after` (the checker or oracle is wrong), `oracle_error` and
`skipped` (a `requires` failed, e.g. no network). Oracle rows are marked `"oracle": true`; `export` (SFT/DPO from
the Pilot's step logs) skips them, and the trajectory recorder keeps them with `"source": "oracle"`. `tests/test_gym.py` also replays every mock-web and game oracle
against a local mock server, without a VM.

Status (2026-12-16): 337 of 338 sampled generated checkers proven in the VM, covering all 66 families (5
or more per family, 10 for some heldout ones). The one that fails is an install-and-launch of SuperTux, which
opened no window within 3 minutes. Krita, Audacity and mtPaint are left out of install-and-launch for the
same reason (`NO_LAUNCH`).

## What `run` does

1. It clones and boots a VM (`obuntu_vm.clone`, `boot` and `wait_for_session`), then syncs this
   checkout's overlay with `sync_overlay` (skip that with `--no-sync`).
2. It copies `tools/gym/`, `obuntu_capture.py` and `gen_ui_grounding.py` to `~/gym/` in the guest and
   starts the mock web suite. `gym_guest.py` refuses to run anywhere but a datagen VM, using the same
   guard as `obuntu_capture.py`.
3. For each task:
   1. It checks the `requires` commands.
   2. It runs each attempt:
      1. **Setup.**
      2. **Pre-check.** The check must *fail* right after setup. If it passes, the task would reward
         doing nothing, so it is discarded with status `discarded_precheck` and its other attempts are
         skipped.
      3. **Agent.** The `--agent` template runs in the guest session, in its own process group, with a
         timeout. On timeout the whole group is killed (rc 124), so a stuck agent can't keep Pilot's
         control and stall every later task. A Pilot task that waits `--handoff-grace` seconds (default
         30) for a person (a handoff or a question) is ended too (rc 125, `agent.handed_off`): nobody
         answers in the Gym.
      4. **Check.**
      5. **Collect.** It saves the agent's stdout, the check details, the final `hyprctl clients`, and
         Pilot's `$XDG_RUNTIME_DIR/obuntu/computer/tasks/<task_id>/` folder (`steps.jsonl`, `clicks.jsonl`,
         `timing.jsonl`, thumbnails, and per turn `f<turn>.jpg` and `f<turn>.txt`: the full-size picture and
         the accessibility text the model saw). Full-size frames need an OS with obuntu-os/obuntu#302;
         Pilot keeps them only because the guest sets `OBUNTU_DATAGEN_DISPOSABLE=1` and
         `OBUNTU_PILOT_KEEP_FRAMES=1`.
      6. **Record.** The attempt becomes a trajectory episode (see below) unless `--no-record`.
      7. **Teardown.** It also closes any window the attempt opened.
4. It destroys the VM. `--keep-vm` skips this step for debugging.

`results.jsonl` gets one row per attempt with these fields:

* `task`, `family`, `split`, `tags`, `difficulty`, `goal`
* `status` (`success` or `fail`, plus the excluded statuses)
* `reward`, which is the checker score
* `check`, `precheck`
* `agent` (rc, status, claimed_ok, summary, seconds)
* `steps`, `time_s`, `trajectory`

`report` prints:

* success rate and average reward, overall and per split, difficulty and tag
* unbiased pass@k
* average steps and time
* how often the agent *claimed* success when the checker disagreed

## Trajectory recording (`recorder.py`)

Every judged attempt of every `run` in the VM, agent or oracle, is recorded as one episode for training
Obuntu's own computer-use actor (default `~/obuntu-models/gym/trajectories/`, change it with `--record DIR`,
turn it off with `--no-record`):

* **Per step:** the goal, an observation, the action and its result. The observation comes from
  `gym_guest.py observe`, which runs `computer/perception.py` in the guest (tier `atspi`: the accessibility
  tree plus `qs ipc call ui describe`, the Quickshell UI's own description), PII-redacted, at most 80
  elements, plus the active window and the open windows. `--record-shots` also saves a screenshot of the
  VM's display per observation (`shots/<run>/<task>/<attempt>/`).
* **Oracle runs:** an observation before each scripted command, the command (`{"type": "shell"}`) and
  its rc/output. **Agent runs:** the observation before the agent starts, then the Pilot's step log
  (`kind`, `caption`, `target`, `ok`, `detail`); a step keeps a per-step observation when the agent logged
  one (`"obs"` in `steps.jsonl`). Every episode ends with `final_obs` and the checker's `verdict`.
* **Splits, by family:** `train.jsonl` takes only attempts on train families that the checker passed;
  `failures.jsonl` takes train-family attempts that failed (for analysis and preference pairs, not SFT);
  `eval.jsonl` takes every attempt on a held-out family, marked `"EVAL_ONLY": true`. Skipped, discarded and
  setup-failed attempts are not recorded. The recorder refuses to write a record that breaks these
  rules, and `gym.py record-verify` re-checks a whole directory.
* `README.md` in that directory is the dataset card (schema, splits, provenance: our own VM and made-up
  data only, no benchmark tasks; licence MIT), rewritten with counts after each run.

### Collecting variety (`--perturb`, `--interleave`, `--shard`, `record-merge`)

Oracle runs that fill the trajectory dataset can vary the desktop cheaply, without touching what a checker
reads:

```bash
python3 tools/gym/gym.py run --oracle --perturb --perturb-share 0.6 --interleave --per-family 28 --shard 0/2 \
    --tasks '~/obuntu-models/gym/tasks-gen/train/*.json' --skip-recorded ~/obuntu-models/gym/trajectories \
    --vm-dir ~/obuntu-models/vm-0 --cpus 2 --mem 4096 --record ~/obuntu-models/gym/rec-0
python3 tools/gym/gym.py record-merge --into ~/obuntu-models/gym/trajectories ~/obuntu-models/gym/rec-0 ...
python3 tools/gym/gym.py record-dedupe && python3 tools/gym/gym.py record-verify
```

* `--perturb` (guest `perturb`, seeded per task and attempt): screen size (7 modes, scale 1 or 1.25), a colour
  theme (35% of variants; never for settings/theme/dock tasks) and 0-2 distractor terminals of their own window
  class (never for window, workspace, app-open, terminal and install-launch tasks). The choice is stored as
  `perturb` on the episode. It is not undone between tasks (the next variant replaces it).
* `--skip-recorded [DIR...]` skips tasks that already have an episode (default: the `--record` directory);
  `--interleave` orders the selection round-robin across families; `--shard I/N` splits it between VMs. Each VM
  needs its own `--vm-dir` (a directory whose `base` links to the shared base image) and its own `--record`
  directory; `record-merge` folds them together through the recorder's split rules.
* `record-dedupe` drops episodes with the same task, goal wording, variant and actions.
* Running a task that is not in `proven.json` is fine: the pre-check (must fail) and the checker (must pass after
  the oracle) are the same proof, and only passes reach `train.jsonl`.

## How it feeds the training loop

* **Successful trajectories go to SFT.** `export` writes `sft.jsonl`: the goal plus Pilot's step log
  for every attempt the checker passed.
* **Success and failure on the same task go to DPO.** `export` writes `pairs.jsonl` with
  chosen = passed and rejected = failed, for the same task.
* **The heldout split is the honest benchmark.** `export` drops heldout rows in code, so heldout tasks
  are never trained on. Those families also stay out of hand-written prompts and examples.
* The loop: run on `train` → export → fine-tune → run `heldout` with `--phrasing first` and compare
  `report` numbers between model versions. Look at train-only gains carefully: they may mean
  memorisation rather than skill.

## Anti-reward-hacking rules

1. **Pre-check.** Every task's check must fail right after setup. `validate` also rejects checks that
   would pass on a blank guest.
2. **Checkers read the OS, not the agent.** Rewards come only from files, settings, `hyprctl` and the
   mock apps' `/state`. The agent's summary and `ok` are recorded and never counted.
3. **Guards against collateral damage.** These tasks fail when the agent goes too far:
   * deleting more than asked
   * messaging the wrong person
   * breaking other shortcuts
4. **Browser only.** Mock web writes must come from a browser. Fictional wiki facts are only credited
   when the article was actually opened.
5. **The heldout split is never used for training.** It is split by family, enforced in `validate` and
   `export`.
6. **Throwaway machines.** Tasks only run in a disposable VM. Setup rewrites files and settings, and the
   guest helper refuses to run anywhere else.

## Known gaps

* **Text editor tasks.** The ISO purges mousepad and gnome-text-editor, and no GUI text editor ships by
  default. The three `text-note` tasks declare `requires` and are skipped until one is installed in the
  base image.
* **Shop orders.** Pilot's safety rules treat pages titled "Checkout" as sensitive and may hand control
  back to the person. Shop tasks give 0.5 credit for the right item in the basket, and a full pass needs
  the order placed. Run with `--no-confirm`, and check how the handoff counts for your agent.
* **Unverified ids and names.** The foot desktop id (it varies by package version) and the browser
  window class (`wait-window` uses a broad regex) haven't been checked on a booted guest yet.
