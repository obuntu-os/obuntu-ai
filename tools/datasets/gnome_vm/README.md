# GNOME corpus VM: OSWorld-like grounding rows with correct boxes

GRPO on GroundCUA stopped paying off on OSWorld-G. v4 scored 70.00% against 68.82% (p = 0.49), and v5 68.63% (p = 1.0).
OSWorld runs real Ubuntu GNOME apps on X11, so the next RL prompts should come from such screens. The Pilot harness's
Gym logs don't serve. Their boxes belong to whatever the model clicked, not the correct target, their screenshots are
320 px thumbnails, and the desktop is Hyprland. This directory builds its own corpus with no model in the loop:
a stock Ubuntu 24.04 GNOME VM, a screenshot of each screen, and the AT-SPI tree for that screen.

| Step | File | What it does |
|---|---|---|
| 1 | `build.sh DIR` | Downloads Ubuntu's noble cloud image (checked against SHA256SUMS). cloud-init installs GNOME, LibreOffice Writer/Calc/Impress, Chrome, VS Code, Thunderbird and the AT-SPI tools. It sets up GNOME on **Xorg** with autologin and accessibility on, then powers off. |
| 2 | `run.sh DIR` | Boots a throwaway overlay headless at 1920x1080. ssh listens on 127.0.0.1:2222 and uses a key made only for this VM. |
| 3 | `collect.py` | Over ssh: makes up content (a budget, a report, slides, a small Python project, a three-page local website), launches each app, then takes a random walk of safe clicks. `guest_snapshot.py` saves a screenshot plus every visible element with its screen box at each step. |
| 4 | `build_rows.py` | Turns the snapshots into `train.jsonl` rows in `groundcua_it.py`'s schema, which `grpo_ground.py --rows-jsonl` reads. |

Rules the rows follow:
- **Held-out apps.** GIMP and VLC are never installed or used as targets. With Anki, Blender, Geany and Signal they
  are `held_out_apps.py`, the Actor's unseen-app validation set (groundcua-dev). The scratch grounder holds out a
  different list (`HELD_OUT_APPS` in `tools/kaggle/grounder_scratch_train.py`). Every row carries its app, so that list
  can be applied as well.
- **Why Xorg.** AT-SPI desktop coordinates are global screen pixels only under X11. On Wayland they are relative to
  the window.
- **Which elements become targets.** A target must have a clickable role and a name that is unique on its screen.
  Its box must not be one flat colour. When a dialog or menu is open, the target must lie inside it, which is decided
  from the tree path, because whatever sits under a popup is still reported as "showing".
- **Decontamination.** A screen within 12 bits (256-bit dHash) of an OSWorld-G, UI-Vision or ScreenSpot-Pro image is
  dropped, and so is any row whose instruction matches an evaluation instruction. The benchmarks are only read to
  exclude rows. Nothing here touches `benchmarks/osworld-v2` (EVAL_ONLY) or the Pilot's Gym runs.
- **What a row tests.** Instructions come from templates around the element's name and role ("Click the Bold
  button"). That is grounding by name. OSWorld-G also asks functional questions, such as "the button that makes text
  bold".
