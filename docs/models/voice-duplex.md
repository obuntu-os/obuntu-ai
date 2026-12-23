# Voice: end-of-turn, talk-over, spoken replies, faster speech-to-text (Experimental)

Ideas taken from Omarchy's voice assistant (omacom/omarchy PR 22028, MIT) and built the Obuntu way: optional, local, off or "auto when installed", nothing in git that is a model. Status of every part: **Experimental** (feature `voice-duplex`). Nothing here has been tried with the owner's real voice on the real desktop; tests use synthetic audio only.

## 1. Know when you have finished speaking (`voice/turn.py`)

A fixed pause ends a request too early when you stop to think and too late when you are plainly done. Two small models fix that:

| Model | Job | Licence | Size | Cost here (28-thread laptop, busy: load average ~20) |
|---|---|---|---|---|
| Silero VAD v5.1.2 | is it speech right now (32 ms frames) | MIT, Silero Team | 2.3 MB | 0.27 ms per frame |
| Smart Turn v3.2 (CPU, int8) | has the speaker finished their turn (listens to the last 8 s: tone, trailing "and", fillers) | BSD-2-Clause, Daily / pipecat-ai | 8.7 MB | ~75 ms per pause (+3 ms our log-mel front end) |

Policy (`turn.policy`, pure): after 0.3 s of quiet, a turn judged finished with p >= 0.8 ends now (instead of the 0.45 s fixed pause, and instead of waiting 1.2 s before a multi-phrase request is sent); judged clearly unfinished (p < 0.3) is waited for up to 2.1 s; anything in between keeps exactly the old fixed pause, so it is never worse than before. Short phrases that are not instant commands are already stitched into one request (`pending`), so a request spoken in pieces runs once, after the real end. Settings (`obuntu-voice set turn_detection auto|off`): auto = used when the models are installed, otherwise the fixed pause.

Install: `obuntu-model-fetch turn` (two files, upstream pinned revisions, sha256 checked, `LICENSE-NOTES.txt` next to them). Removing the folder switches it off. The Whisper log-mel front end is our own numpy code, checked against the reference extractor: max difference 1.7e-5 on 3 test signals.

**Measured** (`tools/bench/turn_bench.py`, synthetic Kokoro speech + 4 test clips; no microphone): finished sentences are judged finished 24/24 (mean p 0.96). Unfinished fragments are **not** reliably detected on synthetic speech (4/20 below 0.6): a text-to-speech voice always ends a fragment like the end of a sentence, so this set cannot show Smart Turn's real strength (human trailing-off, hesitation sounds). I did not record anyone to measure it; this part needs the owner's own speech to be called accurate. What the numbers do show: finished speech is never held back, the time cost is small, and a doubtful judgement falls back to the old pause.

## 2. Talk over the assistant (`voice/duplex.py`, `obuntu-voice-duplex`) and media ducking (`voice/duck.py`)

**Echo cancellation.** `obuntu-voice-duplex on` starts PipeWire's WebRTC echo canceller (`libpipewire-module-echo-cancel`, monitor mode, so it cancels whatever really comes out of the speakers: the assistant's voice, music, a video) as a small background `pipewire -c` client (a transient systemd user unit, so `off` stops it cleanly; `--persistent` also writes `~/.config/pipewire/pipewire.conf.d/70-obuntu-echo-cancel.conf` so it is loaded at every login). It adds **one** extra microphone, "Obuntu echo-free mic" (`obuntu_echo_free_mic`), and Obuntu Voice records from it only while the setting `talk_over` is on and that node really exists (never a dead target).

What it deliberately does not touch, for the owner's audio setup:
- the **hardware microphone gain**: the canceller runs with WebRTC gain control, noise suppression and high-pass all OFF, so it cannot move the level that `obuntu-mic-level` and the WirePlumber soft-mixer drop-in (`51-obuntu-mic-level.conf`) hold fixed;
- the **default microphone**: the new node has a low priority (100), so nothing else switches to it;
- the **"Voice Mic" filter chain** (`voice_mic`, high-pass 90 Hz): when that node exists the canceller is pinned to listen to it, so its filtering stays in front. The canceller's own reference is the speaker monitor.

Tested in a **private PipeWire daemon with null devices** (no sound card, no microphone): the module arguments load, the extra source appears next to an untouched fake "voice_mic", and `off` removes it. Not tested: how well it cancels real room echo on the real laptop (needs a real speaker + microphone test with the owner). It is off by default.

**Media ducking.** With `duck_media` on, other apps' streams are turned to 25% while a voice session listens and put back **exactly** when it ends: per channel, raw volume numbers (so a 100% / 80% balance comes back as 100% / 80%, not 100% / 100%). If you move a stream's slider yourself meanwhile, your value is kept; streams that start while ducked are ducked too; the assistant's own streams, paused and muted streams are never touched; a crash leaves a small state file in the runtime folder and the next start restores from it. Off by default.

## 3. Spoken replies (`voice/speak.py`; settings `speak_replies`, `speak_voice`, `speak_speed`)

Off by default. The reply is cut into clauses while the language model is still writing it (`stream: true` on the local llama.cpp server; other back ends speak the finished answer), each clause is made by **Kokoro-82M v1.0** (Apache-2.0, int8, run by sherpa-onnx which the voice stack already uses) and played through one `pw-play` stream while the next is being made. A voice is chosen in **AI Hub > Voice > Talking with it** (15 English voices). "Stop" or, with talk-over on, speaking over it silences it at once (Silero on the echo-free microphone, 0.3 s of speech). Other apps are ducked while it speaks (if `duck_media` is on). Download: `obuntu-voice-models download kokoro-v1.0-int8` (132 MB, sha256 pinned, GitHub release of k2-fsa/sherpa-onnx). Licences: Kokoro Apache-2.0; the download also carries espeak-ng data (GPL-3.0) which we do not redistribute.


**Pokka Mini is the default voice since 2026-12-23** (bgub/pokka, Apache-2.0; Kyutai Mimi CC-BY-4.0; studio voices CC0-1.0 or CC-BY-4.0, credited in the bundle). Download: `obuntu-voice-models download pokka-mini-q8` (162 MB, 44 files pinned to one revision with sha256); runtime `pokka-tts==1.0.5`, pip-installed into the voice venv (it only adds packages). It runs on the CPU with a 4-thread pool, never on the shared GPU. Kokoro still works (`obuntu-voice-models use speech kokoro-v1.0-int8`).

Measured on the laptop (load average about 2.5), 16 assistant-style sentences (212 words), each engine as Obuntu runs it (CPU, 4 threads). Naturalness is UTMOS22-strong (tarepan/SpeechMOS v1.2.0); WER is from transcribing each clip with Ribbon 1, numbers normalised; Pokka streams, so its first audio is the first chunk, Kokoro's is the whole sentence.

| Voice | UTMOS22 | WER | First audio (median) | Real-time factor |
| --- | --- | --- | --- | --- |
| Pokka Mini en-us-f (default) | 4.10 | 0.5% | 80 ms | 12.7x |
| Kokoro af_heart (old default) | 3.88 | 7.1% | 3.1 s | 1.2x |
| Pokka Mini en-gb-m | 3.93 | 0.9% | 108 ms | 9.5x |
| Kokoro bm_george | 3.04 | 6.1% | 3.5 s | 1.2x |

Pokka scored higher than Kokoro's default voice on 13 of 16 sentences (paired t p = 0.005) and than the UK Kokoro voice on all 16. Kokoro's errors are words its lexicon lacks, skipped silently (24 across the two voices: numbers, "Firefox", "Hyprland", "minutes", "opened"). Peak memory: Pokka Mini 245 MB, Kokoro 385 MB. Not measured: a blind listening test, the GPU backends, and Pokka's 14 other languages. Scripts and audio stayed outside git (`~/obuntu-models/pokka-eval`).

The paragraph below is the original Kokoro measurement.

**Measured on the laptop while it was heavily loaded (load average 12-20, 4 threads):** the first clause reaches the first sample after about 4 s (real-time factor about 2: it makes 1 s of speech in 2 s), so on a busy processor this is **slower than speaking**; a quiet processor would be roughly 2-3x better, not measured. The text side is instant (the first clause is ready 0.15 s after the first token). The installed sherpa-onnx 2.0.4 build has no espeak front end, so words missing from Kokoro's lexicon are skipped (e.g. "Firefox"), and Piper voices (which would be about 20x faster) cannot start at all ("no frontend available"); there is no GPU path in the installed onnxruntime. So: **Experimental, and not worth turning on until the speech engine is updated** (a sherpa-onnx build with espeak, or onnxruntime with CUDA). No sound was ever played during testing; the player, ducking and flag are tested with fakes.

## 4. Parakeet TDT v3 for speech to text (catalog entry `parakeet-tdt-0.6b-v3`)

NVIDIA Parakeet-TDT 0.6B v3 (CC-BY-4.0: **credit NVIDIA**, huggingface.co/nvidia/parakeet-tdt-0.6b-v3), int8 export from k2-fsa/sherpa-onnx (488 MB, sha256 pinned), same runtime as Ribbon 1 (which is OpenWhispr's fine-tune of it, AGPL-3.0, and stays the default). The finder already prefers this family to Whisper whenever your language is one of the 25 it covers and sherpa-onnx can run; set `"permissive_licences_only": true` in the voice-models config and the finder picks stock Parakeet instead of Ribbon. CPU and GPU: it uses the same placement code as Ribbon (the CUDA provider if the sherpa-onnx build has it; this laptop's build does not, so it runs on the CPU).

Measured here (busy CPU, 8 threads, 4 clips): English, German, Spanish, French all transcribed correctly in 0.8-1.0 s for 2.8-5.3 s of audio (real-time factor 0.18-0.29, i.e. 3.5-5x faster than real time while the machine was loaded); Ribbon 1 on the same clips: 0.6-1.3 s. Not measured against Whisper on this machine in this session and not on real dictation.

## 5. Corner indicator (DictateHud.qml)

Two thin lines in the bottom-right corner in the theme's text colour (monochrome), following the voice level while listening, breathing while thinking, pulsing while speaking; part of the existing DictateHud (a second layer window it loads only while needed). Click-through (empty input region), hidden while `hyprlock` runs (checked every 2 s) and the moment the session ends; `corner_effect: false` turns it off; no animation with reduced motion.

## Deploy

Overlay files: `voice/{turn,duplex,duck,speak,followup}.py`, `voice/{engine,models,store,dictate_daemon,s1}.py`, `ai/cascade.py`, `usr/share/obuntu/ai/cascade.json`, `usr/local/bin/{obuntu-voice,obuntu-voice-models,obuntu-voice-duplex,obuntu-model-fetch}`, the two QML overlays. Optional downloads (nothing is fetched by itself): `obuntu-model-fetch turn`; `obuntu-voice-models download kokoro-v1.0-int8`; `obuntu-voice-models download parakeet-tdt-0.6b-v3`. Settings: `obuntu-voice set turn_detection auto|off`, `talk_over`, `duck_media`, `speak_replies`, `speak_voice`, `corner_effect`; `obuntu-voice-duplex on|off [--persistent]`.
