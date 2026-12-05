# tiktok-phone

**Low-latency autonomous TikTok navigation on a real iPhone, through macOS iPhone Mirroring, orchestrated by Claude Code.**

*Navegação autônoma e de baixa latência no TikTok de um iPhone real, pelo Espelhamento do iPhone no macOS, orquestrada pelo Claude Code.* (Resumo em português abaixo.)

The engine watches the mirrored screen in real time, decides **on the Mac, without an LLM in the loop**, whether each video belongs to a configured niche, and then:

- **in niche** → watches it to the **real end** (read from TikTok's own progress bar, extrapolated so the swipe lands on the end rather than after the loop);
- **out of niche / ad / LIVE** → swipes to the next video in about **0.1 s**;
- streams events (`video.classified`, `video.ended`, `alert`, `stats` …) so Claude Code only **configures, starts, monitors and stops** it.

Built on [phone-harness](https://github.com/phone-harness/phone-harness), which provides the iPhone Mirroring window discovery, focus, session-state and input primitives. This project adds continuous capture, the detectors, the decision engine and the control API.

## How it works

```
 iPhone Mirroring window
        │  ScreenCaptureKit (3 live streams, hardware-scaled, ~1 ms to our process)
        ├── tiny gray 78×174 @60 fps ──► motion / transition / visual-loop detector
        ├── progress-bar strip 630×16 @60 fps ──► BarReader ──► EndPredictor
        └── color 315×694 @8 fps ──► Vision OCR (pt/en) + MobileCLIP-S2 (Neural Engine)
                                              │
                         NicheClassifier (keywords · hashtags · creators · CLIP prompts · examples)
                                              │
 Engine state machine: SETTLING → CLASSIFYING → WATCHING / SKIP → (swipe) …
        │                                     │
  trackpad-flick gesture (CGEvent)      events.jsonl + HTTP/SSE on 127.0.0.1
                                              │
                                        Claude Code (skill)
```

Key findings that shaped it (macOS 27.2, Apple M4):

| Problem | What works |
|---|---|
| Screenshots are slow (~100 ms) and gray on macOS 27 | `SCStream` per window: ~1 ms composition→callback, 6 % CPU for all streams |
| Synthetic vertical drags are dropped by iPhone Mirroring; plain/phased scroll leaves the feed **stuck between pages** | A trackpad flick: phased scroll events that carry the **IORegistry id of the Mac's real trackpad** + velocity fields + momentum tail (recipe measured by [mirroir-mcp](https://github.com/jfarcand/mirroir-mcp)). 100 % of tested swipes advanced exactly one video |
| Progress bar is semi-transparent over arbitrary video | At 2 px/pt the bar has a band and a thin line sharing the same background; the *line − band* contrast is background-independent. A per-frame median + Otsu-style prefix split gives a smooth progress reading |
| The bar's last pixels are unreadable | Robust line fit of progress(t) over the whole video, extrapolated to 1.0 (the restart); fires `lead_ms` before |
| Ads, photo posts, shop posts and LIVE have **no bar** | Visual loop detector (signature of the first 1.2 s vs. later frames) + `max_watch_s` cap |
| Video left paused | TikTok shows "Encontrar semelhantes / Pesquisar esta imagem" only while paused → one tap resumes |
| phone-harness reports a live session as *blocked* on macOS 27 (it reads the mirroring toolbar) | Require real interstitial text **and** frozen frames |

## Benchmarks

Measured on a MacBook Air M4 (16 GB), macOS 27.2, live TikTok feed. Full report: [bench/report.md](bench/report.md).

| What | Result |
|---|---|
| Capture: frame composed → available to the engine | **1.0 ms** p50 · 1.3 ms p95 (n=10 226) |
| Progress-bar reading per frame (CPU) | 0.9 ms p50 |
| Classification: video settled → decision (OCR + MobileCLIP + rules) | **212 ms** p50 · 1.5 s p95 (undecided videos wait for more frames) |
| Irrelevant video: decision → screen starts moving | **122 ms** p50 · 328 ms p95 |
| Gesture: first event → screen starts moving | 124 ms p50 · 247 ms p95 (n=122, 0 failures, 1 retry) |
| Swipes that advanced exactly one video (calibration) | 24/24 |
| End detected → screen starts moving | 173 ms p50 (n=7) |
| End prediction error vs. real restart (observe mode) | median 148 ms, p95 673 ms (n=5) — the restart itself ("wrap") is caught within ~50 ms |
| How watched videos ended (n=20) | bar prediction 3 · bar restart 5 · visual loop 6 · `max_watch` cap 6 (long videos ≥ 90–180 s) |
| Throughput when the feed is mostly off-niche | 87 videos in 4 min (≈ 22/min, skipping) |
| Niche classification vs. labels (n=86, 1 fitness video in that feed) | accuracy 0.98 · recall 1.0 · precision 0.33 (2 gym-clothing shop posts watched) |

Honest caveats: the end-prediction and classification samples are small; the labels were made offline by Claude looking at saved keyframes (not by a human), on a feed that had very little niche content. Reproduce with `tiktok-phone run --observe` and `tiktok-phone bench --labels`.

## Install

Requirements: macOS 15+ with iPhone Mirroring paired, Apple Silicon, [uv](https://docs.astral.sh/uv/), Python 3.12.

```bash
git clone https://github.com/arthurmonaco0-netizen/tiktok-phone && cd tiktok-phone
uv sync
uv run tiktok-phone models fetch     # MobileCLIP-S2 Core ML (~190 MB, Apple's HF repo)
uv run tiktok-phone doctor
```

Grant **Screen Recording** and **Accessibility** to the app that runs it (Terminal / Claude). Open iPhone Mirroring, keep the iPhone locked, open TikTok on *For You*.

## Use

```bash
tiktok-phone run   -p profiles/fitness.yaml -d 30         # foreground
tiktok-phone start -p profiles/fitness.yaml -d 30         # background daemon
tiktok-phone events -f -t session,alert,stats --compact    # follow events
tiktok-phone status | stop
tiktok-phone bench [session-dir ...] [--labels labels.csv] # report
tiktok-phone calibrate -n 10                               # test the swipe
```

HTTP API (daemon, 127.0.0.1:8765): `POST /start {"profile", "duration_min", "observe"}`, `POST /stop`, `GET /status`, `GET /events?types=video.,alert` (SSE).

### Profile

See [profiles/fitness.yaml](profiles/fitness.yaml). `keywords`/`hashtags`/`creators` are matched in on-screen text; `clip_prompts` are short English scene descriptions for the visual model (include *and* exclude); `examples.include_dir` adds few-shot images. `policy` sets threshold, deadline and what to do with ads, LIVE, photo posts/carousels (skipped by default: they have no duration) and undecided videos.

**Image-only decisions** (`policy.visual_only_threshold`, default 0.95): when the caption, hashtags and creator give no niche signal, the visual model alone must be this sure to watch; likes always need a caption/hashtag/creator signal. Creator posts marked *Parceria paga / Paid partnership* are classified like any video (only TikTok's own *Patrocinado/Sponsored* ads follow `policy.ads`).

**Low-engagement filter** (`policy.min_likes`, default 500): in-niche videos whose like count (read from the right rail) is below this are skipped too (`kind: low_likes`); if the count can't be read the video is kept. `0` turns it off.

**Occasional likes** (`likes`, on by default): only in-niche videos with at least `min_likes` (default 5 000, read from the right rail), about one every `every` videos (default 15) with a random gap of `every·(1±jitter)` videos, by double-tap 2.5–9 s into the watch. The rail heart is checked afterwards (`video.liked` event, `verified`).

**Human pacing** (`engine.human_delay`, on by default): the decision is still instant, but the swipe waits a sampled "look, think, act" time — skips land 0.8–2 s after the video appears (median 1.6 s), ends 0.3–2 s after the real end (median 0.7 s). Tune `skip_ms` / `end_ms` as `[median, min, max]`, or set `human_delay: false` for raw speed. The latency benchmarks measure from the moment the swipe is released.

### With Claude Code

Copy `skills/tiktok-phone/` into `~/.claude/skills/`. Then ask *"roda 30 min no TikTok da @conta"*: Claude collects the niche, writes the profile, starts the engine and follows only `session/alert/stats` events.

### Optional: Apple on-device model as tie-breaker

`uv sync --extra fm` + `engine.foundation_models: true`. Needs a full Xcode install and Apple Intelligence; consulted only for ambiguous videos, text only. **Not tested by the author** (no Xcode on the test machine).

## Limitations

- While a session runs, the Mac's cursor is parked on the mirroring window and the window must stay in front — don't use the Mac at the same time.
- Unlocking the iPhone pauses mirroring (the engine waits and resumes).
- Gestures rely on undocumented CGEvent scroll fields; a macOS update may change them.
- Videos without a progress bar rely on the visual loop detector, validated on fewer cases; very long videos are cut by `max_watch_s` (default 180 s).
- Niche classification is zero-shot: tune `clip_prompts`, `keywords` and `threshold` per account, or add example images.
- Use it on your own account and respect TikTok's terms.

## Resumo em português

Ferramenta local que navega o TikTok pelo Espelhamento do iPhone: assiste até o fim real o que é do nicho e pula o resto em ~0,1 s, sem chamar IA a cada vídeo. O Claude Code só configura, inicia, acompanha os eventos e para. Instalação e uso acima; a skill em `skills/tiktok-phone/` ensina o Claude a orquestrar.

## License

MIT. Model weights are downloaded from Apple's Hugging Face repository under Apple's license and are not redistributed here.
