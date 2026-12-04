# tiktok-phone benchmark

Sessions: 5 · minutes: 35.5 · videos: 127 (watched 24, skipped 102) · 3.6 videos/min

## Latency

| metric | n | p50 | p95 | unit |
|---|---|---|---|---|
| capture: frame composed → in our process | 10226 | 1.0 | 1.3 | ms |
| progress-bar read per frame (CPU) | 9570 | 0.9 | 3.2 | ms |
| classification: video settled → decision | 126 | 212.2 | 1514.6 | ms |
| irrelevant: decision → screen starts moving | 19 | 121.7 | 328.4 | ms |
| end: end detected → screen starts moving | 7 | 172.6 | 983.7 | ms |
| gesture: first event → screen starts moving | 122 | 124.3 | 247.4 | ms |

## End of video

| how it ended | count |
|---|---|
| bar:predicted | 3 |
| bar:wrap | 5 |
| cap:max_watch | 6 |
| visual:loop | 6 |

Prediction error vs. the real restart (observe mode, n=5): median |err| 148 ms, p95 673 ms, within 250 ms: 60%

## Niche classification (vs. labels)

n=86 · accuracy 0.98 · precision 0.33 · recall 1.0 · TP 1 FP 2 TN 83 FN 0