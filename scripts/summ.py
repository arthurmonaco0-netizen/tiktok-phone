import json, sys, glob, os
d = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob(os.path.expanduser("~/.tiktok-phone/sessions/*/")))[-1]
for l in open(os.path.join(d, "events.jsonl")):
    e = json.loads(l); t = e["type"]
    if t == "stats": print("STATS", {k: e[k] for k in ("videos","watched","skipped","ended","gesture_retries","gesture_failed")}, json.dumps(e["latency"])); continue
    keep = {k: v for k, v in e.items() if k not in ("v","ts","session","seq","layout","window","text","mono_ms")}
    if t == "video.classified": keep["text"] = e.get("text","")[:70].replace("\n"," | ")
    print(round(e["mono_ms"]/1000 % 10000, 2), json.dumps(keep, ensure_ascii=False)[:240])
