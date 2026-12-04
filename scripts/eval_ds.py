import sys, numpy as np
from tiktok_phone.progress import BarReader, EndPredictor
d = np.load(sys.argv[1]); bar, t, sw = d["bar"], d["bar_t"], d["swipes"]
br = BarReader(16, 299, 315, 2.0, pad_above=5.5, pad_below=2.5, hist=5)
seg = np.searchsorted(sw, t)
for k in range(seg.max()+1):
    idx = np.where(seg==k)[0]; ep = EndPredictor(130); br.reset(); hs=[]; evs=[]; bad=0; last=None
    for i in idx:
        rd = br.read(bar[i], t[i]); hs.append(rd.head)
        if rd.head is not None:
            if last is not None and (rd.head < last-0.02 or rd.head > last+0.05): bad += 1
            last = rd.head
        e = ep.update(rd)
        if e and not evs: evs.append((e.kind, round((t[i]-t[idx[0]])/1000,2), e.duration_ms and round(e.duration_ms/1000,1), round(e.eta_ms)))
    v=[h for h in hs if h is not None]
    print(k, "visible %3.0f%%" % (100*len(v)/len(hs)), "range", v and (round(min(v),3), round(max(v),3)), "jumps", bad, evs)
