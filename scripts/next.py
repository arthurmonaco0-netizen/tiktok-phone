import os; os.environ.setdefault("DO_NOT_TRACK", "1")
import sys
from tiktok_phone.gestures import Swiper
sw = Swiper("trackpad", duration_ms=64, prime=False).arm()
for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 1):
    sw.next(); sw.wait_idle()
    import time; time.sleep(0.5)
