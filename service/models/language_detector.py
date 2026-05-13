import re

try:
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 0
    _LD_AVAILABLE = True
except Exception:
    _LD_AVAILABLE = False


_CYR = re.compile(r"[Ѐ-ӿ]")
_LAT = re.compile(r"[A-Za-z]")


class LanguageDetector:
    def __init__(self, supported=("ru", "en")):
        self.supported = supported

    def detect(self, text):
        text = (text or "").strip()
        if not text:
            return "other"

        if _LD_AVAILABLE:
            try:
                guesses = detect_langs(text[:1000])
                if guesses:
                    top = guesses[0]
                    if top.lang in self.supported and top.prob >= 0.5:
                        return top.lang
                    if top.lang in ("ru", "en"):
                        return top.lang
            except Exception:
                pass

        cyr = len(_CYR.findall(text))
        lat = len(_LAT.findall(text))
        if cyr == 0 and lat == 0:
            return "other"
        return "ru" if cyr >= lat else "en"
