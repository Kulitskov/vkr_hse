from .preprocessing import Document
from models.language_detector import LanguageDetector


def detect(docs, detector=None):
    detector = detector or LanguageDetector()
    for d in docs:
        if not d.lang:
            d.lang = detector.detect(d.display_text)
    return docs
