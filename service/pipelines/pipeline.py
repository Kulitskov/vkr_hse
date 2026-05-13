from dataclasses import dataclass, field

from .preprocessing import Document, parse_bytes
from .language_detection import detect
from .filtering import filter_documents
from .classification import ZeroShotCategorizer
from .classifiers import FastTextCategorizer, BERTCategorizer
from .clustering import Cluster, cluster_documents
from .clusterers import cluster_light, cluster_base
from .headline_selection import select_headlines

from models.embedder import Embedder
from models.language_detector import LanguageDetector
from models.headline_selector import HeadlineGenerator


@dataclass
class PipelineConfig:
    mode: str = "base"
    allowed_langs: tuple = ("ru", "en")
    min_chars: int = 30
    cluster_threshold: float = 0.30
    abstractive_headlines: bool = False


@dataclass
class PipelineResult:
    documents: list[Document] = field(default_factory=list)
    clusters: list[Cluster] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def to_dict(self):
        return {
            "stats": self.stats,
            "clusters": [
                {
                    "id": c.id,
                    "lang": c.lang,
                    "category": c.category,
                    "headline": c.headline,
                    "size": c.size,
                    "headline_doc_id": c.headline_doc_id,
                    "docs": [d.to_dict() for d in c.docs],
                }
                for c in self.clusters
            ],
        }


class Pipeline:
    def __init__(self, config=None):
        self.config = config or PipelineConfig()
        self.embedder = Embedder()
        self.lang_detector = LanguageDetector()
        self.headline_generator = HeadlineGenerator(enabled=self.config.abstractive_headlines)
        self._zeroshot = None
        self._fasttext_cat = None
        self._bert_cat = None

    def _zeroshot_categorizer(self):
        if self._zeroshot is None:
            self._zeroshot = ZeroShotCategorizer(embedder=self.embedder)
        return self._zeroshot

    def _categorizer_for(self, mode):
        if mode == "light":
            if self._fasttext_cat is None:
                self._fasttext_cat = FastTextCategorizer()
            if self._fasttext_cat.available:
                return self._fasttext_cat
        if mode == "base":
            if self._bert_cat is None:
                self._bert_cat = BERTCategorizer()
            if self._bert_cat.available:
                return self._bert_cat
        return self._zeroshot_categorizer()

    def _cluster(self, docs, mode):
        if mode == "light":
            return cluster_light(docs)
        if mode == "base":
            return cluster_base(docs, self.embedder)
        return cluster_documents(
            docs, threshold=self.config.cluster_threshold, embedder=self.embedder
        )

    def run(self, docs):
        mode = self.config.mode
        n_in = len(docs)

        docs = detect(docs, self.lang_detector)
        docs = filter_documents(
            docs,
            allowed_langs=self.config.allowed_langs,
            min_chars=self.config.min_chars,
        )
        cat = self._categorizer_for(mode)
        docs = cat.assign(docs)
        clusters = self._cluster(docs, mode)
        clusters = select_headlines(clusters, self.headline_generator)

        stats = {
            "input": n_in,
            "kept": len(docs),
            "clusters": len(clusters),
            "mode": mode,
            "categorizer": type(cat).__name__,
            "by_language": _count(docs, "lang"),
            "by_category": _count(docs, "category"),
        }
        return PipelineResult(documents=docs, clusters=clusters, stats=stats)


def run_pipeline(file_bytes, filename, config=None):
    docs = parse_bytes(file_bytes, filename)
    return Pipeline(config).run(docs)


def _count(docs, attr):
    out = {}
    for d in docs:
        v = getattr(d, attr, None) or "unknown"
        out[v] = out.get(v, 0) + 1
    return out
