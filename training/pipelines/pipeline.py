from dataclasses import dataclass, field

from .preprocessing import Document, parse_bytes
from .language_detection import detect
from .filtering import filter_documents
from .classification import ZeroShotCategorizer, classify
from .clustering import Cluster, cluster_documents
from .headline_selection import select_headlines

from models.embedder import Embedder
from models.language_detector import LanguageDetector
from models.headline_selector import HeadlineGenerator


@dataclass
class PipelineConfig:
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
        self.categorizer = ZeroShotCategorizer(embedder=self.embedder)
        self.headline_generator = HeadlineGenerator(enabled=self.config.abstractive_headlines)

    def run(self, docs):
        n_in = len(docs)
        docs = detect(docs, self.lang_detector)
        docs = filter_documents(
            docs,
            allowed_langs=self.config.allowed_langs,
            min_chars=self.config.min_chars,
        )
        docs = classify(docs, self.categorizer)
        clusters = cluster_documents(
            docs,
            threshold=self.config.cluster_threshold,
            embedder=self.embedder,
        )
        clusters = select_headlines(clusters, self.headline_generator)

        stats = {
            "input": n_in,
            "kept": len(docs),
            "clusters": len(clusters),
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
