class HeadlineGenerator:
    def __init__(self, enabled=False, model_name=None):
        self.enabled = enabled
        self.model_name = model_name or "IlyaGusev/mbart_ru_sum_gazeta"
        self._tokenizer = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def generate(self, cluster):
        if not self.enabled:
            return ""
        self._load()
        joined = " ".join(d.title for d in cluster.docs[:5] if d.title)
        if not joined:
            return ""
        inputs = self._tokenizer(joined, max_length=512, truncation=True, return_tensors="pt")
        out = self._model.generate(**inputs, max_length=40, num_beams=4)
        return self._tokenizer.decode(out[0], skip_special_tokens=True)
