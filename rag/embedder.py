"""3. ADIM - VEKTÖRE ÇEVİRME: metni, anlamını temsil eden sayılara dönüştürür."""

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

from . import config


class Embedder:
    """multilingual-e5-small modelini yerelde çalıştırır.

    Model ilk kullanımda bir kez indirilir (yaklaşık 0,5 GB). Belgeler bu adımda
    bilgisayardan çıkmaz.
    """

    name = config.EMBEDDING_MODEL

    def __init__(self) -> None:
        known = {model["model"] for model in TextEmbedding.list_supported_models()}
        if self.name not in known:
            TextEmbedding.add_custom_model(
                model=self.name,
                pooling=PoolingType.MEAN,
                normalization=True,
                sources=ModelSource(hf=self.name),
                dim=384,
                model_file="onnx/model.onnx",
            )
        self._model = TextEmbedding(self.name, cache_dir=str(config.MODEL_CACHE_DIR))

    # E5 modelleri soru ile belgeyi bu ön eklerle ayırt edecek şekilde eğitildi.
    # Ön ekler unutulursa hata oluşmaz ama arama kalitesi düşer.
    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return self._embed([f"passage: {text}" for text in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"query: {text}"])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts, batch_size=16)]
