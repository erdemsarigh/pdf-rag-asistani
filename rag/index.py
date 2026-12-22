"""4. ADIM - SAKLAMA VE ARAMA: vektörleri Chroma'da tutar, en yakınlarını bulur."""

import hashlib
import threading
from dataclasses import dataclass, field
from pathlib import Path

import chromadb
from chromadb.config import Settings

from . import config
from .chunking import split_text
from .loaders import LOADERS, UnreadableFile, load_file


@dataclass(frozen=True)
class Passage:
    text: str
    file: str
    location: str
    score: float  # kosinüs benzerliği; 1'e yakın olan daha benzer

    @property
    def label(self) -> str:
        return f"{self.file}, {self.location}" if self.location else self.file


@dataclass
class SyncReport:
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    problems: dict[str, str] = field(default_factory=dict)


class DocumentIndex:
    def __init__(self, embedder, docs_dir: Path = config.DOCS_DIR, index_dir: Path = config.INDEX_DIR):
        self._embedder = embedder
        self._docs_dir = Path(docs_dir)
        self._lock = threading.Lock()
        client = chromadb.PersistentClient(str(index_dir), Settings(anonymized_telemetry=False))
        # Farklı modelin veya parça boyunun vektörleri birbiriyle karşılaştırılamaz.
        # Bu ayarlar değişince yeni bir koleksiyon açılır ve belgeler baştan indekslenir.
        signature = f"{embedder.name}|{config.CHUNK_SIZE}|{config.CHUNK_OVERLAP}"
        self._collection = client.get_or_create_collection(
            "belgeler-" + hashlib.sha256(signature.encode()).hexdigest()[:12],
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )

    def sync(self) -> SyncReport:
        """İndeksi klasörle eşitler; yalnızca yeni ve değişen dosyaları işler."""
        with self._lock:
            report = SyncReport()
            indexed = self._indexed_files()
            on_disk = self._files_on_disk()

            for name in sorted(indexed.keys() - on_disk.keys()):
                self._collection.delete(where={"file": name})
                report.removed.append(name)

            for name, path in on_disk.items():
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if indexed.get(name) == digest:
                    report.unchanged.append(name)
                    continue
                if name in indexed:
                    self._collection.delete(where={"file": name})
                try:
                    self._add_file(name, path, digest)
                    report.added.append(name)
                except UnreadableFile as error:
                    report.problems[name] = str(error)
            return report

    def search(self, query: str, top_k: int = config.TOP_K) -> list[Passage]:
        """Soruya anlamca en yakın parçaları döndürür."""
        if self._collection.count() == 0:
            return []
        result = self._collection.query(
            query_embeddings=[self._embedder.embed_query(query)],
            n_results=min(top_k, self._collection.count()),
        )
        return [
            Passage(text, meta["file"], meta["location"], 1 - distance)
            for text, meta, distance in zip(
                result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]

    def _files_on_disk(self) -> dict[str, Path]:
        return {
            path.relative_to(self._docs_dir).as_posix(): path
            for path in sorted(self._docs_dir.rglob("*"))
            # "~$" ile başlayanlar Excel'in açık dosyalar için tuttuğu geçici dosyalardır.
            if path.is_file() and path.suffix.lower() in LOADERS and not path.name.startswith(("~$", "."))
        }

    def _indexed_files(self) -> dict[str, str]:
        """Dosya adı -> içerik özeti. Yarım kalmış dosyaların özeti boş döner."""
        found: dict[str, list[dict]] = {}
        for meta in self._collection.get(include=["metadatas"])["metadatas"]:
            found.setdefault(meta["file"], []).append(meta)
        return {
            name: metas[0]["digest"] if len(metas) == metas[0]["chunk_count"] else ""
            for name, metas in found.items()
        }

    def _add_file(self, name: str, path: Path, digest: str) -> None:
        chunks = [
            (chunk, section.location)
            for section in load_file(path)
            for chunk in split_text(section.text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        ]
        for start in range(0, len(chunks), 256):
            batch = chunks[start : start + 256]
            self._collection.add(
                ids=[f"{name}#{start + offset}" for offset in range(len(batch))],
                documents=[text for text, _ in batch],
                # Dosya adı da vektöre katılır: "izin yönetmeliği" gibi bir ipucu,
                # adı geçmeyen parçaların bulunmasına yardım eder.
                embeddings=self._embedder.embed_passages([f"{name}\n{text}" for text, _ in batch]),
                metadatas=[
                    {"file": name, "location": location, "digest": digest, "chunk_count": len(chunks)}
                    for _, location in batch
                ],
            )
