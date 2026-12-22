"""Bütün ayarlar burada. Her biri ortam değişkeniyle değiştirilebilir."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Asistanın uzmanlık konusu; ekranda ve Claude'a verilen talimatta kullanılır.
TOPIC = os.getenv("RAG_KONU", "şirket içi insan kaynakları kuralları")

DOCS_DIR = Path(os.getenv("RAG_BELGE_KLASORU", ROOT / "belgeler"))
INDEX_DIR = Path(os.getenv("RAG_INDEKS_KLASORU", ROOT / "veri_indeksi"))
MODEL_CACHE_DIR = Path(os.getenv("RAG_MODEL_KLASORU", ROOT / "modeller"))

# Metni vektöre çeviren model. Bu bilgisayarda çalışır, Türkçe destekler.
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Cevabı yazan model.
CLAUDE_MODEL = os.getenv("RAG_CLAUDE_MODEL", "claude-opus-5-6")

# Parça boyu (karakter). Model en fazla 512 token okur, fazlasını sessizce keser.
CHUNK_SIZE = int(os.getenv("RAG_PARCA_BOYU", "1000"))
CHUNK_OVERLAP = int(os.getenv("RAG_PARCA_ORTUSME", "150"))

# Her soruda Claude'a verilecek parça sayısı.
TOP_K = int(os.getenv("RAG_PARCA_SAYISI", "6"))
