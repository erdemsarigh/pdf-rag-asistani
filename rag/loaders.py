"""1. ADIM - OKUMA: dosyaları düz metne çevirir.

Her dosya bir Section listesi olur. Section, cevapta kaynak olarak
gösterilebilecek en küçük yerdir: PDF'te sayfa, Excel'de çalışma sayfası.
"""

import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pypdf import PdfReader


@dataclass(frozen=True)
class Section:
    text: str
    location: str  # "sayfa 3", "sayfa: Fiyatlar" gibi; yoksa boş


class UnreadableFile(Exception):
    """Dosya okunamadı veya içinde metin yok."""


def _load_pdf(path: Path) -> list[Section]:
    reader = PdfReader(path)
    if reader.is_encrypted and not reader.decrypt(""):
        raise UnreadableFile("PDF parola korumalı")
    return [
        Section(page.extract_text() or "", f"sayfa {number}")
        for number, page in enumerate(reader.pages, start=1)
    ]


def _decode(raw: bytes) -> str:
    # Türkçe Excel'in ürettiği eski CSV'ler çoğunlukla UTF-8 değil Windows-1254'tür.
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1254", errors="replace")


def _table_to_text(table: pd.DataFrame) -> str:
    """Her satırı sütun adlarıyla yazar.

    "Ankara; 1200" tek başına anlamsızdır; "Şehir: Ankara; Tutar: 1200" ise
    tablodan koparıldığında bile aranabilir ve anlaşılır.
    """
    lines = []
    for row in table.fillna("").to_dict(orient="records"):
        cells = [f"{name}: {str(value).strip()}" for name, value in row.items() if str(value).strip()]
        if cells:
            lines.append("; ".join(cells))
    return "\n".join(lines)


def _load_csv(path: Path) -> list[Section]:
    content = _decode(path.read_bytes())
    header = content.partition("\n")[0]
    separator = max(";,\t|", key=header.count)
    table = pd.read_csv(io.StringIO(content), sep=separator, dtype=str)
    return [Section(_table_to_text(table), "")]


def _load_excel(path: Path) -> list[Section]:
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    return [Section(_table_to_text(table), f"sayfa: {name}") for name, table in sheets.items()]


def _load_text(path: Path) -> list[Section]:
    return [Section(_decode(path.read_bytes()), "")]


LOADERS = {
    ".pdf": _load_pdf,
    ".csv": _load_csv,
    ".xlsx": _load_excel,
    ".txt": _load_text,
    ".md": _load_text,
}


def load_file(path: Path) -> list[Section]:
    try:
        sections = LOADERS[path.suffix.lower()](path)
    except UnreadableFile:
        raise
    except Exception as error:  # bozuk tek bir dosya bütün indekslemeyi durdurmasın
        raise UnreadableFile(f"dosya açılamadı ({error})") from error
    sections = [section for section in sections if section.text.strip()]
    if not sections:
        raise UnreadableFile("içinde metin bulunamadı (taranmış PDF ise önce OCR gerekir)")
    return sections
