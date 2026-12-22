"""2. ADIM - PARÇALAMA: uzun metni aranabilir küçük parçalara böler."""

import re

# Tercih sırasıyla bölme noktaları: paragraf, satır, cümle sonu, boşluk.
_BOUNDARIES = [r"\n\s*\n", r"\n", r"(?<=[.!?])\s", r"\s"]


def _find_cut(window: str) -> int:
    """Pencerenin ikinci yarısındaki en doğal bölme noktasını bulur."""
    half = len(window) // 2
    for pattern in _BOUNDARIES:
        cuts = [match.end() for match in re.finditer(pattern, window) if match.end() > half]
        if cuts:
            return cuts[-1]
    return len(window)


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Metni en fazla `size` karakterlik, uçları örtüşen parçalara böler.

    Örtüşme, iki parçanın sınırına denk gelen bir bilginin en az bir parçada
    bütün olarak kalma ihtimalini artırır.
    """
    if not 0 <= overlap < size // 2:
        raise ValueError("Örtüşme, parça boyunun yarısından küçük olmalı")

    text = text.strip()
    chunks = []
    start = 0
    while len(text) - start > size:
        end = start + _find_cut(text[start : start + size])
        chunks.append(text[start:end].strip())
        start = end - overlap
        # Örtüşme kelimenin ortasından başlamasın.
        space = re.search(r"\s", text[start:end])
        if space:
            start += space.end()
    chunks.append(text[start:].strip())
    return [chunk for chunk in chunks if chunk]
