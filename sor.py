"""Ekran olmadan deneme aracı.

python sor.py "Yıllık izin kaç gün?"          -> cevap ve kaynaklar
python sor.py --ara "Yıllık izin kaç gün?"    -> yalnızca bulunan parçalar (API gerekmez)
"""

import argparse
import sys

import anthropic

from rag.assistant import Answer, Assistant, explain_error
from rag.embedder import Embedder
from rag.index import DocumentIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Belgelere soru sor")
    parser.add_argument("soru")
    parser.add_argument("--ara", action="store_true", help="yalnızca bulunan parçaları göster")
    args = parser.parse_args()

    index = DocumentIndex(Embedder())
    for name, problem in index.sync().problems.items():
        print(f"UYARI {name}: {problem}", file=sys.stderr)

    if args.ara:
        for passage in index.search(args.soru):
            print(f"--- {passage.score:.3f}  {passage.label}\n{passage.text}\n")
        return

    answer = Answer()
    try:
        for piece in Assistant(index).stream(args.soru, [], answer):
            print(piece, end="", flush=True)
    except anthropic.AnthropicError as error:
        sys.exit(explain_error(error))
    print("\n\nKaynaklar:")
    for number, passage in enumerate(answer.sources, start=1):
        print(f"[{number}] {passage.label}")


if __name__ == "__main__":
    main()
