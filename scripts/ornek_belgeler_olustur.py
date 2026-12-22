"""belgeler/ klasöründeki örnek dosyaları üretir. Şirket ve bütün veriler uydurmadır."""

from pathlib import Path

import pandas as pd
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

TARGET = Path(__file__).resolve().parent.parent / "belgeler"

LEAVE_POLICY = [
    [
        ("Örnek A.Ş. İzin Yönetmeliği", None),
        ("1. Yıllık ücretli izin", "Kıdemi 1 yıldan 5 yıla kadar olan çalışanlar yılda 16 iş günü, 5 yıldan 15 yıla "
         "kadar olanlar 22 iş günü, 15 yıl ve üzeri olanlar 28 iş günü ücretli izin kullanır. İlk yılını "
         "doldurmamış çalışanlar avans izin olarak en fazla 5 iş günü kullanabilir."),
        ("2. İzin talebi", "İzin talepleri, iznin başlangıcından en az 10 iş günü önce İK portalı üzerinden "
         "yapılır. Yönetici talebi 3 iş günü içinde cevaplar. Cevaplanmayan talepler İK birimine aktarılır."),
        ("3. İzin devri", "Kullanılmayan izinlerin en fazla 8 iş günü bir sonraki yıla devredilir. Devredilen "
         "izinler 30 Haziran tarihine kadar kullanılmalıdır."),
    ],
    [
        ("4. Mazeret izinleri", "Evlilik için 5 iş günü, birinci derece yakının vefatı için 4 iş günü, taşınma için "
         "1 iş günü ücretli mazeret izni verilir. Eşi doğum yapan çalışana 10 iş günü ücretli izin verilir."),
        ("5. Hastalık", "Üç güne kadar olan hastalıklarda çalışanın yöneticisine aynı gün saat 10.00'a kadar haber "
         "vermesi yeterlidir. Üç günü aşan durumlarda sağlık raporu istenir."),
    ],
]

REMOTE_POLICY = [
    [
        ("Örnek A.Ş. Uzaktan Çalışma Rehberi", None),
        ("1. Uzaktan çalışma günleri", "Çalışanlar haftada en fazla 3 gün uzaktan çalışabilir. Salı günü bütün "
         "ekipler ofistedir. Deneme süresindeki çalışanlar haftada en fazla 1 gün uzaktan çalışır."),
        ("2. Ekipman", "Şirket her çalışana dizüstü bilgisayar ve kulaklık verir. Ev ofisi için iki yılda bir "
         "12.000 TL mobilya desteği sağlanır. Destek, fatura karşılığında maaşla birlikte ödenir."),
        ("3. Yurt dışından çalışma", "Yurt dışından çalışma yılda toplam 20 iş gününü geçemez ve en az 15 gün önce "
         "bilgi güvenliği ekibinin onayını gerektirir. Şirket verilerine yalnızca VPN ile erişilir."),
    ],
]

ALLOWANCES = pd.DataFrame(
    [
        ("Ankara", "2.900", "650", "İK-YOL-06"),
        ("İstanbul", "3.600", "800", "İK-YOL-34"),
        ("İzmir", "3.100", "700", "İK-YOL-35"),
        ("Diğer iller", "2.400", "600", "İK-YOL-00"),
    ],
    columns=["Şehir", "Gecelik konaklama üst sınırı (TL)", "Günlük yemek harcırahı (TL)", "Masraf kodu"],
)


def write_pdf(path: Path, pages: list) -> None:
    # PDF'in standart yazı tiplerinde ğ, ş, ı yok; sistemden bir TrueType yazı tipi alınır.
    font = next(
        (p for p in (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                     Path("C:/Windows/Fonts/arial.ttf"),
                     Path("/System/Library/Fonts/Supplemental/Arial.ttf")) if p.exists()),
        None,
    )
    if font is None:
        raise SystemExit("Türkçe karakter içeren bir yazı tipi bulunamadı")
    pdfmetrics.registerFont(TTFont("Govde", str(font)))
    heading = ParagraphStyle("baslik", fontName="Govde", fontSize=14, leading=20, spaceBefore=12)
    body = ParagraphStyle("govde", fontName="Govde", fontSize=11, leading=17)
    story = []
    for number, page in enumerate(pages):
        if number:
            story.append(PageBreak())
        for title, text in page:
            story.append(Paragraph(title, heading))
            story.append(Paragraph(text, body) if text else Spacer(1, 8))
    SimpleDocTemplate(str(path), title=pages[0][0][0]).build(story)


if __name__ == "__main__":
    TARGET.mkdir(exist_ok=True)
    write_pdf(TARGET / "izin-yonetmeligi.pdf", LEAVE_POLICY)
    write_pdf(TARGET / "uzaktan-calisma-rehberi.pdf", REMOTE_POLICY)
    ALLOWANCES.to_csv(TARGET / "seyahat-harcirahlari.csv", sep=";", index=False, encoding="utf-8-sig")
    print(f"Örnek belgeler hazır: {TARGET}")
