# PDF RAG Asistanı

Bir klasördeki PDF, Excel, CSV, TXT ve Markdown dosyalarını okur, kullanıcının sorusuna yalnızca
bu dosyalara dayanarak ve kaynak göstererek cevap verir.

`belgeler/` klasöründeki örnekler uydurma bir şirkete aittir.

## Kurulum

Python 3.11 veya üzeri gerekir.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Cevapları Claude yazdığı için bir Claude API kimliği gerekir (claude.ai aboneliğinden ayrıdır, kullandıkça ödenir):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

## Çalıştırma

```bash
streamlit run app.py
```

Tarayıcıda http://localhost:8501 açılır. İlk açılışta yaklaşık 0,5 GB'lık arama modeli bir kez indirilir.

Komut satırından denemek için:

```bash
python sor.py --ara "Evden haftada kaç gün çalışabilirim?"   # yalnızca bulunan parçalar, API gerekmez
python sor.py "Evden haftada kaç gün çalışabilirim?"         # kaynaklı cevap
```

## Kendi belgelerinizi kullanma

1. `belgeler/` klasöründeki örnekleri silip kendi dosyalarınızı koyun. Alt klasörler de taranır.
2. Konuyu tanımlayın: `RAG_KONU="kasko poliçe şartları"`. Klasör başka yerdeyse `RAG_BELGE_KLASORU` ile yolunu verin.
3. Uygulama açıksa **Klasörü yeniden tara** düğmesine basın. Yalnızca yeni ve değişen dosyalar işlenir.

`belgeler/` Git'e dahildir. Gizli belgeleri repoya göndermek istemiyorsanız klasörü repo dışında tutun.

## Nasıl çalışır?

| Adım | Dosya | Görevi |
| --- | --- | --- |
| 1. Okuma | `rag/loaders.py` | Dosyayı metne çevirir, sayfa numarasını saklar |
| 2. Parçalama | `rag/chunking.py` | Metni yaklaşık 1000 karakterlik, örtüşen parçalara böler |
| 3. Vektöre çevirme | `rag/embedder.py` | Parçanın anlamını 384 sayıyla ifade eder (yerelde çalışır) |
| 4. Saklama ve arama | `rag/index.py` | Vektörleri Chroma'da tutar, soruya en yakın parçaları bulur |
| 5. Cevaplama | `rag/assistant.py` | Parçaları Claude'a verir, kaynaklı cevabı alır |
| Ekran | `app.py` | Streamlit sohbet arayüzü |

Ayarların tamamı `rag/config.py` içindedir ve ortam değişkeniyle değiştirilebilir.

## Bilinmesi gerekenler

- **Veri nereye gidiyor?** İndeksleme ve arama bilgisayarınızda yapılır. Her soruda soru, sohbetin son
  soru-cevapları ve bulunan parçalar Claude API'ye gönderilir. Claude Opus 5.6, verinin 30 gün saklanmasını
  gerektirir.
- **Yedek model:** Claude'un güvenlik filtresi bir isteği reddederse istek otomatik olarak yedek bir modelle
  denenir (`rag/assistant.py`, `fallbacks`).
- **Taranmış PDF'ler** metin içermez; önce OCR'dan geçirilmelidir. Uygulama bunları yan menüde uyarı olarak gösterir.
- **Toplama ve sayma soruları** ("toplam kaç kayıt var?") RAG'e uygun değildir, çünkü Claude tablonun yalnızca
  bulunan parçalarını görür.
- **Arama modeli inmiyorsa** `huggingface.co` ve `*.hf.co` adreslerine izin verin; kurumsal ağlarda
  `HF_HUB_DISABLE_XET=1` tanımlamak da gerekebilir.

## Kullanıcılara açma

Uygulamada giriş ekranı yoktur ve bu yüzden yalnızca `localhost` üzerinden açılır. Ağdaki kullanıcılara
açmadan önce önüne kimlik doğrulama yapan bir katman koyun (Streamlit'in `st.login` özelliği veya kurumsal
bir ters vekil sunucu), ardından `.streamlit/config.toml` içindeki `address` satırını değiştirin.

## Testler

```bash
pip install -r requirements-dev.txt
pytest
```

Testler model indirmez ve API çağırmaz.
