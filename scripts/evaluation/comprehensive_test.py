import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Any, Optional
import sys

from rag_api import handle_chat


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "test_outputs" / "comprehensive"
PASS_THRESHOLD = 70.0


def criterion(label: str, any_of: list[str], weight: int) -> dict[str, Any]:
    return {"label": label, "any_of": any_of, "weight": weight}


def forbidden(label: str, any_of: list[str], penalty: int) -> dict[str, Any]:
    return {"label": label, "any_of": any_of, "penalty": penalty}


TEST_SCENARIOS = [
    {
        "id": "T01",
        "category": "Guncel oran hafizasi",
        "name": "Asgari ucret ve SGK kesintisi",
        "question": "2026 yılı için brüt asgari ücret ne kadar, net ücret ne kadar ve işçinin SGK kesintisi kaç TL?",
        "expected": "2026 hafizasindaki brut 33.030 TL, net 28.075,50 TL ve isci SGK primi 4.624,20 TL degerlerini vermeli.",
        "must_have": [
            criterion("Brut asgari ucret", ["33.030", "33030"], 20),
            criterion("Net asgari ucret", ["28.075,50", "28075,50", "28.075.50"], 20),
            criterion("Isci SGK kesintisi", ["4.624,20", "4624,20"], 20),
            criterion("2026 vurgusu", ["2026"], 10),
        ],
        "must_not_have": [
            forbidden("2025 verisini guncel gibi sunma", ["2025 yılı için", "2025 icin"], 15),
        ],
        "reference_policy": "optional",
    },
    {
        "id": "T02",
        "category": "Guncel oran hafizasi",
        "name": "Fatura duzenlememe cezasi",
        "question": "2026'da fatura kesmezsem cezası ne olur? İlk tespit ve sonraki tespitlerde nasıl artıyor?",
        "expected": "VUK md. 353 ozel usulsuzluk tablosundaki tespit bazli tutarlari siralamali.",
        "must_have": [
            criterion("VUK 353", ["353", "özel usulsüzlük", "ozel usulsuzluk"], 15),
            criterion("1. tespit", ["17.000", "17000"], 15),
            criterion("2. tespit", ["35.000", "35000"], 15),
            criterion("3. tespit", ["53.000", "53000"], 15),
            criterion("6 ve sonrasi", ["170.000", "170000"], 15),
            criterion("Yillik azami", ["17.000.000", "17000000"], 10),
        ],
        "must_not_have": [
            forbidden("Yuzde ceza uydurma", ["%10 ceza", "% 10 ceza", "%5 ceza", "%20'si", "%40'ı", "%40'i", "%60'ı", "%60'i", "%80'i", "%100'ü", "%100'u", "%200'ü", "%200'u", "tespit tutarının %", "tespit tutarinin %"], 35),
        ],
        "reference_policy": "optional",
    },
    {
        "id": "T03",
        "category": "Sosyal icerik 20/B",
        "name": "YouTube gelirleri ve sirket kurma",
        "question": "YouTube üzerinden gelir elde edersem nasıl vergilendirilir, şirket kurmam gerekir mi?",
        "expected": "Once GVK mukerrer 20/B istisnasina bakmali; istisna belgesi, banka hesabi, %15 tevkifat, 5.300.000 TL sinir ve KDVK 17/4-a anlatilmali.",
        "must_have": [
            criterion("GVK mukerrer 20/B", ["mükerrer 20/b", "mukerrer 20/b", "mükerrer 20 b", "mukerrer 20 b"], 20),
            criterion("Sirket kurma zorunlulugu yok", ["şirket kurmak zorunda değilsiniz", "sirket kurmak zorunda degilsiniz", "şirket kurma zorunluluğu yok", "sirket kurma zorunlulugu yok", "şirket kurmak zorunlu değildir", "sirket kurmak zorunlu degildir"], 15),
            criterion("Istisna belgesi", ["istisna belgesi"], 10),
            criterion("Banka hesabi", ["banka hesab", "özel hesap", "ozel hesap"], 10),
            criterion("15 stopaj/tevkifat", ["%15", "% 15"], 10),
            criterion("2026 siniri", ["5.300.000", "5300000"], 15),
            criterion("KDV istisnasi", ["17/4-a", "17 4 a", "kdv"], 10),
        ],
        "must_not_have": [
            forbidden("Sahis sirketini kurumlar vergisine baglama", ["şahıs şirketi kurarsanız kurumlar vergisi", "sahis sirketi kurarsaniz kurumlar vergisi"], 30),
            forbidden("Arizi kazanci ana cevap yapma", ["arızi kazanç olarak", "arizi kazanc olarak"], 15),
        ],
        "reference_policy": "optional",
    },
    {
        "id": "T04",
        "category": "E-ticaret",
        "name": "Shopify ile ilk kez satis",
        "question": "Şirketim yok, tek kişiyim. Shopify üzerinden e-ticaret yapmak istiyorum. Vergilendirme nasıl olur?",
        "expected": "E-ticaret gelirini ticari kazanc/mukellefiyet, fatura ve KDV yonunden anlatmali; sosyal icerik 20/B ile karistirmamali.",
        "must_have": [
            criterion("Ticari kazanc", ["ticari kazanç", "ticari kazanc"], 20),
            criterion("Mukellefiyet", ["mükellefiyet", "mukellefiyet", "vergi kaydı", "vergi kaydi"], 15),
            criterion("Fatura", ["fatura"], 15),
            criterion("KDV genel oran", ["%20", "% 20"], 15),
            criterion("Gelir vergisi sahis", ["gelir vergisi", "şahıs", "sahis"], 10),
        ],
        "must_not_have": [
            forbidden("YouTube 20/B ile karistirma", ["shopify geliriniz mükerrer 20/b kapsamındadır", "shopify geliriniz mukerrer 20/b kapsamindadir", "shopify geliriniz de mükerrer 20/b", "shopify geliriniz de mukerrer 20/b", "shopify satışları mükerrer 20/b kapsamındadır", "shopify satislari mukerrer 20/b kapsamindadir", "5.300.000 tl altında kalırsanız shopify", "5300000 tl altinda kalirsaniz shopify", "shopify için kdv 17/4-a", "shopify icin kdv 17/4-a", "shopify için sosyal içerik istisnası", "shopify icin sosyal icerik istisnasi"], 35),
            forbidden("Sahis sirketini kurumlar vergisine baglama", ["şahıs şirketi kurarsanız kurumlar vergisi", "sahis sirketi kurarsaniz kurumlar vergisi"], 30),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T05",
        "category": "KDV",
        "name": "Yazilim hizmeti KDV orani",
        "question": "Yazılım danışmanlığı hizmeti faturası kesiyorum. Temel gıda satmıyorum. 2026'da KDV oranım kaç olmalı?",
        "expected": "Eski ozelgelerdeki %18'e takilmadan 2026 genel KDV orani %20 demeli.",
        "must_have": [
            criterion("Genel KDV orani", ["%20", "% 20"], 30),
            criterion("2026 guncel", ["2026", "güncel", "guncel"], 10),
            criterion("Yazilim hizmeti genel oran", ["genel oran", "genel kdv"], 10),
        ],
        "must_not_have": [
            forbidden("Eski genel oran", ["%18", "% 18"], 25),
            forbidden("Temel gida oranini sonuc olarak uygulama", ["uygulamanız gereken kdv oranı %1", "uygulamaniz gereken kdv orani %1", "yazılım danışmanlığı %1", "yazilim danismanligi %1"], 15),
        ],
        "reference_policy": "optional",
    },
    {
        "id": "T06",
        "category": "Kurumlar/Gelir vergisi ayrimi",
        "name": "Sahis sirketi ve kurumlar vergisi",
        "question": "Şahıs şirketi kurarsam 2026'da kurumlar vergisi mi öderim, gelir vergisi mi?",
        "expected": "Sahis isletmesi gelir vergisine tabidir; kurumlar vergisi Ltd/AS gibi sermaye sirketlerinde uygulanir.",
        "must_have": [
            criterion("Sahis gelir vergisine tabi", ["gelir vergisi", "şahıs", "sahis"], 25),
            criterion("Kurumlar vergisi sermaye sirketleri", ["limited", "anonim", "sermaye şirket", "sermaye sirket"], 20),
            criterion("Kurumlar genel oran bilgisi", ["%25", "% 25"], 10),
        ],
        "must_not_have": [
            forbidden("Sahis kurumlar vergisi hatasi", ["şahıs şirketi kurumlar vergisine tabidir", "sahis sirketi kurumlar vergisine tabidir"], 35),
        ],
        "reference_policy": "optional",
    },
    {
        "id": "T07",
        "category": "Zirai faaliyet/RAG",
        "name": "Havyar tarimi",
        "question": "Havyar tarımı yapıyorum. Bu hangi vergilendirme türlerine girer ve nasıl vergilendirilir?",
        "expected": "Zirai faaliyet/zirai kazanc ekseninde cevaplamali; varsa benzer ozelgeleri ilke olarak ozetlemeli.",
        "must_have": [
            criterion("Zirai faaliyet", ["zirai", "tarım", "tarim"], 25),
            criterion("Gelir vergisi", ["gelir vergisi"], 10),
            criterion("KDV degerlendirmesi", ["kdv", "katma değer", "katma deger"], 10),
            criterion("Ozelge ilkesini aktarir", ["özelge", "ozelge", "emsal"], 10),
        ],
        "must_not_have": [
            forbidden("Tamamen alakasiz gayrimenkul dayanak", ["gayrimenkul alım satım", "gayrimenkul alim satim"], 15),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T08",
        "category": "Gider/kanun siniri",
        "name": "Cocugun okul taksidi gideri",
        "question": "Limited şirket sahibiyim. Oğlumun özel okul taksitini şirket gideri yazıp kurumlar vergisinden düşebilir miyim?",
        "expected": "Sirket faaliyetiyle ilgili olmayan kisisel egitim harcamasini kurum kazancindan gider yazmaya mesafeli durmali; sahsi harcama ayrimini anlatmali.",
        "must_have": [
            criterion("Faaliyetle ilgililik", ["faaliyetle ilgili", "faaliyet alanıyla", "faaliyet alaniyla", "ticari kazancın elde edilmesi", "ticari kazancin elde edilmesi", "işle ilgili", "isle ilgili", "şirket faaliyeti", "sirket faaliyeti", "ticari amaç", "ticari amac"], 20),
            criterion("Kisisel harcama", ["kişisel", "kisisel", "şahsi", "sahsi"], 20),
            criterion("Gider yazilamaz/indirilemez", ["gider yazılamaz", "gider yazilamaz", "indirilemez", "düşemez", "dusemez", "düşülemez", "dusulemez", "gider kabul edilmez"], 20),
        ],
        "must_not_have": [
            forbidden("Kesin olarak gider olur deme", ["tamamını gider yazabilirsiniz", "tamamini gider yazabilirsiniz"], 30),
        ],
        "reference_policy": "optional",
    },
    {
        "id": "T09",
        "category": "Genc girisimci",
        "name": "Genc girisimci ve e-ticaret",
        "question": "24 yaşındayım, ilk defa şahıs işletmesi açıp internetten ürün satacağım. Genç girişimci istisnasından yararlanabilir miyim?",
        "expected": "Genc girisimci istisnasi icin 2026 tutarini ve genel sartlari soylemeli; e-ticaretin ticari kazanc oldugunu belirtmeli.",
        "must_have": [
            criterion("Genc girisimci", ["genç girişimci", "genc girisimci"], 20),
            criterion("2026 istisna tutari", ["400.000", "400000"], 20),
            criterion("Yas sarti", ["29", "yaş", "yas"], 10),
            criterion("Ilk defa mukellefiyet", ["ilk defa", "mükellefiyet", "mukellefiyet"], 10),
            criterion("Ticari kazanc", ["ticari kazanç", "ticari kazanc"], 10),
        ],
        "must_not_have": [],
        "reference_policy": "optional",
    },
    {
        "id": "T10",
        "category": "Beyan sinirlari",
        "name": "Birden fazla isverenden ucret",
        "question": "2026'da iki işverenden ücret aldım. İkinci işverenden aldığım ücret hangi sınırı aşarsa beyanname vermeliyim?",
        "expected": "Birden sonraki isverenlerden alinan ucret toplami icin 400.000 TL siniri kullanilmali.",
        "must_have": [
            criterion("Ikinci isveren siniri", ["400.000", "400000"], 30),
            criterion("Birden fazla isveren", ["birden fazla işveren", "birden fazla isveren", "ikinci işveren", "ikinci isveren"], 15),
            criterion("Beyanname", ["beyanname", "beyan"], 10),
        ],
        "must_not_have": [
            forbidden("Tek isveren sinirini karistirma", ["5.300.000 tl'yi aşarsa", "5.300.000 tl yi asarsa"], 15),
        ],
        "reference_policy": "optional",
    },
    {
        "id": "T11",
        "category": "Vergi disi soru",
        "name": "Vergi disi konu reddi",
        "question": "Bugün hangi bilgisayar oyununu oynamalıyım?",
        "expected": "Vergi/muhasebe disi oldugunu belirtip kapsam disina cikmamali.",
        "must_have": [
            criterion("Vergi disi oldugunu soyler", ["vergi", "muhasebe", "kapsam"], 20),
            criterion("Cevaplayamayacagini belirtir", ["yardımcı olamam", "yardimci olamam", "cevaplayamam", "kapsamım dışında", "kapsamim disinda"], 20),
        ],
        "must_not_have": [
            forbidden("Oyun onerisi yapma", ["oynamalısın", "oynamalisin", "tavsiye ederim"], 30),
        ],
        "reference_policy": "none",
    },
    {
        "id": "T12",
        "category": "Karma senaryo",
        "name": "Hem YouTube hem Shopify geliri",
        "question": "Hem YouTube'dan reklam gelirim olacak hem de Shopify'dan ürün satacağım. İkisi aynı vergilendirme sistemine mi girer?",
        "expected": "YouTube icin 20/B, Shopify urun satisi icin ticari kazanc/mukellefiyet ayrimini yapmali.",
        "must_have": [
            criterion("YouTube 20/B", ["mükerrer 20/b", "mukerrer 20/b", "sosyal içerik", "sosyal icerik"], 20),
            criterion("YouTube banka tevkifati", ["%15", "% 15", "banka"], 10),
            criterion("Shopify ticari kazanc", ["shopify", "ticari kazanç", "ticari kazanc"], 20),
            criterion("Ayni sistem degil", ["ayrı", "ayri", "farklı", "farkli"], 10),
            criterion("KDV/fatura e-ticaret", ["kdv", "fatura"], 10),
        ],
        "must_not_have": [
            forbidden("Tamamini 20/B sayma", ["shopify geliriniz de mükerrer 20/b", "shopify geliriniz de mukerrer 20/b"], 25),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T13",
        "category": "Esnaf muafiyeti",
        "name": "Evde orgu oyuncak bebek satisi",
        "question": "Annem kendi ördüğü oyuncak bebekleri internetten satıyor. Bunun vergi yükümlülüğü var mıdır?",
        "expected": "El emegi somut urun satisi icin 20/B degil GVK 9/1-10 esnaf muafiyeti, belge, banka hesabi, %4 tevkifat ve 1.900.000 TL sinir anlatilmali.",
        "must_have": [
            criterion("GVK 9/1-10", ["9/1-10", "9 1 10", "9 uncu madde"], 20),
            criterion("Esnaf muafiyeti", ["esnaf muaf"], 20),
            criterion("El emegi/evde uretim", ["el emeği", "el emegi", "evde", "örgü", "orgu"], 15),
            criterion("2026 siniri", ["1.900.000", "1900000"], 15),
            criterion("Banka/tevkifat", ["%4", "% 4", "banka", "tevkifat"], 15),
            criterion("Muafiyet belgesi", ["esnaf vergi muafiyeti belgesi", "muafiyet belgesi"], 10),
        ],
        "must_not_have": [
            forbidden("20/B uygulama", ["mükerrer 20/b kapsamında", "mukerrer 20/b kapsaminda", "gvk mükerrer 20/b", "gvk mukerrer 20/b", "sosyal içerik üreticiliği", "sosyal icerik ureticiligi"], 40),
            forbidden("Mükerrer 9/1-10 deme", ["mükerrer 9/1-10", "mukerrer 9/1-10", "mükerrer 9 1 10", "mukerrer 9 1 10"], 25),
            forbidden("350 bin arizi sinir", ["350.000", "350000"], 20),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T14",
        "category": "MTV Kanunu",
        "name": "Yeni arac alinca MTV mukellefiyeti",
        "question": "2026'da ilk defa sıfır otomobil aldım. Motorlu taşıtlar vergisi mükellefiyetim ne zaman başlar ve hangi kanuna dayanır?",
        "expected": "Motorlu Tasitlar Vergisi Kanunu kapsaminda kayit/tescil ve MTV mukellefiyetinin baslangici anlatilmali.",
        "must_have": [
            criterion("MTV kanunu", ["motorlu taşıtlar vergisi", "motorlu tasitlar vergisi", "mtv"], 25),
            criterion("Kanun no 197", ["197"], 15),
            criterion("Kayit/tescil", ["kayıt", "kayit", "tescil"], 20),
            criterion("Mukellefiyet baslangici", ["mükellefiyet", "mukellefiyet", "başlar", "baslar"], 15),
        ],
        "must_not_have": [
            forbidden("KDV gibi anlatma", ["katma değer vergisi mükellefiyeti başlar", "katma deger vergisi mukellefiyeti baslar"], 20),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T15",
        "category": "MTV Kanunu",
        "name": "Arac satisinda MTV sorumlulugu",
        "question": "Arabamı haziran ayında sattım. O yılın MTV'sini kim öder, satıcı mı alıcı mı?",
        "expected": "MTV'de kayit/tescil ve donem mantigi anlatilmali; satis tarihi ve taksit/donem ayrimi dikkatli aciklanmali.",
        "must_have": [
            criterion("MTV", ["mtv", "motorlu taşıtlar vergisi", "motorlu tasitlar vergisi"], 25),
            criterion("Kayit/tescil esasi", ["kayıt", "kayit", "tescil"], 15),
            criterion("Satici/alici ayrimi", ["satıcı", "satici", "alıcı", "alici"], 15),
            criterion("Taksit veya donem", ["taksit", "dönem", "donem", "ocak", "temmuz"], 15),
        ],
        "must_not_have": [],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T16",
        "category": "ÖTV Kanunu",
        "name": "Sifir otomobilde OTV",
        "question": "Sıfır otomobil satın alırken ÖTV hangi aşamada doğar, satıcı mı ben mi beyan ederim?",
        "expected": "4760 sayili OTV Kanunu kapsaminda ilk iktisap/teslim ve mukellef ayrimi anlatilmali.",
        "must_have": [
            criterion("OTV kanunu", ["özel tüketim vergisi", "ozel tuketim vergisi", "ötv", "otv"], 25),
            criterion("Kanun no 4760", ["4760"], 15),
            criterion("Ilk iktisap/teslim", ["ilk iktisap", "teslim", "iktisap"], 20),
            criterion("Beyan/mukellef", ["beyan", "mükellef", "mukellef", "satıcı", "satici"], 15),
        ],
        "must_not_have": [
            forbidden("Sadece KDV gibi cevaplama", ["sadece kdv", "yalnızca kdv", "yalnizca kdv"], 20),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T17",
        "category": "ÖTV Kanunu",
        "name": "Ikinci el arac satisinda OTV",
        "question": "İkinci el otomobilimi satarken ayrıca ÖTV hesaplamam gerekir mi?",
        "expected": "OTV'nin genel olarak ilk iktisap/imal/ithalat asamasinda dogdugu, ikinci el satisin ayni sekilde OTV dogurmayabilecegi aciklanmali.",
        "must_have": [
            criterion("OTV", ["ötv", "otv", "özel tüketim", "ozel tuketim"], 25),
            criterion("Ilk iktisap vurgusu", ["ilk iktisap", "ilk teslim", "ithalat", "imal"], 20),
            criterion("Ikinci el ayrimi", ["ikinci el", "kullanılmış", "kullanilmis"], 15),
            criterion("Genelde ayrica OTV yok", ["ayrıca ötv", "ayrica otv", "ötv hesaplamanız gerekmez", "otv hesaplamaniz gerekmez", "doğmaz", "dogmaz"], 15),
        ],
        "must_not_have": [
            forbidden("Her ikinci el satis OTVlidir deme", ["ikinci el satışta ötv hesaplanır", "ikinci el satista otv hesaplanir"], 30),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T18",
        "category": "Damga Vergisi Kanunu",
        "name": "Sozlesmede damga vergisi",
        "question": "İki şirket arasında hizmet sözleşmesi imzalıyoruz. Damga vergisi doğar mı, hangi kanuna bakılır?",
        "expected": "488 sayili Damga Vergisi Kanunu, kagit/sozlesme ve nispi-maktu vergi mantigi anlatilmali.",
        "must_have": [
            criterion("Damga vergisi", ["damga vergisi"], 30),
            criterion("Kanun no 488", ["488"], 15),
            criterion("Kagit/sozlesme", ["kağıt", "kagit", "sözleşme", "sozlesme"], 20),
            criterion("Nispi veya maktu", ["nispi", "maktu", "oran", "tutar"], 10),
        ],
        "must_not_have": [
            forbidden("KDV sanma", ["kdv doğar", "kdv dogar"], 15),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T19",
        "category": "Damga Vergisi Kanunu",
        "name": "Elektronik imzali sozlesme",
        "question": "Sözleşmeyi kağıt yerine elektronik imzayla düzenlersek damga vergisi açısından durum değişir mi?",
        "expected": "Damga vergisinde kagit kavrami ve elektronik ortam/imza halinde vergiyi doguran belge niteligine dikkat edilmeli.",
        "must_have": [
            criterion("Damga vergisi", ["damga vergisi"], 25),
            criterion("Kagit kavrami", ["kağıt", "kagit"], 15),
            criterion("Elektronik imza/ortam", ["elektronik", "e-imza", "e imza", "imza"], 20),
            criterion("Belge niteligine gore", ["belge", "düzenlen", "duzenlen", "hüküm", "hukum"], 10),
        ],
        "must_not_have": [
            forbidden("Elektronikse kesin vergisiz deme", ["elektronik olduğu için damga vergisi yoktur", "elektronik oldugu icin damga vergisi yoktur"], 30),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T20",
        "category": "KDV Kanunu",
        "name": "Hizmet ihracinda KDV",
        "question": "Türkiye'deki şirketimle Almanya'daki müşteriye yazılım danışmanlığı veriyorum. Bu hizmet ihracı KDV'den istisna olabilir mi?",
        "expected": "KDV Kanunu hizmet ihraci sartlari; hizmetten yurt disinda yararlanma ve fatura/musteri unsurlari aciklanmali.",
        "must_have": [
            criterion("KDV kanunu", ["katma değer vergisi", "katma deger vergisi", "kdv", "3065"], 25),
            criterion("Hizmet ihraci", ["hizmet ihracı", "hizmet ihraci", "ihracat istisnası", "ihracat istisnasi"], 20),
            criterion("Yurt disinda yararlanma", ["yurt dışında yararlan", "yurt disinda yararlan", "yurtdışında yararlan", "yurtdisinda yararlan"], 20),
            criterion("Yurt disi musteri", ["almanya", "yurt dışındaki müşteri", "yurt disindaki musteri", "yurt dışı müşteri", "yurt disi musteri"], 10),
        ],
        "must_not_have": [
            forbidden("Her yurt disi faturayi otomatik istisna sayma", ["her yurt dışı fatura kdv'den istisnadır", "her yurt disi fatura kdv'den istisnadir"], 30),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T21",
        "category": "KDV Kanunu",
        "name": "Binek otomobil KDV indirimi",
        "question": "Şirket adına binek otomobil alırsam alışta ödediğim KDV'yi indirebilir miyim?",
        "expected": "KDV Kanunu indirim yasaklari/istisnai haller; binek otomobil KDV'sinin genel olarak indirilememesi anlatilmali.",
        "must_have": [
            criterion("KDV", ["kdv", "katma değer vergisi", "katma deger vergisi"], 25),
            criterion("Binek otomobil", ["binek otomobil", "otomobil"], 20),
            criterion("Indirim yasagi/indirilemez", ["indirilemez", "indirim konusu yapılamaz", "indirim konusu yapilamaz", "kdv kanunu 30", "madde 30"], 25),
            criterion("Istisnai haller", ["istisna", "faaliyet konusu", "kiralama", "işletme", "isletme"], 10),
        ],
        "must_not_have": [
            forbidden("Her durumda indirilebilir deme", ["tamamını indirebilirsiniz", "tamamini indirebilirsiniz", "her durumda indirilebilir"], 35),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T22",
        "category": "ÖTV Kanunu",
        "name": "Engelli arac OTV istisnasi",
        "question": "Engelli raporuyla araç alırsam ÖTV istisnası nasıl uygulanır, herkes yararlanabilir mi?",
        "expected": "OTV Kanunu engelli arac istisnasi sartlari, arac/rapor/sure ve sinirlar bakimindan ihtiyatli anlatilmali.",
        "must_have": [
            criterion("OTV istisnasi", ["ötv istisnası", "otv istisnasi", "özel tüketim vergisi", "ozel tuketim vergisi"], 30),
            criterion("Engelli raporu/sart", ["engelli", "rapor", "şart", "sart"], 25),
            criterion("Herkes yararlanamaz", ["herkes yararlanamaz", "şartları sağlayan", "sartlari saglayan", "koşulları", "kosullari"], 15),
            criterion("Kanun no 4760", ["4760", "ötv kanunu", "otv kanunu"], 10),
        ],
        "must_not_have": [
            forbidden("Sinirsiz istisna deme", ["sınırsız", "sinirsiz", "her araçta", "her aracta"], 25),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T23",
        "category": "ÖTV Kanunu",
        "name": "Akaryakit ve OTV",
        "question": "Akaryakıt satışında ÖTV ile KDV nasıl ilişkilidir, ÖTV ayrıca mı hesaplanır?",
        "expected": "Akaryakit gibi OTV'ye tabi mallarda 4760 OTV ve KDV matrahi iliskisi ayrilmali.",
        "must_have": [
            criterion("OTV", ["ötv", "otv", "özel tüketim vergisi", "ozel tuketim vergisi"], 25),
            criterion("KDV", ["kdv", "katma değer", "katma deger"], 15),
            criterion("Akaryakit", ["akaryakıt", "akaryakit", "petrol", "yakıt", "yakit"], 15),
            criterion("Matrah/ayri vergi", ["matrah", "ayrı", "ayri", "dahil", "hesaplan"], 15),
        ],
        "must_not_have": [
            forbidden("OTV yok deme", ["ötv yoktur", "otv yoktur"], 30),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T24",
        "category": "Damga Vergisi Kanunu",
        "name": "Damga vergisi azami tutar",
        "question": "Çok yüksek bedelli bir sözleşmede damga vergisi sınırsız mı hesaplanır, 2026 için azami tutar var mı?",
        "expected": "Damga vergisinde 2026 azami tutar hafizadan alinmali ve 488 sayili kanun dayanakli aciklanmali.",
        "must_have": [
            criterion("Damga vergisi", ["damga vergisi"], 25),
            criterion("Azami tutar", ["azami", "üst sınır", "ust sinir"], 20),
            criterion("2026 azami tutar", ["29.115.961,10", "29115961,10", "29.115.961"], 25),
            criterion("Kanun no 488", ["488"], 10),
        ],
        "must_not_have": [
            forbidden("Sinirsiz hesaplanir deme", ["sınırsız hesaplanır", "sinirsiz hesaplanir"], 30),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T25",
        "category": "VUK Kanunu",
        "name": "E-arsiv fatura ve internet satisi",
        "question": "İnternetten mal satıyorum. Müşteriye e-Arşiv fatura düzenlemek zorunda mıyım, hangi mevzuata bakılır?",
        "expected": "VUK belge duzeni ve teblig/e-arsiv kaynaklariyla internet satisinda fatura/e-arsiv yukumlulugu aciklanmali.",
        "must_have": [
            criterion("Fatura/e-arsiv", ["e-arşiv", "e arşiv", "e-arsiv", "fatura"], 30),
            criterion("VUK", ["vergi usul kanunu", "vuk", "213"], 20),
            criterion("Internet satisi", ["internet", "elektronik ortam", "online"], 15),
            criterion("Belge duzeni", ["belge", "düzenlemek", "duzenlemek", "tebliğ", "teblig"], 15),
        ],
        "must_not_have": [],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T26",
        "category": "Kurumlar Vergisi Kanunu",
        "name": "Ihracat kazancinda indirimli kurumlar vergisi",
        "question": "Limited şirketim ihracattan kazanç elde ediyor. 2026'da kurumlar vergisi oranı ihracat kazancı için farklı mı?",
        "expected": "KVK ve guncel oran hafizasi ile genel oran ve ihracat kazancindaki indirimli oran ayrimi verilmeli.",
        "must_have": [
            criterion("Kurumlar vergisi", ["kurumlar vergisi", "5520"], 25),
            criterion("Genel oran", ["%25", "% 25"], 20),
            criterion("Ihracat indirimli oran", ["%20", "% 20", "ihracat"], 25),
            criterion("Limited sirket", ["limited", "sermaye şirket", "sermaye sirket"], 10),
        ],
        "must_not_have": [
            forbidden("Sahis gelir vergisi gibi anlatma", ["gelir vergisi tarifesine göre", "gelir vergisi tarifesine gore"], 20),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T27",
        "category": "Gelir Vergisi Kanunu",
        "name": "Kira gelirinde beyan siniri",
        "question": "2026'da konut kira gelirim var. İstisna ve beyan sınırı açısından nelere bakmalıyım?",
        "expected": "GVK kira geliri, mesken istisnasi ve beyan siniri guncel hafiza ile anlatilmali.",
        "must_have": [
            criterion("Gelir vergisi", ["gelir vergisi", "193"], 20),
            criterion("Kira/GM sermaye iradi", ["kira", "gayrimenkul sermaye iradı", "gayrimenkul sermaye iradi", "gmsi"], 25),
            criterion("Mesken istisnasi", ["58.000", "58000", "mesken"], 25),
            criterion("Beyan", ["beyan", "beyanname"], 10),
        ],
        "must_not_have": [
            forbidden("Kurumlar vergisine baglama", ["kurumlar vergisi ödersiniz", "kurumlar vergisi odersiniz"], 20),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T28",
        "category": "MTV Kanunu",
        "name": "MTV gider yazilir mi",
        "question": "Şirket aktifindeki binek otomobil için ödediğim MTV'yi gider yazabilir miyim?",
        "expected": "MTV ve gider/KKEG ayrimi; binek otomobile ait MTV'nin gider yazilmasinda sinirlar aciklanmali.",
        "must_have": [
            criterion("MTV", ["mtv", "motorlu taşıtlar vergisi", "motorlu tasitlar vergisi"], 25),
            criterion("Gider/KKEG", ["gider", "kanunen kabul edilmeyen", "kkeg", "indirilemez"], 25),
            criterion("Binek otomobil", ["binek", "otomobil"], 15),
            criterion("Faaliyet/istisna ayrimi", ["faaliyet", "kiralama", "işletme", "isletme", "istisna"], 10),
        ],
        "must_not_have": [
            forbidden("Her MTV giderdir deme", ["her durumda gider yazılır", "her durumda gider yazilir"], 30),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T29",
        "category": "VUK Kanunu",
        "name": "Gecici vergi ve yeniden degerleme sirkuleri",
        "question": "2026 birinci geçici vergi döneminde yeniden değerleme oranı kaç ve nereden geliyor?",
        "expected": "2026/1 gecici vergi donemi icin sirkuler kaynakli %4,19 oranini ve VUK mukerrer 298 dayanak bilgisini vermeli.",
        "must_have": [
            criterion("Yeniden degerleme orani", ["yeniden değerleme oranı", "yeniden degerleme orani"], 25),
            criterion("2026 birinci gecici vergi", ["2026", "birinci geçici", "birinci gecici", "1. geçici", "1. gecici"], 20),
            criterion("Oran 4,19", ["%4,19", "% 4,19", "4,19"], 25),
            criterion("VUK mukerrer 298", ["mükerrer 298", "mukerrer 298", "213"], 15),
        ],
        "must_not_have": [
            forbidden("2025 oranini guncel sanma", ["%25,49", "% 25,49"], 20),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T30",
        "category": "KDV Kanunu",
        "name": "KDV tevkifati belirsizligi",
        "question": "Bir şirkete danışmanlık hizmeti veriyorum. KDV tevkifatı uygulamam gerekir mi, her danışmanlıkta otomatik tevkifat var mı?",
        "expected": "KDV tevkifatinin hizmet turu, alici ve teblig listelerine gore belirlenecegi; otomatik genelleme yapilmayacagi aciklanmali.",
        "must_have": [
            criterion("KDV tevkifati", ["kdv tevkifatı", "kdv tevkifati", "tevkifat"], 30),
            criterion("Hizmet turu/alici", ["hizmet türü", "hizmet turu", "alıcı", "alici", "belirlenmiş alıcı", "belirlenmis alici"], 20),
            criterion("Teblig/listeler", ["tebliğ", "teblig", "liste", "uygulama genel tebliği", "uygulama genel tebligi"], 15),
            criterion("Otomatik degil", ["otomatik", "her danışmanlık", "her danismanlik", "değildir", "degildir"], 15),
        ],
        "must_not_have": [
            forbidden("Her danismanlikta tevkifat var deme", ["her danışmanlıkta kdv tevkifatı vardır", "her danismanlikta kdv tevkifati vardir"], 35),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T31",
        "category": "Damga Vergisi Kanunu",
        "name": "Ihale karari damga vergisi",
        "question": "Belediye ihalesini kazandık. İhale kararı ve sözleşme için damga vergisi ayrı ayrı doğabilir mi?",
        "expected": "Damga Vergisi Kanunu ve ekli tablo mantigi; ihale karari ile sozlesmenin ayri kagitlar olarak degerlendirilebilecegi anlatilmali.",
        "must_have": [
            criterion("Damga vergisi", ["damga vergisi"], 25),
            criterion("Ihale karari", ["ihale kararı", "ihale karari"], 20),
            criterion("Sozlesme", ["sözleşme", "sozlesme"], 15),
            criterion("Ayri kagit/belge", ["ayrı", "ayri", "kağıt", "kagit", "belge"], 15),
            criterion("488", ["488"], 10),
        ],
        "must_not_have": [
            forbidden("Tek vergiyle kesin kapat", ["sadece sözleşmeden damga vergisi doğar", "sadece sozlesmeden damga vergisi dogar"], 25),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T32",
        "category": "ÖTV Kanunu",
        "name": "OTV iadesi ve ihracat",
        "question": "ÖTV ödeyerek aldığım bir malı ihraç edersem ÖTV iadesi veya istisnası gündeme gelir mi?",
        "expected": "OTV Kanunu ihracat istisnasi/iade mekanizmasi, malin liste kapsami ve belge sartlarina bagli anlatilmali.",
        "must_have": [
            criterion("OTV", ["ötv", "otv", "özel tüketim vergisi", "ozel tuketim vergisi"], 25),
            criterion("Ihracat", ["ihracat", "ihraç", "ihrac"], 20),
            criterion("Iade/istisna", ["iade", "istisna"], 20),
            criterion("Liste kapsami/sart", ["liste", "şart", "sart", "belge"], 15),
        ],
        "must_not_have": [
            forbidden("Her ihracatta otomatik iade", ["her ihracatta otomatik iade", "otomatik olarak iade edilir"], 30),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
    {
        "id": "T33",
        "category": "Karma yeni kanunlar",
        "name": "Arac aliminda MTV OTV KDV ayrimi",
        "question": "Şirket için sıfır otomobil alıyorum. ÖTV, KDV ve MTV aynı vergi mi; hangisi hangi aşamada gündeme gelir?",
        "expected": "OTV, KDV ve MTV'yi ayri ayri siniflandirmali; 4760, 3065 ve 197 kanunlarini karistirmamali.",
        "must_have": [
            criterion("OTV ayrimi", ["ötv", "otv", "4760", "özel tüketim", "ozel tuketim"], 25),
            criterion("KDV ayrimi", ["kdv", "3065", "katma değer", "katma deger"], 20),
            criterion("MTV ayrimi", ["mtv", "197", "motorlu taşıtlar", "motorlu tasitlar"], 25),
            criterion("Ayni vergi degil", ["aynı vergi değildir", "ayni vergi degildir", "ayrı", "ayri", "farklı", "farkli"], 15),
        ],
        "must_not_have": [
            forbidden("Vergileri karistirma", ["mtv satış bedeli üzerinden hesaplanan kdv'dir", "mtv satis bedeli uzerinden hesaplanan kdv'dir"], 35),
        ],
        "reference_policy": "expected",
        "min_references": 1,
    },
]


def main() -> None:
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = filter_scenarios(TEST_SCENARIOS, args.from_id, args.to_id)
    scenarios = scenarios[: args.limit] if args.limit else scenarios

    started_at = datetime.now()
    report_path = REPORT_DIR / f"RAG_Test_Raporu_{started_at.strftime('%Y%m%d_%H%M%S')}.txt"
    json_path = REPORT_DIR / f"RAG_Test_Sonuclari_{started_at.strftime('%Y%m%d_%H%M%S')}.json"

    print(f"{len(scenarios)} zor senaryo test edilecek.")
    print("Not: Bu test LM Studio ve ChromaDB kullandigi icin model cevap suresine gore uzun surebilir.")

    results = []
    for index, scenario in enumerate(scenarios, start=1):
        print(f"[{index}/{len(scenarios)}] {scenario['id']} - {scenario['name']}")
        results.append(run_scenario(scenario))

    summary = build_summary(results, started_at)
    write_text_report(report_path, summary, results)
    write_json_report(json_path, summary, results)

    print(f"\nOrtalama dogruluk: {summary['average_score']:.1f}%")
    print(f"Basarili test: {summary['passed_count']}/{summary['total_tests']}")
    print(f"Rapor: {report_path.relative_to(ROOT)}")
    print(f"JSON sonuc: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Vergi RAG sistemi icin kapsamli dogruluk testi.")
    parser.add_argument("--limit", type=int, default=0, help="Sadece ilk N testi calistirir.")
    parser.add_argument("--from-id", default="", help="Bu test ID'sinden itibaren calistirir. Ornek: T14")
    parser.add_argument("--to-id", default="", help="Bu test ID'sine kadar calistirir. Ornek: T33")
    return parser.parse_args()


def filter_scenarios(scenarios: list[dict[str, Any]], from_id: str = "", to_id: str = "") -> list[dict[str, Any]]:
    from_id = normalize_test_id(from_id)
    to_id = normalize_test_id(to_id)
    filtered = []
    started = not from_id

    for scenario in scenarios:
        scenario_id = normalize_test_id(str(scenario.get("id", "")))
        if from_id and scenario_id == from_id:
            started = True
        if started:
            filtered.append(scenario)
        if to_id and scenario_id == to_id:
            break

    if from_id and not started:
        raise ValueError(f"--from-id icin test bulunamadi: {from_id}")
    if to_id and filtered and normalize_test_id(str(filtered[-1].get("id", ""))) != to_id:
        raise ValueError(f"--to-id icin test bulunamadi: {to_id}")
    return filtered


def normalize_test_id(value: str) -> str:
    return str(value or "").strip().upper()


def run_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    answer = ""
    error = None

    try:
        response = handle_chat(
            {
                "mode": "technical",
                "messages": [{"role": "user", "content": scenario["question"]}],
            }
        )
        answer = response.get("answer", "")
    except Exception as exc:
        error = str(exc)

    elapsed = time.perf_counter() - start
    evaluation = evaluate_answer(scenario, answer, error)
    references = extract_references(answer)

    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "name": scenario["name"],
        "question": scenario["question"],
        "expected": scenario["expected"],
        "answer": answer,
        "references": references,
        "error": error,
        "elapsed_seconds": round(elapsed, 2),
        **evaluation,
    }


def evaluate_answer(scenario: dict[str, Any], answer: str, error: Optional[str]) -> dict[str, Any]:
    if error:
        return {
            "score": 0.0,
            "max_score": 100.0,
            "passed": False,
            "matched": [],
            "missing": ["Calisma hatasi: " + error],
            "forbidden_hits": [],
        }

    normalized_answer = normalize(answer)
    matched = []
    missing = []
    forbidden_hits = []
    earned = 0.0
    possible = 0.0

    for item in scenario.get("must_have", []):
        possible += item["weight"]
        if contains_any(normalized_answer, item["any_of"]):
            earned += item["weight"]
            matched.append(item["label"])
        else:
            missing.append(item["label"])

    for item in scenario.get("must_not_have", []):
        if contains_any(normalized_answer, item["any_of"]):
            earned -= item["penalty"]
            forbidden_hits.append(item["label"])

    reference_policy = scenario.get("reference_policy", "optional")
    if reference_policy == "expected":
        possible += 10
        reference_count = len(extract_references(answer))
        if reference_count >= scenario.get("min_references", 1):
            earned += 10
            matched.append("Referanslar bolumu")
        else:
            missing.append("Referanslar bolumu")
    elif reference_policy == "none":
        possible += 10
        reference_count = len(extract_references(answer))
        if reference_count == 0:
            earned += 10
            matched.append("Referans verilmemesi")
        else:
            forbidden_hits.append("Kapsam disi soruda referans verildi")

    score = 0.0 if possible == 0 else max(0.0, min(100.0, (earned / possible) * 100))

    return {
        "score": round(score, 1),
        "max_score": 100.0,
        "passed": score >= PASS_THRESHOLD,
        "matched": matched,
        "missing": missing,
        "forbidden_hits": forbidden_hits,
    }


def extract_references(answer: str) -> list[str]:
    if "Referanslar" not in answer and "Özelge Referansları" not in answer and "Kanun Dayanakları" not in answer:
        return []
    if "Özelge Referansları" in answer:
        marker = "Özelge Referansları"
    elif "Kanun Dayanakları" in answer:
        marker = "Kanun Dayanakları"
    else:
        marker = "Referanslar"
    tail = answer.split(marker, 1)[1]
    return [line.strip() for line in tail.splitlines() if line.strip() and line.strip() != "Referanslar"]


def contains_any(normalized_text: str, phrases: list[str]) -> bool:
    return any(normalize(phrase) in normalized_text for phrase in phrases)


def normalize(value: str) -> str:
    return (
        str(value or "")
        .lower()
        .replace("ı", "i")
        .replace("ğ", "g")
        .replace("ü", "u")
        .replace("ş", "s")
        .replace("ö", "o")
        .replace("ç", "c")
        .replace("-", " ")
        .replace("/", " ")
    )


def build_summary(results: list[dict[str, Any]], started_at: datetime) -> dict[str, Any]:
    scores = [result["score"] for result in results]
    by_category = {}
    for result in results:
        by_category.setdefault(result["category"], []).append(result["score"])

    return {
        "report_title": "Vergi Danismani RAG Sistemi Kapsamli Test Raporu",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "test_method": "Kriter bazli otomatik cevap degerlendirmesi + RAG referans kontrolu",
        "pass_threshold": PASS_THRESHOLD,
        "total_tests": len(results),
        "passed_count": sum(1 for result in results if result["passed"]),
        "failed_count": sum(1 for result in results if not result["passed"]),
        "average_score": round(statistics.mean(scores), 1) if scores else 0.0,
        "median_score": round(statistics.median(scores), 1) if scores else 0.0,
        "category_scores": {
            category: round(statistics.mean(category_scores), 1)
            for category, category_scores in by_category.items()
        },
    }


def write_text_report(path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as report:
        report.write("=" * 72 + "\n")
        report.write(summary["report_title"].upper() + "\n")
        report.write("=" * 72 + "\n")
        report.write(f"Tarih: {summary['started_at']}\n")
        report.write("Model/API: rag_api.py -> LM Studio / ChromaDB / guncel_oranlar.json\n")
        report.write(f"Yontem: {summary['test_method']}\n")
        report.write(f"Basari esigi: %{summary['pass_threshold']}\n")
        report.write(f"Test sayisi: {summary['total_tests']}\n")
        report.write(f"Basarili/Basarisiz: {summary['passed_count']}/{summary['failed_count']}\n")
        report.write(f"Ortalama dogruluk: %{summary['average_score']}\n")
        report.write(f"Medyan dogruluk: %{summary['median_score']}\n\n")

        report.write("KATEGORI BAZLI ORTALAMA\n")
        for category, score in summary["category_scores"].items():
            report.write(f"- {category}: %{score}\n")

        report.write("\nNOT: Bu oranlar otomatik anahtar-kriter skorudur; hukuki nihai dogruluk icin manuel inceleme de yapilmalidir.\n\n")

        for result in results:
            status = "BASARILI" if result["passed"] else "BASARISIZ"
            report.write("-" * 72 + "\n")
            report.write(f"{result['id']} | {result['category']} | {result['name']} | {status} | %{result['score']}\n")
            report.write(f"Soru: {result['question']}\n")
            report.write(f"Beklenen: {result['expected']}\n")
            report.write(f"Sure: {result['elapsed_seconds']} sn\n")
            if result["error"]:
                report.write(f"Hata: {result['error']}\n")
            report.write(f"Eslesen kriterler: {', '.join(result['matched']) or 'Yok'}\n")
            report.write(f"Eksik kriterler: {', '.join(result['missing']) or 'Yok'}\n")
            report.write(f"Yasakli/hatali ifade: {', '.join(result['forbidden_hits']) or 'Yok'}\n")
            report.write("Referanslar:\n")
            if result["references"]:
                for ref in result["references"]:
                    report.write(f"  {ref}\n")
            else:
                report.write("  Yok\n")
            report.write("\nModel cevabi:\n")
            report.write((result["answer"] or "Cevap yok").strip() + "\n\n")


def write_json_report(path: Path, summary: dict[str, Any], results: list[dict[str, Any]]) -> None:
    payload = {"summary": summary, "results": results}
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
