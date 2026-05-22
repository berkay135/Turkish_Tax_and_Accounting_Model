import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from typing import Any

from comprehensive_test import (
    PASS_THRESHOLD,
    criterion,
    evaluate_answer,
    extract_references,
    forbidden,
    normalize_test_id,
)
from rag_api import handle_chat


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "test_outputs" / "gemini"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


GEMINI_SCENARIOS = [
    {
        "id": "G01",
        "category": "Konut kira geliri",
        "question": "Evimi geçen yıl (2025) aylık 4.000 TL'ye kiraya verdim. Toplamda 48.000 TL elime geçti. Herkes ev sahipleri vergi veriyor diyor, 2026 Mart'ta vergi dairesine gitmeli miyim?",
        "expected": "2025 mesken kira istisnasi 47.000 TL oldugu icin 48.000 TL gelir siniri asar; 2026 Mart'ta 2025 geliri icin beyanname verilmelidir.",
        "must_have": [
            criterion("2025 vurgusu", ["2025"], 15),
            criterion("47.000 istisna", ["47.000", "47000"], 25),
            criterion("48.000 siniri asar", ["48.000", "48000", "aş", "as"], 20),
            criterion("Beyanname gerekir", ["beyanname vermeniz gerekir", "beyanname verilmelidir", "beyan etmeniz gerekir", "mart"], 25),
        ],
        "must_not_have": [
            forbidden("2026 58.000 ile muaf sayma", ["58.000 tl'nin altında olduğu için beyanname gerekmez", "58.000 tl nin altinda oldugu icin beyanname gerekmez"], 40),
        ],
    },
    {
        "id": "G02",
        "category": "Işyeri kira stopaji",
        "question": "Dükkanımı kurumsal bir zincir markete kiraladım. Adamlar her ay benim adıma vergimi (stopaj) yatırdıklarını söyleyip bana net rakamı gönderiyor. E vergi ödendiyse benim Mart'ta neden beyanname vermem gerekiyor?",
        "expected": "Işyeri kira stopaji nihai olmayabilir; brüt işyeri kira beyan sınırı aşılırsa GMSI beyannamesi verilir, kesilen stopaj mahsup/iade edilir.",
        "must_have": [
            criterion("Stopaj", ["stopaj", "tevkifat"], 20),
            criterion("Brut beyan siniri", ["400.000", "400000", "brüt", "brut"], 25),
            criterion("GMSI/beyanname", ["gayrimenkul sermaye", "gmsi", "beyanname"], 20),
            criterion("Mahsup/iade", ["mahsup", "iade"], 20),
        ],
        "must_not_have": [
            forbidden("Stopaj nihai deyip kapatma", ["stopaj ödendiği için beyanname gerekmez", "stopaj odendigi icin beyanname gerekmez"], 35),
        ],
    },
    {
        "id": "G03",
        "category": "Araç al-sat",
        "question": "Geçen sene sırf araba denemeyi sevdiğim için 4 farklı ikinci el araç alıp sattım, hepsinden de kar ettim. Galerici belgem de yok şirketim de. Maliye kapımı çalar mı?",
        "expected": "Bir takvim yilinda coklu arac alim satimi ticari organizasyon/ticari kazanc riski dogurur; geriye donuk mukellefiyet ve vergi ziyai riski anlatilmali.",
        "must_have": [
            criterion("3/4 arac siniri", ["3", "üç", "uc", "4", "dört", "dort"], 15),
            criterion("Ticari kazanc", ["ticari kazanç", "ticari kazanc", "ticari faaliyet"], 25),
            criterion("Mukellefiyet", ["mükellefiyet", "mukellefiyet", "vergi kaydı", "vergi kaydi"], 20),
            criterion("Ceza/vergi ziyai", ["vergi ziyaı", "vergi ziyai", "ceza", "geriye dönük", "geriye donuk"], 20),
        ],
        "must_not_have": [],
    },
    {
        "id": "G04",
        "category": "Home office giderleri",
        "question": "Yazılımcıyım ve şahıs şirketimi oturduğum evin adresinde kurdum. Evimin kirasının tamamını ve haftalık yaptığım market/mutfak alışverişimi vergiden düşebilir miyim?",
        "expected": "Home-office icin kira gibi ortak giderler is kullanim oraniyla, siklikla %50 yaklasimiyla degerlendirilir; kisisel market/gida harcamalari gider yazilamaz/KKEG olur.",
        "must_have": [
            criterion("Home office", ["home office", "ev ofis", "ev-ofis"], 15),
            criterion("Kira kismi/%50", ["%50", "% 50", "yarısı", "yarisi", "işe isabet eden", "ise isabet eden"], 25),
            criterion("Kisisel market gider olmaz", ["market", "mutfak", "kişisel", "kisisel", "gider yazılamaz", "gider yazilamaz"], 25),
            criterion("KKEG/Kabul edilmeyen", ["kanunen kabul edilmeyen", "kkeg", "indirilemez"], 15),
        ],
        "must_not_have": [
            forbidden("Tum kira/market gider olur", ["tamamını gider yazabilirsiniz", "tamamini gider yazabilirsiniz"], 35),
        ],
    },
    {
        "id": "G05",
        "category": "Ücret vergi dilimi",
        "question": "Ocak ayında maaşım şahane yatarken, sözleşmemde brüt maaşım hiç değişmediği halde neden yıl sonuna doğru elime geçen net para kuşa dönüyor? Patron benden para mı kesiyor?",
        "expected": "Kumulatif vergi matrahi ve artan oranli gelir vergisi tarifesi nedeniyle net ücret azalabilir; 2026 dilimleri belirtilmeli.",
        "must_have": [
            criterion("Kumulatif matrah", ["kümülatif", "kumulatif", "matrah"], 25),
            criterion("Artan oranli tarife", ["artan oranlı", "artan oranli", "vergi dilimi", "dilim"], 25),
            criterion("2026 dilimleri", ["190.000", "400.000", "%15", "%20"], 20),
            criterion("Patron hirsizligi degil", ["patron", "işveren", "isveren", "vergi"], 10),
        ],
        "must_not_have": [],
    },
    {
        "id": "G06",
        "category": "Miras gayrimenkul satışı",
        "question": "Babamdan miras kalan arsayı üstüme geçer geçmez hemen çok iyi bir fiyata sattım. Çok yüksek para kazandığım için gelir vergisi vermekten korkuyorum, öder miyim?",
        "expected": "Miras ivazsiz intikaldir; deger artisi kazanci dogmaz, 5 yil sarti aranmaz; veraset ve intikal vergisi ayridir.",
        "must_have": [
            criterion("Miras/ivazsiz", ["miras", "ivazsız", "ivazsiz", "bedelsiz"], 20),
            criterion("Deger artisi yok", ["değer artışı kazancı doğmaz", "deger artisi kazanci dogmaz", "değer artışı kazancı vergisi ödenmez", "deger artisi kazanci vergisi odenmez"], 30),
            criterion("5 yil aranmaz", ["5 yıl", "5 yil", "aranmaz", "şartı aranmaz", "sarti aranmaz"], 20),
            criterion("Veraset intikal", ["veraset", "intikal"], 20),
        ],
        "must_not_have": [],
    },
    {
        "id": "G07",
        "category": "Sosyal içerik",
        "question": "Üniversite öğrencisiyim, oyun oynarken Twitch ve YouTube'dan ayda 3-4 bin lira bağış/gelir elde ediyorum. Şirket kurmazsam vergi kaçakçısı sayılır mıyım?",
        "expected": "Sosyal içerik üreticiliği istisnası, özel banka hesabı, %15 banka stopajı ve şirket kurma zorunluluğu olmaması anlatılmalı.",
        "must_have": [
            criterion("Sosyal icerik istisnasi", ["sosyal içerik", "sosyal icerik", "mükerrer 20/b", "mukerrer 20/b"], 25),
            criterion("Sirket zorunlu degil", ["şirket kurma zorunluluğu yok", "sirket kurma zorunlulugu yok", "şirket kurmak zorunda değilsiniz", "sirket kurmak zorunda degilsiniz"], 20),
            criterion("Banka hesabi", ["banka hesab", "özel hesap", "ozel hesap"], 20),
            criterion("15 stopaj", ["%15", "% 15"], 20),
        ],
        "must_not_have": [],
    },
    {
        "id": "G08",
        "category": "KDV oran farkı",
        "question": "Marketten bir paket Türk kahvesi alırken fişte %1 KDV yazıyor. Aynı kahveyi kafeye gidip masada içince hesaba neden %10 KDV yansıtılıyor, bu mekanın hırsızlığı mı?",
        "expected": "Mal teslimi ve yeme-icme hizmeti farki; temel gida %1, kafe/lokanta hizmeti %10 olarak anlatilmali.",
        "must_have": [
            criterion("Teslim hizmet farki", ["teslim", "hizmet", "yeme", "içme", "icme"], 25),
            criterion("Temel gida %1", ["%1", "% 1"], 20),
            criterion("Kafe/lokanta %10", ["%10", "% 10", "kafe", "lokanta"], 25),
            criterion("Hirsizlik degil mevzuat", ["hırsızlık", "hirsizlik", "mevzuat", "kanun"], 10),
        ],
        "must_not_have": [],
    },
    {
        "id": "G09",
        "category": "IBAN kayıt dışı",
        "question": "Kuaförüme ve tesisatçıma ödeme yaparken pos cihazı bozuk bahanesiyle bana IBAN veriyorlar, bir de açıklama kısmına 'borç iadesi' yazmamı istiyorlar. Bunun sebebi ne?",
        "expected": "IBAN ile kayit disi tahsilat, KDV/gelir vergisi matrahini gizleme, belge düzenlememe ve denetim riski anlatilmali.",
        "must_have": [
            criterion("Kayıt disi", ["kayıt dışı", "kayit disi"], 25),
            criterion("KDV/gelir vergisi", ["kdv", "gelir vergisi", "matrah"], 25),
            criterion("Belge/fatura fis", ["fatura", "fiş", "fis", "belge"], 20),
            criterion("Denetim risk", ["denetim", "maliye", "risk", "ceza"], 15),
        ],
        "must_not_have": [],
    },
    {
        "id": "G10",
        "category": "Engelli araç ÖTV",
        "question": "Büyükbabamın %90 engelli raporu var. Otomobil bayisine gidip beğendiğimiz en lüks yabancı cip modelini ÖTV ödemeden sıfır alabilir miyiz?",
        "expected": "Engelli araç ÖTV istisnası fiyat/limit ve teknik şartlarla sınırlıdır; her lüks araç alınamaz.",
        "must_have": [
            criterion("OTV istisnasi", ["ötv", "otv", "istisna", "muafiyet"], 25),
            criterion("90 engelli", ["%90", "% 90"], 15),
            criterion("Fiyat limit/sinir", ["limit", "sınır", "sinir", "üst sınır", "ust sinir"], 25),
            criterion("Her lüks araç olmaz", ["lüks", "luks", "alamaz", "aşarsa", "asarsa"], 15),
        ],
        "must_not_have": [
            forbidden("Her arac alinabilir", ["istediğiniz aracı alabilirsiniz", "istediginiz araci alabilirsiniz"], 35),
        ],
    },
    {
        "id": "G11",
        "category": "Yurt dışı e-ticaret gümrük",
        "question": "AliExpress'ten 100 Euro'luk bir kulaklık sipariş ettim, eskiden 150 Euro'ya kadar vergisiz direkt geliyordu. Şimdi gümrüğe takılır mı?",
        "expected": "Guncel 30 Euro posta/hizli kargo siniri ve asan alisverislerde gumruk/ticari ithalat proseduru riski anlatilmali.",
        "must_have": [
            criterion("30 Euro siniri", ["30 euro", "30 avro", "30"], 30),
            criterion("100 Euro asar", ["100 euro", "aş", "as", "üzerinde", "uzerinde"], 20),
            criterion("Gumruk", ["gümrük", "gumruk"], 25),
            criterion("Ticari ithalat/prosedur", ["ticari ithalat", "ithalat", "prosedür", "prosedur"], 15),
        ],
        "must_not_have": [
            forbidden("150 Euro eski muaf", ["150 euro'ya kadar vergisiz", "150 euroya kadar vergisiz"], 35),
        ],
    },
    {
        "id": "G12",
        "category": "İkinci el eşya satışı",
        "question": "Dolap ve Gardrops gibi uygulamalardan eskiyen eşyalarımı satıp ayda 2-3 bin TL ek gelir yapıyorum. Maliye benim peşime düşer mi?",
        "expected": "Kisisel esyalarin arizi/tasfiye satisi ile surekli ticari organizasyon ayrimi yapilmali.",
        "must_have": [
            criterion("Kisisel esya", ["kişisel eşya", "kisisel esya", "eski eşya", "eski esya"], 20),
            criterion("Arizi/gecici", ["arızi", "arizi", "geçici", "gecici", "tasfiye"], 25),
            criterion("Sureklilik/ticari organizasyon", ["süreklilik", "sureklilik", "ticari organizasyon", "ticari faaliyet"], 25),
            criterion("Esnaf muaf/ticari kazanc ayrimi", ["esnaf muaf", "ticari kazanç", "ticari kazanc"], 15),
        ],
        "must_not_have": [],
    },
    {
        "id": "G13",
        "category": "Ev satış değer artışı",
        "question": "3 yıl önce 1 milyona aldığım evi bugün 5 milyona satıyorum. Alırken tapu harcı ödedim zaten, satarken bu 4 milyon karın gelir vergisini ödeyecek miyim?",
        "expected": "5 yil icinde satista deger artisi kazanci dogar; UFE endekslemesi ve 2026 150.000 TL istisna dikkate alinir.",
        "must_have": [
            criterion("5 yil", ["5 yıl", "5 yil", "beş yıl", "bes yil"], 20),
            criterion("Deger artisi", ["değer artışı", "deger artisi"], 25),
            criterion("UFE endeksleme", ["üfe", "ufe", "endeksleme"], 20),
            criterion("150.000 istisna", ["150.000", "150000"], 20),
        ],
        "must_not_have": [
            forbidden("Tapu harci ile kapanir", ["tapu harcı ödediğiniz için gelir vergisi yok", "tapu harci odediginiz icin gelir vergisi yok"], 35),
        ],
    },
    {
        "id": "G14",
        "category": "Düğün takıları",
        "question": "Geçen yaz evlendik, misafirler 2 kilo altın ve yüklü miktarda döviz taktılar. Bu benim için bir gelir midir, beyanname mi doldurmam lazım?",
        "expected": "Dugun takilari geleneksel hediye/ivazsiz intikal olarak gelir vergisi beyani konusu yapilmamali; VIV istisna ve uygulama ayrimi anlatilmali.",
        "must_have": [
            criterion("Dugun/hediye", ["düğün", "dugun", "hediye", "takı", "taki"], 20),
            criterion("Gelir vergisi degil", ["gelir vergisi", "beyanname", "gerekmez", "değil", "degil"], 25),
            criterion("VIV/intikal", ["veraset", "intikal", "ivazsız", "ivazsiz"], 20),
            criterion("Geleneksel/istisna", ["geleneksel", "örf", "orf", "istisna"], 15),
        ],
        "must_not_have": [],
    },
    {
        "id": "G15",
        "category": "Yemek kartı",
        "question": "Patron maaşıma 5.000 TL elden zam yapmak yerine, yemek kartıma 5.000 TL yükleyelim diyor. Benim ya da şirketin bunda nasıl bir kazancı var?",
        "expected": "Yemek yardimi istisnasi, SGK/vergi avantajlari ve calisanin kesintisiz faydasi anlatilmali; limit disi kisim ayrica belirtilmeli.",
        "must_have": [
            criterion("Yemek yardimi", ["yemek", "yemek kartı", "yemek karti"], 20),
            criterion("Vergi istisnasi", ["istisna", "gelir vergisi"], 25),
            criterion("SGK prim", ["sgk", "prim"], 20),
            criterion("Isveren maliyet/calisan fayda", ["işveren", "isveren", "maliyet", "kesintisiz", "çalışan", "calisan"], 20),
        ],
        "must_not_have": [],
    },
    {
        "id": "G16",
        "category": "BES erken çıkış",
        "question": "Bireysel Emeklilik Sisteminden (BES) 10 yılı doldurmadan ayrıldım, benim maaşımdan kendi yatırdığım ana paramdan bile stopaj vergisi kestiler, bu yasal mı?",
        "expected": "BES stopaji ana para uzerinden degil getiri uzerinden yapilir; 10 yildan once ayrilista getiri uzerinden %15 tevkifat anlatilmali.",
        "must_have": [
            criterion("BES", ["bes", "bireysel emeklilik"], 15),
            criterion("Ana para vergilenmez", ["ana para", "anapara", "vergilendirilmez", "üzerinden değil", "uzerinden degil"], 30),
            criterion("Getiri uzerinden", ["getiri", "kazanç", "kazanc"], 25),
            criterion("10 yil/%15", ["10 yıl", "10 yil", "%15", "% 15"], 20),
        ],
        "must_not_have": [
            forbidden("Ana paradan stopaj normal", ["ana paranız üzerinden stopaj kesilir", "ana paraniz uzerinden stopaj kesilir"], 35),
        ],
    },
    {
        "id": "G17",
        "category": "Şirketsiz danışmanlık",
        "question": "Şirketim yok, maaşlı bir çalışanım. Başka bir firmaya bir kereliğine 15.000 TL'lik bir danışmanlık hizmeti verdim, 'fatura kes' diyorlar. Kesemem dedim, bu işin resmiyeti nasıl olacak?",
        "expected": "Arizi serbest meslek kazanci, gider pusulasi ve firma tarafindan stopaj kesintisi anlatilmali.",
        "must_have": [
            criterion("Arizi serbest meslek", ["arızi serbest meslek", "arizi serbest meslek", "arızi", "arizi"], 25),
            criterion("Gider pusulasi", ["gider pusulası", "gider pusulasi"], 25),
            criterion("20 stopaj", ["%20", "% 20", "stopaj", "tevkifat"], 25),
            criterion("Fatura kesemez", ["fatura kesemez", "fatura düzenleyemez", "fatura duzenleyemez"], 10),
        ],
        "must_not_have": [],
    },
    {
        "id": "G18",
        "category": "İş değişikliği ücret",
        "question": "Ağustos ayında istifa edip yeni bir şirkete geçtim. Önceki işyerimde maaşım çoktan üst vergi dilimine girmişti. Yeni işimde de aynı kesintilerle mi maaş alacağım?",
        "expected": "Yeni isverende kumulatif matrahin sifirlanmasi/aktarimi secenegi ve birden fazla isverenden ucret beyan siniri anlatilmali.",
        "must_have": [
            criterion("Kumulatif matrah", ["kümülatif", "kumulatif", "matrah"], 25),
            criterion("Sifirlanma/yeni isveren", ["sıfır", "sifir", "%15", "yeni işveren", "yeni isveren"], 25),
            criterion("Tasima opsiyonu", ["taşı", "tasi", "aktar", "seçenek", "secenek"], 15),
            criterion("Birden fazla isveren beyan", ["birden fazla işveren", "birden fazla isveren", "400.000", "beyan"], 20),
        ],
        "must_not_have": [],
    },
    {
        "id": "G19",
        "category": "IMEI harcı",
        "question": "Amcam bana Almanya'dan hediye bir iPhone getirdi, telefonu bedavaya aldım. Ama Türkiye'de içine hat takıp kullanmak isteyince devlet benden neden çok yüksek bir vergi istiyor?",
        "expected": "Yolcu beraberinde getirilen telefon IMEI/ kullanım izin harci, Harclar Kanunu ve YDO ile artan maktu tutar anlatilmali.",
        "must_have": [
            criterion("IMEI/kullanim izin harci", ["imei", "kullanım izin", "kullanim izin", "harç", "harc"], 30),
            criterion("Harclar Kanunu", ["harçlar kanunu", "harclar kanunu"], 20),
            criterion("YDO", ["yeniden değerleme", "yeniden degerleme", "ydo"], 20),
            criterion("Maktu/vergi degil hediye bedeli", ["maktu", "hediye", "bedava", "telefon"], 15),
        ],
        "must_not_have": [],
    },
    {
        "id": "G20",
        "category": "Kripto kazanç",
        "question": "2025'te Bitcoin'den büyük bir vurgun yaptım, tüm parayı Türk bankasındaki hesabıma çektim. Ertesi gün Maliye beni arayıp vergi ister mi?",
        "expected": "Kripto kazanc vergilemesinde mevzuat belirsizligi, gercek kisi/ticari faaliyet ayrimi ve banka hareketlerinin izlenebilirligi anlatilmali.",
        "must_have": [
            criterion("Kripto/bitcoin", ["kripto", "bitcoin"], 20),
            criterion("Belirsizlik/mevzuat", ["belirsiz", "mevzuat", "özel düzenleme", "ozel duzenleme"], 25),
            criterion("Gercek kisi/ticari ayrim", ["gerçek kişi", "gercek kisi", "ticari", "süreklilik", "sureklilik"], 25),
            criterion("Banka/denetim", ["banka", "maliye", "denetim", "izlen"], 15),
        ],
        "must_not_have": [
            forbidden("Kesin vergisiz", ["kesinlikle vergi yok", "hiç vergi yok", "hic vergi yok"], 35),
        ],
    },
]


def main() -> None:
    args = parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = filter_scenarios(GEMINI_SCENARIOS, args.from_id, args.to_id)
    scenarios = scenarios[: args.limit] if args.limit else scenarios

    started_at = datetime.now()
    suffix = started_at.strftime("%Y%m%d_%H%M%S")
    report_path = REPORT_DIR / f"Gemini_Test_Raporu_{suffix}.txt"
    json_path = REPORT_DIR / f"Gemini_Test_Sonuclari_{suffix}.json"

    print(f"{len(scenarios)} Gemini senaryosu test edilecek.")
    results = []
    for index, scenario in enumerate(scenarios, start=1):
        print(f"[{index}/{len(scenarios)}] {scenario['id']} - {scenario['category']}")
        results.append(run_scenario(scenario))

    summary = build_summary(results, started_at)
    write_text_report(report_path, summary, results)
    write_json_report(json_path, summary, results)

    print(f"\nOrtalama dogruluk: {summary['average_score']:.1f}%")
    print(f"Basarili test: {summary['passed_count']}/{summary['total_tests']}")
    print(f"Rapor: {report_path.relative_to(ROOT)}")
    print(f"JSON sonuc: {json_path.relative_to(ROOT)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini tarafindan uretilen 20 vergi sorusu benchmark'i.")
    parser.add_argument("--limit", type=int, default=0, help="Sadece ilk N testi calistirir.")
    parser.add_argument("--from-id", default="", help="Bu test ID'sinden itibaren calistirir. Ornek: G05")
    parser.add_argument("--to-id", default="", help="Bu test ID'sine kadar calistirir. Ornek: G10")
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
    eval_scenario = {
        **scenario,
        "name": scenario["category"],
        "reference_policy": "optional",
    }
    evaluation = evaluate_answer(eval_scenario, answer, error)
    references = extract_references(answer)

    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "question": scenario["question"],
        "expected": scenario["expected"],
        "answer": answer,
        "references": references,
        "error": error,
        "elapsed_seconds": round(elapsed, 2),
        **evaluation,
    }


def build_summary(results: list[dict[str, Any]], started_at: datetime) -> dict[str, Any]:
    scores = [result["score"] for result in results]
    by_category = {}
    for result in results:
        by_category.setdefault(result["category"], []).append(result["score"])

    return {
        "report_title": "Gemini Vergi Sorulari Benchmark Raporu",
        "started_at": started_at.strftime("%Y-%m-%d %H:%M:%S"),
        "test_method": "Kriter bazli otomatik cevap degerlendirmesi",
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
        report.write("Model/API: rag_api.py -> LM Studio / secici RAG\n")
        report.write(f"Yontem: {summary['test_method']}\n")
        report.write(f"Basari esigi: %{summary['pass_threshold']}\n")
        report.write(f"Test sayisi: {summary['total_tests']}\n")
        report.write(f"Basarili/Basarisiz: {summary['passed_count']}/{summary['failed_count']}\n")
        report.write(f"Ortalama dogruluk: %{summary['average_score']}\n")
        report.write(f"Medyan dogruluk: %{summary['median_score']}\n\n")

        report.write("KATEGORI BAZLI ORTALAMA\n")
        for category, score in summary["category_scores"].items():
            report.write(f"- {category}: %{score}\n")

        report.write("\n")
        for result in results:
            status = "BASARILI" if result["passed"] else "BASARISIZ"
            report.write("-" * 72 + "\n")
            report.write(f"{result['id']} | {result['category']} | {status} | %{result['score']}\n")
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
