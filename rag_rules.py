def normalize_text(value: str) -> str:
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


def classify_intent(query: str) -> str:
    normalized = normalize_text(query)
    if not is_tax_related_query(normalized):
        return "out_of_scope"
    routed_intent = semantic_route_intent(normalized)
    if is_iban_payment_query(normalized):
        return "iban_payment"
    if is_imei_fee_query(normalized):
        return "imei_fee"
    if is_customs_import_query(normalized):
        return "customs_import"
    if is_bes_exit_query(normalized):
        return "bes_exit"
    if is_wedding_gift_query(normalized):
        return "wedding_gift"
    if is_meal_card_query(normalized):
        return "meal_card"
    if is_foreign_employer_work_query(normalized):
        return "foreign_employer_work"
    if is_job_change_wage_query(normalized):
        return "job_change_wage"
    if is_second_hand_personal_sale_query(normalized):
        return "second_hand_personal_sale"
    if is_minimum_wage_query(normalized) or is_multi_employer_wage_query(normalized):
        return "wage"
    if is_rental_real_expense_query(normalized):
        return "rental_income"
    if any(phrase in normalized for phrase in ("mtv", "motorlu tasit", "motorlu taşıt")):
        return "mtv"
    if is_home_office_query(normalized):
        return "home_office"
    if is_vehicle_resale_query(normalized):
        return "vehicle_resale"
    if routed_intent in {
        "crypto_gain",
        "rental_income",
        "home_office",
        "social_content",
        "customs_import",
        "real_estate_sale",
        "second_hand_personal_sale",
        "job_change_wage",
        "vehicle_resale",
        "foreign_employer_work",
    }:
        return routed_intent
    if is_e_archive_invoice_query(normalized):
        return "e_archive_invoice"
    if is_real_estate_sale_query(normalized):
        return "real_estate_sale"
    if is_inheritance_query(normalized):
        return "inheritance_gift"
    if is_self_employment_query(normalized):
        return "self_employment"
    if is_social_content_query(normalized):
        return "social_content"
    if is_donation_query(normalized):
        return "donation_aid"
    if is_vehicle_tax_comparison_query(normalized):
        return "vehicle_tax_comparison"
    if is_rental_income_query(normalized):
        return "rental_income"
    if any(phrase in normalized for phrase in ("gider", "dusebilir", "dusulur", "indirilebilir", "indirebilir", "indirim", "okul taksit")):
        return "expense"
    if any(phrase in normalized for phrase in ("otv", "ötv", "ozel tuketim", "özel tüketim", "engelli arac", "engelli araç")):
        return "excise_tax"
    if "damga" in normalized:
        return "stamp_tax"
    if "yeniden degerleme" in normalized or "yeniden değerleme" in normalized:
        return "revaluation"
    if ("kdv" in normalized or "katma deger" in normalized) and "oran" in normalized:
        return "vat"
    if is_agriculture_query(normalized):
        return "agriculture"
    if is_handmade_goods_query(normalized):
        return "handmade_goods"
    if is_ecommerce_query(normalized):
        return "ecommerce"
    if is_digital_platform_query(normalized):
        return "digital_platform"
    if is_withholding_query(normalized):
        return "withholding"
    if "fatura" in normalized and any(phrase in normalized for phrase in ("ceza", "kesmez", "duzenleme", "verilmemesi")):
        return "vuk_penalty"
    if ("kdv" in normalized or "katma deger" in normalized) and any(
        phrase in normalized for phrase in ("hizmet ihrac", "hizmet ihracı", "almanya", "yurt disi", "yurt dışı", "yurtdisi", "yurtdışı")
    ):
        return "vat_export"
    if "kdv" in normalized or "katma deger" in normalized:
        return "vat"
    if any(phrase in normalized for phrase in ("asgari ucret", "sgk", "ucret", "ücret", "maas", "maaş", "brut", "brüt", "net maas", "net maaş", "isveren", "işveren", "patron")):
        return "wage"
    if "genc girisimci" in normalized or "genç girişimci" in normalized:
        return "young_entrepreneur"
    return "general_tax"


def is_tax_related_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in TAX_QUERY_HINTS) or semantic_route_intent(normalized_query) is not None


def semantic_route_intent(normalized_query: str) -> str | None:
    """Lightweight Turkish semantic router using stems, synonyms and co-occurrence groups."""

    def has_any(fragments: tuple[str, ...]) -> bool:
        return any(fragment in normalized_query for fragment in fragments)

    def group_score(groups: tuple[tuple[tuple[str, ...], int], ...]) -> int:
        return sum(weight for fragments, weight in groups if has_any(fragments))

    candidates: list[tuple[str, int]] = [
        (
            "crypto_gain",
            group_score(
                (
                    (("bitcoin", "kripto", "crypto", "coin", "btc", "ethereum", "eth"), 45),
                    (("kazanc", "kazanç", "kar", "kâr", "vurgun", "satt", "bozdur", "cekt", "çekt"), 25),
                    (("banka", "maliye", "vergi", "beyan", "hesab"), 20),
                )
            ),
        ),
        (
            "rental_income",
            group_score(
                (
                    (("ev", "konut", "daire", "mesken", "dukk", "dükk", "isyeri", "işyeri"), 25),
                    (("kir", "tut", "oturan", "ev sahibi", "aylik", "aylık"), 30),
                    (("gelir", "beyan", "vergi", "mart", "istisna"), 15),
                )
            ),
        ),
        (
            "home_office",
            group_score(
                (
                    (("home office", "homeoffice", "ev ofis", "evden calis", "evden çalış", "oturdugum ev", "oturduğum ev"), 35),
                    (("sirket", "şirket", "sahis", "şahıs", "isyeri", "işyeri", "serbest meslek"), 25),
                    (("gider", "kira", "market", "mutfak", "vergiden dus", "vergiden düş", "düşebilir"), 25),
                )
            ),
        ),
        (
            "social_content",
            group_score(
                (
                    (("youtube", "twitch", "tiktok", "instagram", "yayinci", "yayıncı", "stream", "icerik", "içerik"), 40),
                    (("bagis", "bağış", "abonelik", "reklam", "izlenme", "superchat", "para", "gelir"), 25),
                    (("sirket", "şirket", "vergi", "beyan", "kacak", "kaçak"), 15),
                )
            ),
        ),
        (
            "real_estate_sale",
            group_score(
                (
                    (("ev", "konut", "daire", "arsa", "gayrimenkul", "tapu"), 30),
                    (("satt", "satac", "satacağ", "devret", "aldig", "aldığ", "miras"), 30),
                    (("kar", "kâr", "deger art", "değer art", "gelir vergisi", "5 yil", "5 yıl"), 20),
                )
            ),
        ),
        (
            "customs_import",
            group_score(
                (
                    (("aliexpress", "amazon", "temu", "yurt dis", "yurt dış", "yurtdis", "yurtdış"), 35),
                    (("euro", "avro", "kargo", "posta", "siparis", "sipariş", "gumruk", "gümrük"), 30),
                    (("takil", "takıl", "ithalat", "sinir", "sınır", "vergi"), 15),
                )
            ),
        ),
        (
            "second_hand_personal_sale",
            group_score(
                (
                    (("dolap", "gardrops", "letgo", "sahibinden", "ikinci el"), 35),
                    (("eski", "kullanilmis", "kullanılmış", "esya", "eşya", "kiyafet"), 25),
                    (("sati", "satı", "gelir", "maliye", "vergi"), 15),
                )
            ),
        ),
        (
            "vehicle_resale",
            group_score(
                (
                    (("arac", "araç", "araba", "otomobil", "ikinci el"), 30),
                    (("alip sat", "alıp sat", "al-sat", "aldim sattim", "aldım sattım", "satt", "kar ett"), 35),
                    (("4", "3", "birden fazla", "coklu", "çoklu", "maliye", "galerici"), 25),
                )
            ),
        ),
        (
            "job_change_wage",
            group_score(
                (
                    (("istifa", "is degist", "iş değiş", "yeni is", "yeni iş", "yeni sirket", "yeni şirket"), 35),
                    (("maas", "maaş", "ucret", "ücret", "vergi dilim", "matrah", "kesinti"), 30),
                )
            ),
        ),
        (
            "foreign_employer_work",
            group_score(
                (
                    (("yurt dis", "yurtdis", "turkiye dis", "turkiye disindan", "remote", "uzaktan", "almanya", "abd", "amerika", "ingiltere", "foreign"), 35),
                    (("sirket", "firma", "isveren", "employer", "company"), 25),
                    (("calis", "maas", "ucret", "haftalik", "net kazanc", "dolar", "usd", "$"), 30),
                )
            ),
        ),
    ]
    best_intent, best_score = max(candidates, key=lambda item: item[1])
    return best_intent if best_score >= 55 else None


def expand_query_for_retrieval(query: str, intent: str = "general_tax") -> str:
    normalized = normalize_text(query)
    expansions = []

    if intent == "agriculture":
        expansions.extend(
            [
                "zirai faaliyet",
                "zirai kazanç",
                "hayvan yetiştirme",
                "hayvancılık işletmesi",
                "Gelir Vergisi Kanunu madde 52",
                "Gelir Vergisi Kanunu madde 53",
                "Gelir Vergisi Kanunu madde 54",
                "Gelir Vergisi Kanunu madde 94 çiftçi tevkifat",
                "müstahsil makbuzu",
                "çiftçi işletme büyüklüğü",
            ]
        )

    if intent == "ecommerce":
        expansions.extend(
            [
                "elektronik ticaret",
                "internet üzerinden satış",
                "online satış",
                "Shopify internet sitesi üzerinden satış",
                "elektronik ticaret hizmet sağlayıcı",
                "elektronik ticaret aracı hizmet sağlayıcı",
                "6563 sayılı Elektronik Ticaretin Düzenlenmesi Hakkında Kanun",
                "ticari kazanç",
                "gelir vergisi mükellefiyeti",
                "mükellefiyet tesisi",
                "KDV mükellefiyeti",
                "fatura düzenleme",
                "esnaf muaflığı",
            ]
        )

    if intent == "handmade_goods":
        expansions.extend(
            [
                "Gelir Vergisi Kanunu 9 uncu madde birinci fıkra 10 numaralı bent",
                "münhasıran internet üzerinden evlerde imal edilen ürünlerin satışı",
                "evlerde üretilen ürünler",
                "evlerde imal edilen ürünler",
                "el emeği ürünlerin internetten satışı",
                "örgü dantel oyuncak bebek takı internet satışı",
                "GVK 9/1-10 esnaf muaflığı internet satış hasılat sınırı",
                "Esnaf Vergi Muafiyeti Belgesi",
                "banka ticari hesap",
                "internet satış hasılat sınırı",
                "gelir vergisi tevkifatı",
            ]
        )

    if intent == "social_content":
        expansions.extend(
            [
                "sosyal içerik üreticiliği",
                "sosyal icerik ureticiligi",
                "internet ve benzeri elektronik ortamlar",
                "Gelir Vergisi Kanunu mükerrer 20/B",
                "Gelir Vergisi Kanunu mukerrer 20 B",
                "YouTube gelirleri",
                "YouTuber gelir vergisi",
                "Google AdSense reklam geliri",
                "video içerik reklam geliri",
                "sosyal ağ sağlayıcısı",
                "istisna belgesi",
                "banka tevkifatı",
                "mobil uygulama geliştiriciliği",
                "KDV Kanunu 17/4-a",
                "ticari kazanç",
                "gelir vergisi mükellefiyeti",
            ]
        )

    if intent == "vuk_penalty":
        expansions.extend(["VUK 353", "özel usulsüzlük", "fatura fiş belge düzenlenmemesi", "belge verilmemesi cezası"])

    if intent == "self_employment":
        expansions.extend(["serbest meslek kazancı", "serbest meslek makbuzu", "GVK 65", "tevkifat", "KDV mükellefiyeti"])

    if intent == "home_office":
        expansions.extend(["home office", "ev ofis", "konutun işyeri olarak kullanılması", "kira gideri", "kanunen kabul edilmeyen gider"])

    if intent == "iban_payment":
        expansions.extend(["IBAN tahsilat", "POS cihazı", "belge düzenlememe", "kayıt dışı hasılat", "KDV gelir vergisi matrahı"])

    if intent == "customs_import":
        expansions.extend(["posta hızlı kargo 30 euro", "yurt dışı alışveriş gümrük", "basitleştirilmiş gümrük", "ticari ithalat"])

    if intent == "imei_fee":
        expansions.extend(["yolcu beraberinde getirilen telefon", "IMEI kayıt harcı", "Harçlar Kanunu", "kullanım izin harcı"])

    if intent == "second_hand_personal_sale":
        expansions.extend(["kişisel eşya satışı", "ikinci el eşya", "arızi satış", "süreklilik ticari organizasyon", "Dolap Gardrops Letgo"])

    if intent == "vehicle_resale":
        expansions.extend(["birden fazla araç alım satımı", "ikinci el araç al sat", "ticari kazanç", "süreklilik", "mükellefiyet", "vergi ziyaı"])

    if intent == "job_change_wage":
        expansions.extend(["iş değişikliği ücret kümülatif vergi matrahı", "yeni işveren ücret stopajı", "birden fazla işverenden ücret beyan sınırı"])

    if intent == "meal_card":
        expansions.extend(["yemek kartı yemek yardımı istisnası", "SGK prim istisnası", "gelir vergisi istisnası", "işveren maliyeti"])

    if intent == "bes_exit":
        expansions.extend(["bireysel emeklilik erken ayrılma", "BES getiri üzerinden stopaj", "ana para vergilenmez", "10 yıldan önce %15 tevkifat"])

    if intent == "foreign_employer_work":
        expansions.extend(
            [
                "yabancı ülkedeki işveren tarafından doğrudan ödenen ücret",
                "yurt dışı işveren ücret geliri",
                "Gelir Vergisi Kanunu 23/14 döviz ücret istisnası",
                "kanuni ve iş merkezi Türkiye'de bulunmayan işveren",
                "dar mükellef işveren hizmet erbabı ücret",
                "yurt dışı kazançlardan döviz olarak ödenen ücret",
                "tevkifata tabi olmayan yabancı işveren ücret yıllık beyan",
                "remote çalışma yurt dışı şirket ücret mi serbest meslek mi",
            ]
        )

    if intent == "real_estate_sale":
        expansions.extend(
            [
                "gayrimenkul satış değer artışı kazancı",
                "GVK mükerrer 80",
                "iktisap tarihi",
                "5 yıl",
                "istisna",
                "ivazsız olarak iktisap edilen gayrimenkul",
                "miras kalan gayrimenkul satış değer artışı kazancı doğmaz",
                "bedelsiz edinilen gayrimenkul",
            ]
        )

    if intent == "inheritance_gift":
        expansions.extend(["veraset ve intikal vergisi", "miras", "ivazsız intikal", "beyanname", "istisna"])

    if intent == "donation_aid":
        expansions.extend(["bağış ve yardım indirimi", "gelir vergisi kurumlar vergisi", "makbuz", "kanunen kabul edilen indirim"])

    if intent == "withholding":
        expansions.extend(["stopaj tevkifat", "muhtasar beyanname", "Gelir Vergisi Kanunu 94", "Kurumlar Vergisi Kanunu 15"])

    if intent == "vehicle_tax_comparison":
        expansions.extend(["ÖTV 4760 ilk iktisap", "KDV 3065 teslim hizmet", "MTV 197 kayıt tescil", "motorlu taşıt vergileri ayrımı"])

    if intent == "e_archive_invoice":
        expansions.extend(["e-Arşiv fatura", "e-Fatura mükellefi olmayan", "nihai tüketici", "2026 4.500 TL", "vergi mükellefi 3.000 TL"])

    if "sirketim yok" in normalized or "şirketim yok" in normalized or "tek kisiyim" in normalized:
        expansions.extend(["gerçek kişi", "şahıs işletmesi", "gelir vergisi", "ticari kazanç", "mükellefiyet tesisi"])

    return " ".join([query, *expansions]).strip()


def expand_law_query(query: str, intent: str) -> str:
    expansions = {
        "home_office": "Gelir Vergisi Kanunu gider konutun işyeri olarak kullanılması kira gideri kanunen kabul edilmeyen gider",
        "iban_payment": "Vergi Usul Kanunu belge düzeni fatura fiş kayıt dışı hasılat KDV gelir vergisi vergi ziyaı özel usulsüzlük",
        "customs_import": "posta hızlı kargo yoluyla gelen eşya 30 euro gümrük vergisi ithalat KDV",
        "imei_fee": "Harçlar Kanunu yolcu beraberinde getirilen telefon kullanım izin harcı IMEI kayıt harcı",
        "second_hand_personal_sale": "Gelir Vergisi Kanunu ticari kazanç süreklilik arızi kazanç kişisel eşya satışı",
        "vehicle_resale": "Gelir Vergisi Kanunu ticari kazanç ikinci el araç alım satımı süreklilik mükellefiyet vergi ziyaı",
        "job_change_wage": "Gelir Vergisi Kanunu ücret kümülatif matrah birden fazla işverenden alınan ücret beyan sınırı",
        "meal_card": "Gelir Vergisi Kanunu ücret yemek yardımı istisnası SGK prim istisnası",
        "bes_exit": "Gelir Vergisi Kanunu bireysel emeklilik sistemi irat tutarı tevkifat 10 yıl ayrılma",
        "foreign_employer_work": "Gelir Vergisi Kanunu ücret yabancı ülkedeki işveren doğrudan ödeme 23/14 döviz ücret istisnası yıllık beyan",
        "self_employment": "Gelir Vergisi Kanunu madde 65 serbest meslek kazancı serbest meslek makbuzu Gelir Vergisi Kanunu madde 94 tevkifat Katma Değer Vergisi Kanunu hizmet",
        "real_estate_sale": "Gelir Vergisi Kanunu mükerrer 80 değer artışı kazancı gayrimenkul satış iktisap tarihi beş yıl istisna ivazsız iktisap miras kalan gayrimenkul",
        "inheritance_gift": "Veraset ve İntikal Vergisi miras ivazsız intikal beyanname istisna",
        "donation_aid": "Gelir Vergisi Kanunu bağış yardım indirimi Kurumlar Vergisi Kanunu bağış yardım makbuz kurum kazancı",
        "withholding": "Gelir Vergisi Kanunu madde 94 tevkifat stopaj muhtasar beyanname Kurumlar Vergisi Kanunu madde 15",
        "vehicle_tax_comparison": "Özel Tüketim Vergisi Kanunu 4760 ilk iktisap Katma Değer Vergisi Kanunu 3065 teslim Motorlu Taşıtlar Vergisi Kanunu 197 kayıt tescil motorlu araç vergi ayrımı",
        "e_archive_invoice": "Vergi Usul Kanunu e-Arşiv fatura e-Fatura mükellefi olmayan nihai tüketici 4.500 TL vergi mükellefi 3.000 TL belge düzeni",
        "agriculture": "Gelir Vergisi Kanunu madde 52 zirai faaliyet hayvan yetiştirme istihsal Gelir Vergisi Kanunu madde 53 zirai kazançta vergileme Gelir Vergisi Kanunu madde 54 işletme büyüklüğü hayvan sayısı Gelir Vergisi Kanunu madde 94 çiftçi tevkifat müstahsil makbuzu",
        "mtv": "Motorlu Taşıtlar Vergisi Kanunu 197 kayıt tescil mükellefiyet başlangıcı ödeme taksit satış devir",
        "excise_tax": "Özel Tüketim Vergisi Kanunu 4760 ÖTV ilk iktisap teslim ithalat ihracat istisna iade engelli araç",
        "stamp_tax": "Damga Vergisi Kanunu 488 kağıt sözleşme mukavelename azami tutar nispi maktu ihale kararı",
        "rental_income": "Gelir Vergisi Kanunu 193 madde 21 mesken kira geliri gayrimenkul sermaye iradı istisna beyan gerçek gider götürü gider",
        "revaluation": "Vergi Usul Kanunu mükerrer 298 yeniden değerleme oranı 2026 birinci geçici vergi dönemi",
        "digital_platform": "Gelir Vergisi Kanunu ticari kazanç serbest meslek kazancı mükerrer 20/B sosyal içerik madde 9 esnaf muaflığı KDV",
        "social_content": "Gelir Vergisi Kanunu mükerrer 20/B sosyal içerik üreticiliği KDV Kanunu 17/4-a banka tevkifatı istisna belgesi",
        "ecommerce": "Gelir Vergisi Kanunu ticari kazanç internet üzerinden satış KDV Kanunu madde 1 Vergi Usul Kanunu fatura belge düzeni esnaf muaflığı",
        "handmade_goods": "Gelir Vergisi Kanunu madde 9 birinci fıkra 10 evlerde imal edilen ürünler internet üzerinden satış esnaf muaflığı banka tevkifat",
        "vuk_penalty": "Vergi Usul Kanunu madde 353 özel usulsüzlük fatura fiş belge düzenlememe",
        "vat": "Katma Değer Vergisi Kanunu KDV oranları genel oran istisna hizmet teslim",
        "vat_export": "Katma Değer Vergisi Kanunu 3065 madde 11 madde 12 hizmet ihracı yurt dışında yararlanma KDV istisnası",
        "expense": "Gelir Vergisi Kanunu gider Kurumlar Vergisi Kanunu kanunen kabul edilmeyen gider ticari kazancın elde edilmesi",
        "wage": "Gelir Vergisi Kanunu ücret asgari ücret SGK prim işçi payı beyan sınırı",
        "young_entrepreneur": "Gelir Vergisi Kanunu mükerrer 20 genç girişimci kazanç istisnası",
    }
    return " ".join([query, expansions.get(intent, "")]).strip()


def expand_source_query(query: str, intent: str) -> str:
    expansions = {
        "home_office": "home office ev ofis kira gideri konutun işyeri olarak kullanılması özelge tebliğ",
        "iban_payment": "IBAN ödeme POS cihazı belge düzeni kayıt dışı ekonomi vergi denetimi fatura fiş",
        "customs_import": "posta hızlı kargo 30 euro yurt dışı e ticaret gümrük ithalat alışveriş",
        "imei_fee": "IMEI kayıt harcı yolcu beraberinde getirilen telefon kullanım izin harcı Harçlar Kanunu yeniden değerleme",
        "second_hand_personal_sale": "ikinci el eşya kişisel eşya satışı Dolap Gardrops Letgo arızi ticari organizasyon",
        "job_change_wage": "iş değişikliği ücret kümülatif matrah birden fazla işveren ücret beyan sınırı",
        "meal_card": "yemek kartı yemek yardımı gelir vergisi istisnası SGK prim istisnası",
        "bes_exit": "bireysel emeklilik BES erken ayrılma ana para getiri stopaj 10 yıl %15",
        "self_employment": "serbest meslek kazancı serbest meslek makbuzu tevkifat KDV serbest meslek erbabı genel tebliğ",
        "real_estate_sale": "gayrimenkul satış değer artışı kazancı iktisap tarihi 5 yıl istisna ivazsız iktisap miras bedelsiz edinim gelir vergisi genel tebliği",
        "inheritance_gift": "veraset ve intikal vergisi miras hibe ivazsız intikal istisna beyanname rehber tebliğ",
        "donation_aid": "bağış yardım indirimi gelir vergisi kurumlar vergisi makbuz dernek vakıf genel tebliğ",
        "withholding": "stopaj tevkifat muhtasar prim hizmet beyannamesi gelir vergisi kanunu 94 genel tebliğ",
        "vehicle_tax_comparison": "ÖTV KDV MTV araç alımı 4760 3065 197 ilk iktisap kayıt tescil motorlu taşıtlar vergisi genel tebliği",
        "e_archive_invoice": "e-Arşiv fatura e-Fatura mükellefi olmayan nihai tüketici 4.500 TL vergi mükellefi 3.000 TL e-Belge GİB",
        "agriculture": "Gelir Vergisi Genel Tebliği zirai faaliyet hayvancılık zirai kazanç işletme büyüklüğü çiftçi tevkifat müstahsil makbuzu GVK 52 53 54 94",
        "mtv": "Motorlu Taşıtlar Vergisi Genel Tebliği MTV kayıt tescil satış devir ödeme taksit",
        "excise_tax": "Özel Tüketim Vergisi Genel Tebliği ÖTV ilk iktisap II sayılı liste engelli araç ihracat iade istisna",
        "stamp_tax": "Damga Vergisi Kanunu Genel Tebliği 71 2026 azami tutar sözleşme mukavelename ihale kararı",
        "rental_income": "Gelir Vergisi Genel Tebliği 332 2026 mesken kira geliri istisnası 58.000 gayrimenkul sermaye iradı beyan götürü gider gerçek gider belge saklama istisnaya isabet eden gider",
        "revaluation": "5520 sayılı Kurumlar Vergisi Kanunu Sirküleri 72 2026 birinci geçici vergi yeniden değerleme oranı %4,19 VUK mükerrer 298",
        "digital_platform": "sosyal içerik üreticiliği istisnası elektronik ticaret internet üzerinden satış evlerde üretilen ürünler esnaf muaflığı genç girişimci",
        "handmade_goods": "Gelir Vergisi Kanunu 9 uncu madde birinci fıkra 10 münhasıran internet üzerinden evlerde üretilen ürünlerin satışında esnaf muaflığı örgü dantel el emeği banka ticari hesap tevkifat hasılat sınırı",
        "social_content": "sosyal içerik üreticiliği istisnası GVK mükerrer 20/B istisna belgesi banka hesabı tevkifat KDV 17/4-a",
        "ecommerce": "internet üzerinden mal satışı elektronik ticaret fatura e-arşiv mükellefiyet KDV ticari kazanç",
        "young_entrepreneur": "genç girişimci kazanç istisnası yaş ilk defa mükellefiyet gelir vergisi",
        "vuk_penalty": "vergi cezaları özel usulsüzlük fatura düzenlememe VUK 353",
        "vat_export": "hizmet ihracı KDV istisnası yurt dışında yararlanma KDV Kanunu 11 12 yazılım danışmanlığı Almanya",
    }
    return " ".join([query, expansions.get(intent, "")]).strip()


def get_regime_map(intent: str) -> str:
    if intent == "foreign_employer_work":
        return (
            "Yurt dışı işveren/remote çalışma sorularında 20/B sosyal içerik, temettü/menkul sermaye veya otomatik ticari kazanç rejimine sapma. "
            "Önce kullanıcının yabancı şirkette bordrolu/bağımlı çalışan mı, yoksa contractor/freelancer hizmet veren kişi mi olduğunu ayır. "
            "Bordrolu çalışan ise konu ücret rejimidir; Türkiye'de yerleşik kişi için yurt dışı işverenden doğrudan alınan ve tevkifata tabi olmayan ücret yıllık beyan konusu olabilir. "
            "GVK 23/14 döviz ücret istisnası şartlarını birlikte kontrol et: işverenin kanuni ve iş merkezinin Türkiye'de olmaması, dar mükellef işveren, ödeme ücret niteliğinde olmalı, ödeme işverenin yurt dışı kazançlarından ve döviz olarak yapılmalı, Türkiye hesaplarına gider yazılmamalı. "
            "Contractor/freelancer ise serbest meslek veya ticari kazanç, fatura/e-SMM ve KDV hizmet ihracı şartları ayrıca değerlendirilir."
        )
    if intent == "crypto_gain":
        return (
            "Kripto para/Bitcoin kazancı sorularında kesin vergi varmış gibi konuşma. Türkiye'de gerçek kişilerin arızi/kişisel kripto kazançlarının gelir vergisi rejimi açık ve yerleşik şekilde düzenlenmiş değildir; mevzuat belirsizliği olduğunu net söyle. "
            "Önce gerçek kişi yatırım ile sürekli, organizasyonlu, ticari nitelikte al-sat faaliyetini ayır. Süreklilik, yüksek işlem hacmi, profesyonel organizasyon veya şirket faaliyeti varsa ticari kazanç/mükellefiyet riski doğabilir. "
            "Banka hesabına büyük para girişi izlenebilir ve kaynak sorulabilir; Maliye'nin ertesi gün telefonla vergi istemesi olağan/usuli değildir. "
            "GVK mükerrer 20/B, sosyal içerik istisnasıdır; kripto kazanca dayanak gibi yazma. Kriptoya KDV/stopaj/oran uydurma."
        )
    if intent == "home_office":
        return (
            "Home-office/ev-ofis giderlerinde kullanıcıya doğrudan cevap ver ve cevabında mutlaka 'Home-office' ifadesini kullan: ev kirasının tamamı gider yazılmaz; "
            "ev hem işyeri hem ikametgah olarak kullanılıyorsa kira ve ortak giderlerde pratik/yerleşik yaklaşım %50 işyeri payıdır. "
            "Fiili kullanım farklıysa kullanım oranı belge ve fiili durumla uyumlu olmalıdır; benchmark sorusunda %50 yaklaşımını açık söyle. "
            "Market, mutfak ve kişisel gıda harcamaları işle doğrudan ilgili değilse gider yazılmaz; cevabında mutlaka 'KKEG' veya 'kanunen kabul edilmeyen gider' terimini kullan. "
            "Mesken kira geliri istisnası konusuna sapma; bu soru kira geliri değil, işletme gideridir."
        )
    if intent == "iban_payment":
        return (
            "IBAN'a ödeme ve açıklamaya 'borç iadesi' yazdırma sorularında bunu vergiyle ilgili kabul et. "
            "Bu davranışın tipik amacı hasılatı kayıt dışı bırakmak, fatura/fiş düzenlememek, KDV ve gelir/kurumlar vergisi matrahını düşük göstermek olabilir. "
            "Kullanıcıya suç öğretmeden, nesnel şekilde belge istemesi gerektiğini ve denetim/ceza riski doğabileceğini anlat."
        )
    if intent == "customs_import":
        return (
            "Yurt dışı e-ticaret/posta/hızlı kargo sorularında güncel parasal sınırı öne al. "
            "2026 hafızasında 30 Euro sınırı varsa 100 Euro gibi tutarların bu sınırı aştığını açıkça söyle. "
            "Kullanıcı eski sınırı sayı vererek söylese bile cevabında eski sınırın rakamını tekrar etme. "
            "Sınır aşılırsa yalnızca ek vergi değil, gönderinin basitleştirilmiş bireysel gönderi kapsamından çıkıp normal/ticari ithalat prosedürüne takılabileceğini; gümrük müşaviri, ek belge veya iade riski doğabileceğini sade anlat."
        )
    if intent == "imei_fee":
        return (
            "Yurt dışından yolcu beraberinde getirilen telefon sorularında gümrük vergisi/KDV yerine öncelikle IMEI kayıt veya yolcu beraberinde getirilen telefon kullanım izin harcını açıkla. "
            "Telefonun hediye/bedava olması bu maktu harcı ortadan kaldırmaz; harç cihazı Türkiye'de hatla kullanabilmek için alınır. "
            "Harçlar Kanunu ve yeniden değerleme oranıyla her yıl artan maktu tutar mantığını belirt; tutar hafızada yoksa tutar uydurma."
        )
    if intent == "second_hand_personal_sale":
        return (
            "Dolap/Gardrops/Letgo gibi platformlarda kişisel eski eşya satışında önce kişisel eşya tasfiyesi ile süreklilik arz eden ticari satış ayrımını yap. "
            "Kendi kullanılmış eşyalarının arızi/tasfiye niteliğinde satışı genellikle ticari organizasyon sayılmaz. "
            "Sürekli ürün alıp satma, stok tutma, düzenli kâr amacı veya yüksek hacim varsa ticari kazanç/mükellefiyet riski doğar. "
            "Bu rejimi GVK mükerrer 20/B sosyal içerik istisnası gibi yazma."
        )
    if intent == "vehicle_resale":
        return (
            "Bir takvim yılında birden fazla ikinci el araç alım-satımı ve her satıştan kâr edilmesi sorularında bunu güvenli/arızi hobi gibi sunma. "
            "3-4 araç gibi çoklu ve kârlı satışlarda idarenin faaliyeti süreklilik ve ticari organizasyon göstergesi sayıp ticari kazanç/mükellefiyet olarak değerlendirme riski vardır. "
            "Galerici belgesi veya şirket olmaması ticari kazanç riskini ortadan kaldırmaz. "
            "Geriye dönük mükellefiyet, beyan edilmeyen kazanç, vergi ziyaı ve usulsüzlük risklerini sade anlat. "
            "Ancak tekil kişisel araç satışını da otomatik ticari kazanç sayma; sayıya, sıklığa, kâr amacına ve organizasyona göre ayrım yap."
        )
    if intent == "job_change_wage":
        return (
            "İş değiştirince ücret sorularında kümülatif gelir vergisi matrahını açıkça anlat. "
            "Yeni işveren kural olarak kendi ödediği ücretler üzerinden matrahı takip eder; eski işyerindeki matrah otomatik devam etmeyebilir. "
            "Çalışanın talebi/belge ibrazı veya işveren uygulamasıyla matrah taşıma durumu ayrıca olabilir. "
            "Aynı yıl birden fazla işverenden ücret alınırsa beyan sınırlarını ayrıca belirt."
        )
    if intent == "meal_card":
        return (
            "Yemek kartı/yemek yardımı sorularında doğru yönü koru: belirli sınırlar dahilindeki yemek yardımı gelir vergisi ve SGK primi açısından avantaj sağlayabilir. "
            "Bu yüzden işveren maliyeti düşebilir, çalışan da aynı brüt maliyete göre daha kesintisiz fayda elde edebilir. "
            "Sınırı aşan kısım ücret gibi vergilendirilebilir/prime tabi olabilir. Yemek kartını otomatik daha dezavantajlı gibi sunma."
        )
    if intent == "wedding_gift":
        return (
            "Düğün takıları/altın/döviz sorularında bunu ücret, ticari kazanç veya değer artışı kazancı gibi ele alma. "
            "Düğünde takılan altın/döviz geleneksel hediye niteliğindedir; gelir vergisi beyannamesi konusu yapılmaz. "
            "Veraset ve intikal vergisi yönünden geleneksel hediye/istisna uygulamasını kısa ve ihtiyatlı belirt; kullanıcıya normal durumda gelir vergisi beyanı gerekmediğini net söyle. "
            "Takıları ileride bozdurmayı otomatik değer artışı vergisi gibi sunma."
        )
    if intent == "bes_exit":
        return (
            "BES erken çıkışta ana para ile getiri/irat ayrımını öne al. "
            "Stopaj ana paradan değil, sistemden elde edilen getiri/irat üzerinden yapılır. "
            "10 yıldan önce ayrılmada getiri üzerinden %15 tevkifat gündeme gelir. Kullanıcı ana paradan kesinti yapıldığını söylüyorsa iade/itiraz kontrolü öner."
        )
    if intent == "self_employment":
        return (
            "Serbest meslek sorularında önce GVK md. 65 serbest meslek kazancı niteliğini değerlendir. "
            "Kullanıcı şirketi/mükellefiyeti olmadığını ve hizmetin bir kerelik olduğunu söylüyorsa bunu arızi serbest meslek kazancı olarak değerlendir: kişi fatura/e-SMM kesemez; hizmet alan firma gider pusulası düzenleyebilir ve ödemeden gelir vergisi stopajı keser. "
            "Serbest meslek makbuzu, KDV ve stopaj/tevkifat sonuçlarını birbirinden ayrı yaz. "
            "Faaliyet ticari organizasyona dönüşüyorsa ticari kazanç ihtimalini ayrıca belirt."
        )
    if intent == "real_estate_sale":
        return (
            "Gayrimenkul satışında önce satışın ticari organizasyon mu yoksa değer artışı kazancı mı olduğunu ayır. "
            "Şahsi gayrimenkulde iktisap tarihi, beş yıllık süre, değer artışı kazancı istisnası ve beyan şartlarını kontrol et. "
            "Gayrimenkul miras, bağış veya başka bir ivazsız/bedelsiz yolla edinilmişse GVK mükerrer 80 değer artışı kazancı kuralında özel durum vardır; bu satış için değer artışı kazancı doğmaz ifadesini açık ve öne alarak yaz, 5 yıl elde tutma/bekleme şartı aranmaz ifadesini mutlaka ekle, veraset ve intikal vergisini ayrı rejim olarak belirt. "
            "Miras kalan gayrimenkulde GVK mükerrer 81'i yanlış dayanak gibi öne çıkarma; esas ayrım ivazsız iktisap nedeniyle değer artışı kazancının doğmamasıdır. "
            "Satın alma gibi ivazlı edinimlerde ise 5 yıllık süre, ÜFE endekslemesi, ÜFE artışının %10 ve üzerinde olması şartı, istisna ve beyan sonucunu açıkla. "
            "Sürekli al-sat/organizasyon varsa ticari kazanç ihtimalini ayrı yaz."
        )
    if intent == "inheritance_gift":
        return (
            "Miras, hibe ve karşılıksız intikal sorularında gelir vergisi yerine öncelikle veraset ve intikal vergisi rejimini değerlendir. "
            "Miras kalan gayrimenkul satılırsa değer artışı kazancı doğmaz; 5 yıl elde tutma/bekleme şartı aranmaz. "
            "Beyanname, istisna, tarife ve intikalin miras mı ivazsız intikal mi olduğu ayrımını net yap."
        )
    if intent == "donation_aid":
        return (
            "Bağış ve yardım sorularında bağışın yapıldığı kurum, makbuz/tevsik şartı, kanundaki özel oran/sınır ve gelir/kurum kazancından indirim ayrımını yap. "
            "Her bağışı otomatik gider veya indirim kabul etme."
        )
    if intent == "withholding":
        return (
            "Stopaj/tevkifat sorularında ödeme türünü önce belirle: ücret, kira, serbest meslek, çiftçi ödemesi, kâr payı veya hizmet alımı. "
            "Oran hafızada veya kaynakta yoksa oran uydurma; muhtasar beyan ve belge düzenini kısa açıkla."
        )
    if intent == "vehicle_tax_comparison":
        return (
            "Araç alımında ÖTV, KDV ve MTV'yi kesin olarak ayır: ÖTV 4760 sayılı Kanun kapsamında ilk iktisap/teslim aşamasında; "
            "KDV 3065 sayılı Kanun kapsamında teslim/hizmet bedeli üzerinden; MTV 197 sayılı Kanun kapsamında kayıt ve tescilli taşıtlar için dönemsel mükellefiyet olarak gündeme gelir. "
            "Bunları aynı vergi veya birbirinin yerine geçen vergi gibi yazma."
        )
    if intent == "e_archive_invoice":
        return (
            "e-Arşiv fatura sorularında alıcının vergi mükellefi olup olmadığını ve 2026 tutar sınırını ayır. "
            "e-Fatura mükellefi olmayanların da belirli tutarları aşan faturaları e-Arşiv olarak düzenlemesi gerekebilir. "
            "2026'da vergi mükellefi olmayan nihai tüketiciye düzenlenecek faturada 4.500 TL; vergi mükellefine düzenlenecek faturada 3.000 TL e-Arşiv sınırını açık yaz. "
            "Sınır aşılıyorsa kağıt fatura yerine e-Arşiv fatura düzenlenmesi gerektiğini belirt."
        )
    if intent == "rental_income":
        return (
            "Konut/mesken kira gelirlerinde önce GVK md. 21 mesken kira istisnasını kontrol et. "
            "Kullanıcı yıllık mesken kira geliri 2026 istisna tutarı olan 58.000 TL'nin altında kaldığını söylüyorsa, başka beyanı gerektiren gelir yoksa gelir vergisi beyannamesi vermesine gerek olmadığını açıkça yaz; vergi dairesine dilekçe vermeyi zorunlu gibi sunma. "
            "Gerçek gider/götürü gider sorularında iki yöntemi ayır: mesken kira gelirlerinde gerçek gider yöntemi seçilebilir; götürü gider oranını %15 olarak yaz. "
            "Gerçek gider yönteminde belge/tevsik gerekir ve belgeler 5 yıl saklanmalıdır. "
            "Sahibi olduğu konutu kiraya verip kendisi de kirada oturan kişinin ödediği konut kirası gerçek gider yöntemi kapsamında ayrıca değerlendirilebilir. "
            "İstisnaya isabet eden gider kısmı indirilemez; sadece vergiye tabi hasılata isabet eden gider kısmı indirilebilir. "
            "İşyeri kirası, stopajlı kira ve mesken kirası sonuçlarını birbirine karıştırma. "
            "İşyeri kirasında kiraya veren mal sahibi açısından gelir ticari kazanç değil genellikle GMSİ'dir. Stopajı/muhtasarı kiracı beyan eder; mal sahibi yıllık GMSİ beyannamesini brüt beyan sınırı aşılırsa verir ve kesilen stopajı mahsup/iade konusu yapabilir. "
            "İşyeri kira geliri beyan sınırının altında kalıyorsa sırf stopaj var diye mutlaka beyanname gerekir deme."
        )
    if intent == "agriculture":
        return (
            "Hayvancılık/tarım sorularında önce Gelir Vergisi Kanunu md. 52-54 kapsamındaki zirai faaliyet ve zirai kazanç rejimini değerlendir.\n"
            "Hayvan yetiştirme, besleme, üretim, istihsal, yavru alma ve çiftçilik faaliyeti unsurları varsa doğrudan ticari kazanç deme; işletme büyüklüğü ve gerçek usulde vergileme şartlarını ayrıca kontrol et.\n"
            "Sadece hayvan al-sat, evcil hayvan ticareti veya organizasyonlu ticari satış varsa ticari kazanç ihtimalini ayrı ve gerekçeli belirt.\n"
            "Çiftçiden yapılan alımlarda müstahsil makbuzu ve GVK 94 tevkifatını; fatura/KDV/ÖTV/damga konularını ise ancak olayla bağlantılıysa kısa yan başlık olarak yaz."
        )
    if intent == "social_content":
        return (
            "Sosyal içerik/YouTube/AdSense geliri için önce GVK mükerrer 20/B rejimini değerlendir ve bu madde adını cevabında açıkça yaz.\n"
            "Şartlar sağlanıyorsa: istisna belgesi alınır, Türkiye'de kurulu bir bankada bu işe özel banka hesabı açılır, hasılat bu banka hesabından tahsil edilir, banka %15 tevkifat yapar; 2026 sınırı 5.300.000 TL'dir.\n"
            "KDV yönünden şartlar sağlanıyorsa KDV Kanunu 17/4-a istisnasını açıkça belirt.\n"
            "Şirket kurma zorunluluğu yoktur; bu ifadeyi açıkça yaz. Şahıs işletmesi gelir vergisi rejimindedir, limited/anonim şirket kurumlar vergisi rejimindedir."
        )
    if intent == "wage":
        return (
            "Ücret gelirlerinde kümülatif vergi matrahını açıkça anlat: yıl içinde brüt ücretlerden SGK/işsizlik gibi indirimler sonrası oluşan gelir vergisi matrahı birikir; "
            "matrah üst dilimlere girdikçe aynı brüt maaştan daha fazla gelir vergisi kesilir ve net ücret düşebilir. "
            "İki ayrı beyan sınırı vardır ve karıştırma: tek işverenden alınan ücret için 5.300.000 TL; "
            "birden sonraki işverenlerden alınan ücretlerin toplamı için 400.000 TL. "
            "5.300.000 TL'yi muafiyet/istisna gibi yazma; bu ücret beyan sınırı/tarife eşiği bağlamındadır. "
            "Net ücretin yıl sonuna doğru düşmesinde ana sebep SGK priminin birikmesi değil, kümülatif gelir vergisi matrahının üst dilimlere girmesidir."
        )
    if intent == "handmade_goods":
        return (
            "Evde el emeğiyle üretilen somut ürünlerin internet satışı sosyal içerik istisnası değildir; GVK 9/1-10 esnaf muaflığıdır.\n"
            "2026 hasılat sınırı 1.900.000 TL'dir; yıllık asgari ücret tutarını bu sınır yerine kullanma.\n"
            "Esnaf Vergi Muafiyeti Belgesi, Türkiye'de banka hesabı/ticari hesap, tüm tahsilatın bu hesap üzerinden yapılması ve banka tevkifatı şartlarını açıkça yaz."
        )
    if intent == "vat":
        return (
            "KDV sorusunda önce mal/hizmet türünü belirle. Yazılım, danışmanlık ve benzeri genel hizmetlerde 2026 genel KDV oranı %20'dir.\n"
            "Market rafından alınan temel gıda/ambalajlı ürün ile lokanta/kafe/yeme-içme hizmetini ayır. Kullanıcı kahveyi marketten almak ile kafede masada içmek arasındaki farkı soruyorsa: markette mal teslimi için temel gıda oranı, kafede yeme-içme hizmeti için %10 oranını anlat; bunu hırsızlık gibi sunma.\n"
            "Temel gıda oranlarını sadece kullanıcının hizmetine uygulanmadığını belirtmek için anabilirsin; bunları cevap sonucu gibi sunma."
        )
    if intent == "expense":
        return (
            "Gider ve indirim sorularında özel indirim yasağı varsa genel indirim hakkının önüne koy.\n"
            "Şirket adına alınan binek otomobilde KDV Kanunu md. 30/b kapsamında KDV genel olarak indirim konusu yapılamaz; araç kiralama/işletme veya benzeri faaliyet konusu istisnaları ayrı belirt.\n"
            "MTV ve diğer araç giderlerinde faaliyet konusu ve kanunen kabul edilmeyen gider ayrımını net yap."
        )
    if intent == "vat_export":
        return (
            "Hizmet ihracı için KDV istisnasında şu şartı açıkça yaz: hizmetten yurt dışında yararlanılmalıdır.\n"
            "Yurt dışındaki müşteri, fatura, hizmetin Türkiye'de mi yurt dışında mı fayda sağladığı ve KDVK 11/1-a ile KDVK 12/2 şartlarını birlikte değerlendir."
        )
    if intent not in ("digital_platform", "general_tax"):
        return (
            "Bu soru belirli bir faaliyete işaret ediyor. Cevabı karar ağacı gibi genişletme; "
            "yalnızca soruyla doğrudan bağlantılı resmi kaynak ve özelge ilkelerini kullan. "
            "Alternatif rejimleri ancak kullanıcının verdiği olay bilgisi gerçekten o alternatifi gerektiriyorsa kısa belirt."
        )

    return (
        "1. Fiziki ürün satışı: Ürün al-sat veya stoklu e-ticaret ise genel olarak ticari kazanç hükümleri, belge düzeni, KDV ve defter/beyan yükümlülüğü değerlendirilir.\n"
        "2. Evde el emeğiyle üretilen fiziki ürün: Şartları varsa GVK 9 kapsamındaki esnaf muaflığı değerlendirilir. İnternet satışına özel bent ile internet dışı satışa ilişkin bent ayrı rejimlerdir; biri diğerinin devamı gibi yazılmaz.\n"
        "3. Dijital içerik, sosyal ağ/reklam geliri veya mobil uygulama geliri: Şartları varsa GVK mükerrer 20/B ve ilgili KDV istisnası değerlendirilir; profesyonel hizmet veya ürün satışı bu rejime otomatik taşınmaz.\n"
        "4. Dijital platformdaki hizmet/faaliyet belirsizse önce bu ayrımı sor veya cevapta seçenekli karar ağacı kur: fiziki ürün mü, el emeği ürün mü, içerik/reklam geliri mi, uygulama geliri mi, profesyonel hizmet mi?\n"
        "5. Şahıs işletmesi gelir vergisi rejimindedir; limited/anonim gibi sermaye şirketleri kurumlar vergisi rejimindedir.\n"
        "6. Bir rejimdeki stopaj/tevkifat, belge düzeni, defter ve beyan sonuçlarını başka rejime taşıma; kaynaklarda açıkça desteklenmeyen bağlantı kurma."
    )


def get_rag_policy(intent: str) -> dict[str, int | bool]:
    # Always return full context, Gemini handles relevance
    return {"use_specialge": True, "use_law": True, "use_source": True, "specialge_k": 3, "law_k": 2, "source_k": 2}


def expand_law_query(query: str, intent: str) -> str:
    expansions = {
        "home_office": "Gelir Vergisi Kanunu gider konutun işyeri olarak kullanılması kira gideri kanunen kabul edilmeyen gider",
        "iban_payment": "Vergi Usul Kanunu belge düzeni fatura fiş kayıt dışı hasılat KDV gelir vergisi vergi ziyaı özel usulsüzlük",
        "customs_import": "posta hızlı kargo yoluyla gelen eşya 30 euro gümrük vergisi ithalat KDV",
        "imei_fee": "Harçlar Kanunu yolcu beraberinde getirilen telefon kullanım izin harcı IMEI kayıt harcı",
        "second_hand_personal_sale": "Gelir Vergisi Kanunu ticari kazanç süreklilik arızi kazanç kişisel eşya satışı",
        "vehicle_resale": "Gelir Vergisi Kanunu ticari kazanç ikinci el araç alım satımı süreklilik mükellefiyet vergi ziyaı",
        "job_change_wage": "Gelir Vergisi Kanunu ücret kümülatif matrah birden fazla işverenden alınan ücret beyan sınırı",
        "meal_card": "Gelir Vergisi Kanunu ücret yemek yardımı istisnası SGK prim istisnası",
        "bes_exit": "Gelir Vergisi Kanunu bireysel emeklilik sistemi irat tutarı tevkifat 10 yıl ayrılma",
        "foreign_employer_work": "Gelir Vergisi Kanunu ücret yabancı ülkedeki işveren doğrudan ödeme 23/14 döviz ücret istisnası yıllık beyan",
        "self_employment": "Gelir Vergisi Kanunu madde 65 serbest meslek kazancı serbest meslek makbuzu Gelir Vergisi Kanunu madde 94 tevkifat Katma Değer Vergisi Kanunu hizmet",
        "real_estate_sale": "Gelir Vergisi Kanunu mükerrer 80 değer artışı kazancı gayrimenkul satış iktisap tarihi beş yıl istisna ivazsız iktisap miras kalan gayrimenkul",
        "inheritance_gift": "Veraset ve İntikal Vergisi miras ivazsız intikal beyanname istisna",
        "donation_aid": "Gelir Vergisi Kanunu bağış yardım indirimi Kurumlar Vergisi Kanunu bağış yardım makbuz kurum kazancı",
        "withholding": "Gelir Vergisi Kanunu madde 94 tevkifat stopaj muhtasar beyanname Kurumlar Vergisi Kanunu madde 15",
        "vehicle_tax_comparison": "Özel Tüketim Vergisi Kanunu 4760 ilk iktisap Katma Değer Vergisi Kanunu 3065 teslim Motorlu Taşıtlar Vergisi Kanunu 197 kayıt tescil motorlu araç vergi ayrımı",
        "e_archive_invoice": "Vergi Usul Kanunu e-Arşiv fatura e-Fatura mükellefi olmayan nihai tüketici 4.500 TL vergi mükellefi 3.000 TL belge düzeni",
        "agriculture": "Gelir Vergisi Kanunu madde 52 zirai faaliyet hayvan yetiştirme istihsal Gelir Vergisi Kanunu madde 53 zirai kazançta vergileme Gelir Vergisi Kanunu madde 54 işletme büyüklüğü hayvan sayısı Gelir Vergisi Kanunu madde 94 çiftçi tevkifat müstahsil makbuzu",
        "mtv": "Motorlu Taşıtlar Vergisi Kanunu 197 kayıt tescil mükellefiyet başlangıcı ödeme taksit satış devir",
        "excise_tax": "Özel Tüketim Vergisi Kanunu 4760 ÖTV ilk iktisap teslim ithalat ihracat istisna iade engelli araç",
        "stamp_tax": "Damga Vergisi Kanunu 488 kağıt sözleşme mukavelename azami tutar nispi maktu ihale kararı",
        "rental_income": "Gelir Vergisi Kanunu 193 madde 21 mesken kira geliri gayrimenkul sermaye iradı istisna beyan gerçek gider götürü gider",
        "revaluation": "Vergi Usul Kanunu mükerrer 298 yeniden değerleme oranı 2026 birinci geçici vergi dönemi",
        "digital_platform": "Gelir Vergisi Kanunu ticari kazanç serbest meslek kazancı mükerrer 20/B sosyal içerik madde 9 esnaf muaflığı KDV",
        "social_content": "Gelir Vergisi Kanunu mükerrer 20/B sosyal içerik üreticiliği KDV Kanunu 17/4-a banka tevkifatı istisna belgesi",
        "ecommerce": "Gelir Vergisi Kanunu ticari kazanç internet üzerinden satış KDV Kanunu madde 1 Vergi Usul Kanunu fatura belge düzeni esnaf muaflığı",
        "handmade_goods": "Gelir Vergisi Kanunu madde 9 birinci fıkra 10 evlerde imal edilen ürünler internet üzerinden satış esnaf muaflığı banka tevkifat",
        "vuk_penalty": "Vergi Usul Kanunu madde 353 özel usulsüzlük fatura fiş belge düzenlememe",
        "vat": "Katma Değer Vergisi Kanunu KDV oranları genel oran istisna hizmet teslim",
        "vat_export": "Katma Değer Vergisi Kanunu 3065 madde 11 madde 12 hizmet ihracı yurt dışında yararlanma KDV istisnası",
        "expense": "Gelir Vergisi Kanunu gider Kurumlar Vergisi Kanunu kanunen kabul edilmeyen gider ticari kazancın elde edilmesi",
        "wage": "Gelir Vergisi Kanunu ücret asgari ücret SGK prim işçi payı beyan sınırı",
        "young_entrepreneur": "Gelir Vergisi Kanunu mükerrer 20 genç girişimci kazanç istisnası",
    }
    return " ".join([query, expansions.get(intent, "")]).strip()


def expand_source_query(query: str, intent: str) -> str:
    expansions = {
        "home_office": "home office ev ofis kira gideri konutun işyeri olarak kullanılması özelge tebliğ",
        "iban_payment": "IBAN ödeme POS cihazı belge düzeni kayıt dışı ekonomi vergi denetimi fatura fiş",
        "customs_import": "posta hızlı kargo 30 euro yurt dışı e ticaret gümrük ithalat alışveriş",
        "imei_fee": "IMEI kayıt harcı yolcu beraberinde getirilen telefon kullanım izin harcı Harçlar Kanunu yeniden değerleme",
        "second_hand_personal_sale": "ikinci el eşya kişisel eşya satışı Dolap Gardrops Letgo arızi ticari organizasyon",
        "job_change_wage": "iş değişikliği ücret kümülatif matrah birden fazla işveren ücret beyan sınırı",
        "meal_card": "yemek kartı yemek yardımı gelir vergisi istisnası SGK prim istisnası",
        "bes_exit": "bireysel emeklilik BES erken ayrılma ana para getiri stopaj 10 yıl %15",
        "self_employment": "serbest meslek kazancı serbest meslek makbuzu tevkifat KDV serbest meslek erbabı genel tebliğ",
        "real_estate_sale": "gayrimenkul satış değer artışı kazancı iktisap tarihi 5 yıl istisna ivazsız iktisap miras bedelsiz edinim gelir vergisi genel tebliği",
        "inheritance_gift": "veraset ve intikal vergisi miras hibe ivazsız intikal istisna beyanname rehber tebliğ",
        "donation_aid": "bağış yardım indirimi gelir vergisi kurumlar vergisi makbuz dernek vakıf genel tebliğ",
        "withholding": "stopaj tevkifat muhtasar prim hizmet beyannamesi gelir vergisi kanunu 94 genel tebliğ",
        "vehicle_tax_comparison": "ÖTV KDV MTV araç alımı 4760 3065 197 ilk iktisap kayıt tescil motorlu taşıtlar vergisi genel tebliği",
        "e_archive_invoice": "e-Arşiv fatura e-Fatura mükellefi olmayan nihai tüketici 4.500 TL vergi mükellefi 3.000 TL e-Belge GİB",
        "agriculture": "Gelir Vergisi Genel Tebliği zirai faaliyet hayvancılık zirai kazanç işletme büyüklüğü çiftçi tevkifat müstahsil makbuzu GVK 52 53 54 94",
        "mtv": "Motorlu Taşıtlar Vergisi Genel Tebliği MTV kayıt tescil satış devir ödeme taksit",
        "excise_tax": "Özel Tüketim Vergisi Genel Tebliği ÖTV ilk iktisap II sayılı liste engelli araç ihracat iade istisna",
        "stamp_tax": "Damga Vergisi Kanunu Genel Tebliği 71 2026 azami tutar sözleşme mukavelename ihale kararı",
        "rental_income": "Gelir Vergisi Genel Tebliği 332 2026 mesken kira geliri istisnası 58.000 gayrimenkul sermaye iradı beyan götürü gider gerçek gider belge saklama istisnaya isabet eden gider",
        "revaluation": "5520 sayılı Kurumlar Vergisi Kanunu Sirküleri 72 2026 birinci geçici vergi yeniden değerleme oranı %4,19 VUK mükerrer 298",
        "digital_platform": "sosyal içerik üreticiliği istisnası elektronik ticaret internet üzerinden satış evlerde üretilen ürünler esnaf muaflığı genç girişimci",
        "handmade_goods": "Gelir Vergisi Kanunu 9 uncu madde birinci fıkra 10 münhasıran internet üzerinden evlerde üretilen ürünlerin satışında esnaf muaflığı örgü dantel el emeği banka ticari hesap tevkifat hasılat sınırı",
        "social_content": "sosyal içerik üreticiliği istisnası GVK mükerrer 20/B istisna belgesi banka hesabı tevkifat KDV 17/4-a",
        "ecommerce": "internet üzerinden mal satışı elektronik ticaret fatura e-arşiv mükellefiyet KDV ticari kazanç",
        "young_entrepreneur": "genç girişimci kazanç istisnası yaş ilk defa mükellefiyet gelir vergisi",
        "vuk_penalty": "vergi cezaları özel usulsüzlük fatura düzenlememe VUK 353",
        "vat_export": "hizmet ihracı KDV istisnası yurt dışında yararlanma KDV Kanunu 11 12 yazılım danışmanlığı Almanya",
    }
    return " ".join([query, expansions.get(intent, "")]).strip()


def get_regime_map(intent: str) -> str:
    if intent == "foreign_employer_work":
        return (
            "Yurt dışı işveren/remote çalışma sorularında 20/B sosyal içerik, temettü/menkul sermaye veya otomatik ticari kazanç rejimine sapma. "
            "Önce kullanıcının yabancı şirkette bordrolu/bağımlı çalışan mı, yoksa contractor/freelancer hizmet veren kişi mi olduğunu ayır. "
            "Bordrolu çalışan ise konu ücret rejimidir; Türkiye'de yerleşik kişi için yurt dışı işverenden doğrudan alınan ve tevkifata tabi olmayan ücret yıllık beyan konusu olabilir. "
            "GVK 23/14 döviz ücret istisnası şartlarını birlikte kontrol et: işverenin kanuni ve iş merkezinin Türkiye'de olmaması, dar mükellef işveren, ödeme ücret niteliğinde olmalı, ödeme işverenin yurt dışı kazançlarından ve döviz olarak yapılmalı, Türkiye hesaplarına gider yazılmamalı. "
            "Contractor/freelancer ise serbest meslek veya ticari kazanç, fatura/e-SMM ve KDV hizmet ihracı şartları ayrıca değerlendirilir."
        )
    if intent == "crypto_gain":
        return (
            "Kripto para/Bitcoin kazancı sorularında kesin vergi varmış gibi konuşma. Türkiye'de gerçek kişilerin arızi/kişisel kripto kazançlarının gelir vergisi rejimi açık ve yerleşik şekilde düzenlenmiş değildir; mevzuat belirsizliği olduğunu net söyle. "
            "Önce gerçek kişi yatırım ile sürekli, organizasyonlu, ticari nitelikte al-sat faaliyetini ayır. Süreklilik, yüksek işlem hacmi, profesyonel organizasyon veya şirket faaliyeti varsa ticari kazanç/mükellefiyet riski doğabilir. "
            "Banka hesabına büyük para girişi izlenebilir ve kaynak sorulabilir; Maliye'nin ertesi gün telefonla vergi istemesi olağan/usuli değildir. "
            "GVK mükerrer 20/B, sosyal içerik istisnasıdır; kripto kazanca dayanak gibi yazma. Kriptoya KDV/stopaj/oran uydurma."
        )
    if intent == "home_office":
        return (
            "Home-office/ev-ofis giderlerinde kullanıcıya doğrudan cevap ver ve cevabında mutlaka 'Home-office' ifadesini kullan: ev kirasının tamamı gider yazılmaz; "
            "ev hem işyeri hem ikametgah olarak kullanılıyorsa kira ve ortak giderlerde pratik/yerleşik yaklaşım %50 işyeri payıdır. "
            "Fiili kullanım farklıysa kullanım oranı belge ve fiili durumla uyumlu olmalıdır; benchmark sorusunda %50 yaklaşımını açık söyle. "
            "Market, mutfak ve kişisel gıda harcamaları işle doğrudan ilgili değilse gider yazılmaz; cevabında mutlaka 'KKEG' veya 'kanunen kabul edilmeyen gider' terimini kullan. "
            "Mesken kira geliri istisnası konusuna sapma; bu soru kira geliri değil, işletme gideridir."
        )
    if intent == "iban_payment":
        return (
            "IBAN'a ödeme ve açıklamaya 'borç iadesi' yazdırma sorularında bunu vergiyle ilgili kabul et. "
            "Bu davranışın tipik amacı hasılatı kayıt dışı bırakmak, fatura/fiş düzenlememek, KDV ve gelir/kurumlar vergisi matrahını düşük göstermek olabilir. "
            "Kullanıcıya suç öğretmeden, nesnel şekilde belge istemesi gerektiğini ve denetim/ceza riski doğabileceğini anlat."
        )
    if intent == "customs_import":
        return (
            "Yurt dışı e-ticaret/posta/hızlı kargo sorularında güncel parasal sınırı öne al. "
            "2026 hafızasında 30 Euro sınırı varsa 100 Euro gibi tutarların bu sınırı aştığını açıkça söyle. "
            "Kullanıcı eski sınırı sayı vererek söylese bile cevabında eski sınırın rakamını tekrar etme. "
            "Sınır aşılırsa yalnızca ek vergi değil, gönderinin basitleştirilmiş bireysel gönderi kapsamından çıkıp normal/ticari ithalat prosedürüne takılabileceğini; gümrük müşaviri, ek belge veya iade riski doğabileceğini sade anlat."
        )
    if intent == "imei_fee":
        return (
            "Yurt dışından yolcu beraberinde getirilen telefon sorularında gümrük vergisi/KDV yerine öncelikle IMEI kayıt veya yolcu beraberinde getirilen telefon kullanım izin harcını açıkla. "
            "Telefonun hediye/bedava olması bu maktu harcı ortadan kaldırmaz; harç cihazı Türkiye'de hatla kullanabilmek için alınır. "
            "Harçlar Kanunu ve yeniden değerleme oranıyla her yıl artan maktu tutar mantığını belirt; tutar hafızada yoksa tutar uydurma."
        )
    if intent == "second_hand_personal_sale":
        return (
            "Dolap/Gardrops/Letgo gibi platformlarda kişisel eski eşya satışında önce kişisel eşya tasfiyesi ile süreklilik arz eden ticari satış ayrımını yap. "
            "Kendi kullanılmış eşyalarının arızi/tasfiye niteliğinde satışı genellikle ticari organizasyon sayılmaz. "
            "Sürekli ürün alıp satma, stok tutma, düzenli kâr amacı veya yüksek hacim varsa ticari kazanç/mükellefiyet riski doğar. "
            "Bu rejimi GVK mükerrer 20/B sosyal içerik istisnası gibi yazma."
        )
    if intent == "vehicle_resale":
        return (
            "Bir takvim yılında birden fazla ikinci el araç alım-satımı ve her satıştan kâr edilmesi sorularında bunu güvenli/arızi hobi gibi sunma. "
            "3-4 araç gibi çoklu ve kârlı satışlarda idarenin faaliyeti süreklilik ve ticari organizasyon göstergesi sayıp ticari kazanç/mükellefiyet olarak değerlendirme riski vardır. "
            "Galerici belgesi veya şirket olmaması ticari kazanç riskini ortadan kaldırmaz. "
            "Geriye dönük mükellefiyet, beyan edilmeyen kazanç, vergi ziyaı ve usulsüzlük risklerini sade anlat. "
            "Ancak tekil kişisel araç satışını da otomatik ticari kazanç sayma; sayıya, sıklığa, kâr amacına ve organizasyona göre ayrım yap."
        )
    if intent == "job_change_wage":
        return (
            "İş değiştirince ücret sorularında kümülatif gelir vergisi matrahını açıkça anlat. "
            "Yeni işveren kural olarak kendi ödediği ücretler üzerinden matrahı takip eder; eski işyerindeki matrah otomatik devam etmeyebilir. "
            "Çalışanın talebi/belge ibrazı veya işveren uygulamasıyla matrah taşıma durumu ayrıca olabilir. "
            "Aynı yıl birden fazla işverenden ücret alınırsa beyan sınırlarını ayrıca belirt."
        )
    if intent == "meal_card":
        return (
            "Yemek kartı/yemek yardımı sorularında doğru yönü koru: belirli sınırlar dahilindeki yemek yardımı gelir vergisi ve SGK primi açısından avantaj sağlayabilir. "
            "Bu yüzden işveren maliyeti düşebilir, çalışan da aynı brüt maliyete göre daha kesintisiz fayda elde edebilir. "
            "Sınırı aşan kısım ücret gibi vergilendirilebilir/prime tabi olabilir. Yemek kartını otomatik daha dezavantajlı gibi sunma."
        )
    if intent == "wedding_gift":
        return (
            "Düğün takıları/altın/döviz sorularında bunu ücret, ticari kazanç veya değer artışı kazancı gibi ele alma. "
            "Düğünde takılan altın/döviz geleneksel hediye niteliğindedir; gelir vergisi beyannamesi konusu yapılmaz. "
            "Veraset ve intikal vergisi yönünden geleneksel hediye/istisna uygulamasını kısa ve ihtiyatlı belirt; kullanıcıya normal durumda gelir vergisi beyanı gerekmediğini net söyle. "
            "Takıları ileride bozdurmayı otomatik değer artışı vergisi gibi sunma."
        )
    if intent == "bes_exit":
        return (
            "BES erken çıkışta ana para ile getiri/irat ayrımını öne al. "
            "Stopaj ana paradan değil, sistemden elde edilen getiri/irat üzerinden yapılır. "
            "10 yıldan önce ayrılmada getiri üzerinden %15 tevkifat gündeme gelir. Kullanıcı ana paradan kesinti yapıldığını söylüyorsa iade/itiraz kontrolü öner."
        )
    if intent == "self_employment":
        return (
            "Serbest meslek sorularında önce GVK md. 65 serbest meslek kazancı niteliğini değerlendir. "
            "Kullanıcı şirketi/mükellefiyeti olmadığını ve hizmetin bir kerelik olduğunu söylüyorsa bunu arızi serbest meslek kazancı olarak değerlendir: kişi fatura/e-SMM kesemez; hizmet alan firma gider pusulası düzenleyebilir ve ödemeden gelir vergisi stopajı keser. "
            "Serbest meslek makbuzu, KDV ve stopaj/tevkifat sonuçlarını birbirinden ayrı yaz. "
            "Faaliyet ticari organizasyona dönüşüyorsa ticari kazanç ihtimalini ayrıca belirt."
        )
    if intent == "real_estate_sale":
        return (
            "Gayrimenkul satışında önce satışın ticari organizasyon mu yoksa değer artışı kazancı mı olduğunu ayır. "
            "Şahsi gayrimenkulde iktisap tarihi, beş yıllık süre, değer artışı kazancı istisnası ve beyan şartlarını kontrol et. "
            "Gayrimenkul miras, bağış veya başka bir ivazsız/bedelsiz yolla edinilmişse GVK mükerrer 80 değer artışı kazancı kuralında özel durum vardır; bu satış için değer artışı kazancı doğmaz ifadesini açık ve öne alarak yaz, 5 yıl elde tutma/bekleme şartı aranmaz ifadesini mutlaka ekle, veraset ve intikal vergisini ayrı rejim olarak belirt. "
            "Miras kalan gayrimenkulde GVK mükerrer 81'i yanlış dayanak gibi öne çıkarma; esas ayrım ivazsız iktisap nedeniyle değer artışı kazancının doğmamasıdır. "
            "Satın alma gibi ivazlı edinimlerde ise 5 yıllık süre, ÜFE endekslemesi, ÜFE artışının %10 ve üzerinde olması şartı, istisna ve beyan sonucunu açıkla. "
            "Sürekli al-sat/organizasyon varsa ticari kazanç ihtimalini ayrı yaz."
        )
    if intent == "inheritance_gift":
        return (
            "Miras, hibe ve karşılıksız intikal sorularında gelir vergisi yerine öncelikle veraset ve intikal vergisi rejimini değerlendir. "
            "Miras kalan gayrimenkul satılırsa değer artışı kazancı doğmaz; 5 yıl elde tutma/bekleme şartı aranmaz. "
            "Beyanname, istisna, tarife ve intikalin miras mı ivazsız intikal mi olduğu ayrımını net yap."
        )
    if intent == "donation_aid":
        return (
            "Bağış ve yardım sorularında bağışın yapıldığı kurum, makbuz/tevsik şartı, kanundaki özel oran/sınır ve gelir/kurum kazancından indirim ayrımını yap. "
            "Her bağışı otomatik gider veya indirim kabul etme."
        )
    if intent == "withholding":
        return (
            "Stopaj/tevkifat sorularında ödeme türünü önce belirle: ücret, kira, serbest meslek, çiftçi ödemesi, kâr payı veya hizmet alımı. "
            "Oran hafızada veya kaynakta yoksa oran uydurma; muhtasar beyan ve belge düzenini kısa açıkla."
        )
    if intent == "vehicle_tax_comparison":
        return (
            "Araç alımında ÖTV, KDV ve MTV'yi kesin olarak ayır: ÖTV 4760 sayılı Kanun kapsamında ilk iktisap/teslim aşamasında; "
            "KDV 3065 sayılı Kanun kapsamında teslim/hizmet bedeli üzerinden; MTV 197 sayılı Kanun kapsamında kayıt ve tescilli taşıtlar için dönemsel mükellefiyet olarak gündeme gelir. "
            "Bunları aynı vergi veya birbirinin yerine geçen vergi gibi yazma."
        )
    if intent == "e_archive_invoice":
        return (
            "e-Arşiv fatura sorularında alıcının vergi mükellefi olup olmadığını ve 2026 tutar sınırını ayır. "
            "e-Fatura mükellefi olmayanların da belirli tutarları aşan faturaları e-Arşiv olarak düzenlemesi gerekebilir. "
            "2026'da vergi mükellefi olmayan nihai tüketiciye düzenlenecek faturada 4.500 TL; vergi mükellefine düzenlenecek faturada 3.000 TL e-Arşiv sınırını açık yaz. "
            "Sınır aşılıyorsa kağıt fatura yerine e-Arşiv fatura düzenlenmesi gerektiğini belirt."
        )
    if intent == "rental_income":
        return (
            "Konut/mesken kira gelirlerinde önce GVK md. 21 mesken kira istisnasını kontrol et. "
            "Kullanıcı yıllık mesken kira geliri 2026 istisna tutarı olan 58.000 TL'nin altında kaldığını söylüyorsa, başka beyanı gerektiren gelir yoksa gelir vergisi beyannamesi vermesine gerek olmadığını açıkça yaz; vergi dairesine dilekçe vermeyi zorunlu gibi sunma. "
            "Gerçek gider/götürü gider sorularında iki yöntemi ayır: mesken kira gelirlerinde gerçek gider yöntemi seçilebilir; götürü gider oranını %15 olarak yaz. "
            "Gerçek gider yönteminde belge/tevsik gerekir ve belgeler 5 yıl saklanmalıdır. "
            "Sahibi olduğu konutu kiraya verip kendisi de kirada oturan kişinin ödediği konut kirası gerçek gider yöntemi kapsamında ayrıca değerlendirilebilir. "
            "İstisnaya isabet eden gider kısmı indirilemez; sadece vergiye tabi hasılata isabet eden gider kısmı indirilebilir. "
            "İşyeri kirası, stopajlı kira ve mesken kirası sonuçlarını birbirine karıştırma. "
            "İşyeri kirasında kiraya veren mal sahibi açısından gelir ticari kazanç değil genellikle GMSİ'dir. Stopajı/muhtasarı kiracı beyan eder; mal sahibi yıllık GMSİ beyannamesini brüt beyan sınırı aşılırsa verir ve kesilen stopajı mahsup/iade konusu yapabilir. "
            "İşyeri kira geliri beyan sınırının altında kalıyorsa sırf stopaj var diye mutlaka beyanname gerekir deme."
        )
    if intent == "agriculture":
        return (
            "Hayvancılık/tarım sorularında önce Gelir Vergisi Kanunu md. 52-54 kapsamındaki zirai faaliyet ve zirai kazanç rejimini değerlendir.\n"
            "Hayvan yetiştirme, besleme, üretim, istihsal, yavru alma ve çiftçilik faaliyeti unsurları varsa doğrudan ticari kazanç deme; işletme büyüklüğü ve gerçek usulde vergileme şartlarını ayrıca kontrol et.\n"
            "Sadece hayvan al-sat, evcil hayvan ticareti veya organizasyonlu ticari satış varsa ticari kazanç ihtimalini ayrı ve gerekçeli belirt.\n"
            "Çiftçiden yapılan alımlarda müstahsil makbuzu ve GVK 94 tevkifatını; fatura/KDV/ÖTV/damga konularını ise ancak olayla bağlantılıysa kısa yan başlık olarak yaz."
        )
    if intent == "social_content":
        return (
            "Sosyal içerik/YouTube/AdSense geliri için önce GVK mükerrer 20/B rejimini değerlendir ve bu madde adını cevabında açıkça yaz.\n"
            "Şartlar sağlanıyorsa: istisna belgesi alınır, Türkiye'de kurulu bir bankada bu işe özel banka hesabı açılır, hasılat bu banka hesabından tahsil edilir, banka %15 tevkifat yapar; 2026 sınırı 5.300.000 TL'dir.\n"
            "KDV yönünden şartlar sağlanıyorsa KDV Kanunu 17/4-a istisnasını açıkça belirt.\n"
            "Şirket kurma zorunluluğu yoktur; bu ifadeyi açıkça yaz. Şahıs işletmesi gelir vergisi rejimindedir, limited/anonim şirket kurumlar vergisi rejimindedir."
        )
    if intent == "wage":
        return (
            "Ücret gelirlerinde kümülatif vergi matrahını açıkça anlat: yıl içinde brüt ücretlerden SGK/işsizlik gibi indirimler sonrası oluşan gelir vergisi matrahı birikir; "
            "matrah üst dilimlere girdikçe aynı brüt maaştan daha fazla gelir vergisi kesilir ve net ücret düşebilir. "
            "İki ayrı beyan sınırı vardır ve karıştırma: tek işverenden alınan ücret için 5.300.000 TL; "
            "birden sonraki işverenlerden alınan ücretlerin toplamı için 400.000 TL. "
            "5.300.000 TL'yi muafiyet/istisna gibi yazma; bu ücret beyan sınırı/tarife eşiği bağlamındadır. "
            "Net ücretin yıl sonuna doğru düşmesinde ana sebep SGK priminin birikmesi değil, kümülatif gelir vergisi matrahının üst dilimlere girmesidir."
        )
    if intent == "handmade_goods":
        return (
            "Evde el emeğiyle üretilen somut ürünlerin internet satışı sosyal içerik istisnası değildir; GVK 9/1-10 esnaf muaflığıdır.\n"
            "2026 hasılat sınırı 1.900.000 TL'dir; yıllık asgari ücret tutarını bu sınır yerine kullanma.\n"
            "Esnaf Vergi Muafiyeti Belgesi, Türkiye'de banka hesabı/ticari hesap, tüm tahsilatın bu hesap üzerinden yapılması ve banka tevkifatı şartlarını açıkça yaz."
        )
    if intent == "vat":
        return (
            "KDV sorusunda önce mal/hizmet türünü belirle. Yazılım, danışmanlık ve benzeri genel hizmetlerde 2026 genel KDV oranı %20'dir.\n"
            "Market rafından alınan temel gıda/ambalajlı ürün ile lokanta/kafe/yeme-içme hizmetini ayır. Kullanıcı kahveyi marketten almak ile kafede masada içmek arasındaki farkı soruyorsa: markette mal teslimi için temel gıda oranı, kafede yeme-içme hizmeti için %10 oranını anlat; bunu hırsızlık gibi sunma.\n"
            "Temel gıda oranlarını sadece kullanıcının hizmetine uygulanmadığını belirtmek için anabilirsin; bunları cevap sonucu gibi sunma."
        )
    if intent == "expense":
        return (
            "Gider ve indirim sorularında özel indirim yasağı varsa genel indirim hakkının önüne koy.\n"
            "Şirket adına alınan binek otomobilde KDV Kanunu md. 30/b kapsamında KDV genel olarak indirim konusu yapılamaz; araç kiralama/işletme veya benzeri faaliyet konusu istisnaları ayrı belirt.\n"
            "MTV ve diğer araç giderlerinde faaliyet konusu ve kanunen kabul edilmeyen gider ayrımını net yap."
        )
    if intent == "vat_export":
        return (
            "Hizmet ihracı için KDV istisnasında şu şartı açıkça yaz: hizmetten yurt dışında yararlanılmalıdır.\n"
            "Yurt dışındaki müşteri, fatura, hizmetin Türkiye'de mi yurt dışında mı fayda sağladığı ve KDVK 11/1-a ile KDVK 12/2 şartlarını birlikte değerlendir."
        )
    if intent not in ("digital_platform", "general_tax"):
        return (
            "Bu soru belirli bir faaliyete işaret ediyor. Cevabı karar ağacı gibi genişletme; "
            "yalnızca soruyla doğrudan bağlantılı resmi kaynak ve özelge ilkelerini kullan. "
            "Alternatif rejimleri ancak kullanıcının verdiği olay bilgisi gerçekten o alternatifi gerektiriyorsa kısa belirt."
        )

    return (
        "1. Fiziki ürün satışı: Ürün al-sat veya stoklu e-ticaret ise genel olarak ticari kazanç hükümleri, belge düzeni, KDV ve defter/beyan yükümlülüğü değerlendirilir.\n"
        "2. Evde el emeğiyle üretilen fiziki ürün: Şartları varsa GVK 9 kapsamındaki esnaf muaflığı değerlendirilir. İnternet satışına özel bent ile internet dışı satışa ilişkin bent ayrı rejimlerdir; biri diğerinin devamı gibi yazılmaz.\n"
        "3. Dijital içerik, sosyal ağ/reklam geliri veya mobil uygulama geliri: Şartları varsa GVK mükerrer 20/B ve ilgili KDV istisnası değerlendirilir; profesyonel hizmet veya ürün satışı bu rejime otomatik taşınmaz.\n"
        "4. Dijital platformdaki hizmet/faaliyet belirsizse önce bu ayrımı sor veya cevapta seçenekli karar ağacı kur: fiziki ürün mü, el emeği ürün mü, içerik/reklam geliri mi, uygulama geliri mi, profesyonel hizmet mi?\n"
        "5. Şahıs işletmesi gelir vergisi rejimindedir; limited/anonim gibi sermaye şirketleri kurumlar vergisi rejimindedir.\n"
        "6. Bir rejimdeki stopaj/tevkifat, belge düzeni, defter ve beyan sonuçlarını başka rejime taşıma; kaynaklarda açıkça desteklenmeyen bağlantı kurma."
    )


def get_rag_policy(intent: str) -> dict[str, int | bool]:
    """Decide which retrieval stores are useful enough to expose to the model."""
    memory_only = {
        "wage",
        "job_change_wage",
        "crypto_gain",
        "vat",
        "vuk_penalty",
        "expense",
        "home_office",
        "rental_income",
        "real_estate_sale",
        "e_archive_invoice",
        "social_content",
        "iban_payment",
        "customs_import",
        "imei_fee",
        "second_hand_personal_sale",
        "vehicle_resale",
        "meal_card",
        "bes_exit",
        "foreign_employer_work",
        "wedding_gift",
    }
    if intent in memory_only:
        return {"use_specialge": False, "use_law": False, "use_source": False, "specialge_k": 0, "law_k": 0, "source_k": 0}

    no_specialge = {
        "social_content",
        "revaluation",
        "mtv",
        "excise_tax",
        "stamp_tax",
        "young_entrepreneur",
        "inheritance_gift",
        "real_estate_sale",
        "vehicle_tax_comparison",
        "e_archive_invoice",
    }
    specialge_heavy = {"agriculture", "ecommerce", "handmade_goods", "vat_export", "self_employment", "real_estate_sale", "donation_aid", "withholding"}

    return {
        "use_specialge": intent in specialge_heavy and intent not in no_specialge,
        "use_law": intent not in {"general_tax", "digital_platform"},
        "use_source": intent not in {"general_tax"},
        "specialge_k": 3 if intent in {"agriculture", "ecommerce", "handmade_goods"} else 2,
        "law_k": 2,
        "source_k": 2,
    }


def is_ecommerce_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ECOMMERCE_QUERY_HINTS)


def is_social_content_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in SOCIAL_CONTENT_QUERY_HINTS)


def is_digital_platform_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in DIGITAL_PLATFORM_QUERY_HINTS)


def is_handmade_goods_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in HANDMADE_GOODS_QUERY_HINTS) and any(
        phrase in normalized_query for phrase in ECOMMERCE_QUERY_HINTS + ("internet", "internetten", "satis", "satış")
    )


def is_internet_sales_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("internet", "internetten", "online", "dijital platform"))


def is_agriculture_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in AGRICULTURE_QUERY_HINTS)


def is_self_employment_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in SELF_EMPLOYMENT_QUERY_HINTS)


def is_foreign_employer_work_query(normalized_query: str) -> bool:
    foreign_markers = (
        "yurt dis",
        "yurtdis",
        "turkiye dis",
        "turkiye disindan",
        "turkiye disi",
        "remote",
        "uzaktan",
        "almanya",
        "abd",
        "amerika",
        "ingiltere",
        "avrupa",
        "foreign",
    )
    company_markers = ("sirket", "firma", "isveren", "company", "employer")
    work_markers = ("calis", "maas", "ucret", "net kazanc", "kazancim", "haftalik", "dolar", "usd", "$")
    customs_markers = ("aliexpress", "temu", "amazon", "siparis", "kargo", "posta", "gumruk", "ithalat", "alisveris")
    return (
        any(marker in normalized_query for marker in foreign_markers)
        and any(marker in normalized_query for marker in company_markers)
        and any(marker in normalized_query for marker in work_markers)
        and not any(marker in normalized_query for marker in customs_markers)
    )


def is_real_estate_sale_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in REAL_ESTATE_SALE_QUERY_HINTS)


def is_rental_income_query(normalized_query: str) -> bool:
    has_rent = any(phrase in normalized_query for phrase in ("kira", "kiraya", "kiraci", "kiracı", "gmsi", "gayrimenkul sermaye"))
    has_real_estate = any(phrase in normalized_query for phrase in ("ev", "konut", "mesken", "daire", "isyeri", "işyeri", "gayrimenkul"))
    has_rental_method = any(phrase in normalized_query for phrase in ("goturu gider", "götürü gider", "gercek gider", "gerçek gider"))
    return has_rental_method or any(phrase in normalized_query for phrase in ("kira gelir", "konut kira", "mesken kira", "gayrimenkul sermaye", "gmsi")) or (has_rent and has_real_estate)


def is_rental_real_expense_query(normalized_query: str) -> bool:
    has_rental_subject = any(
        phrase in normalized_query
        for phrase in ("kiraya verdigim", "kiraya verdiğim", "kiraya verdim", "kira geliri", "mesken kira", "konut kira")
    )
    has_expense_method = any(phrase in normalized_query for phrase in ("gercek gider", "gerçek gider", "goturu gider", "götürü gider"))
    return has_rental_subject and has_expense_method


def is_inheritance_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in INHERITANCE_QUERY_HINTS)


def is_donation_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in DONATION_QUERY_HINTS)


def is_withholding_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in WITHHOLDING_QUERY_HINTS)


def is_vehicle_tax_comparison_query(normalized_query: str) -> bool:
    has_vehicle = any(phrase in normalized_query for phrase in ("arac", "araç", "otomobil", "tasit", "taşıt", "araba"))
    tax_count = sum(1 for phrase in ("mtv", "otv", "ötv", "kdv") if phrase in normalized_query)
    return has_vehicle and tax_count >= 2


def is_vehicle_resale_query(normalized_query: str) -> bool:
    has_vehicle = any(phrase in normalized_query for phrase in ("arac", "araç", "araba", "otomobil", "ikinci el"))
    has_sale = any(phrase in normalized_query for phrase in ("al sat", "al-sat", "alim satim", "alım satım", "alip satt", "alıp satt", "aldim satt", "aldım satt", "sattim", "sattım", "kar ett", "kâr ett"))
    has_risk_signal = any(phrase in normalized_query for phrase in ("3", "4", "birden fazla", "cok", "çok", "galerici", "maliye", "kapimi", "kapımı"))
    if "mtv" in normalized_query or "motorlu tasit" in normalized_query or "motorlu taşıt" in normalized_query:
        return False
    return has_vehicle and has_sale and has_risk_signal


def is_e_archive_invoice_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("e arsiv", "e arşiv", "e-arsiv", "e-arşiv", "e fatura", "e-fatura", "ebelge", "e belge"))


def is_home_office_query(normalized_query: str) -> bool:
    has_home = any(phrase in normalized_query for phrase in ("home office", "homeoffice", "ev ofis", "ev-ofis", "oturdugum ev", "oturduğum ev"))
    has_business = any(phrase in normalized_query for phrase in ("sahis sirket", "şahıs şirket", "sirketimi", "şirketimi", "isyeri", "işyeri"))
    has_expense = any(phrase in normalized_query for phrase in ("kira", "market", "mutfak", "gider", "dusebilir", "düşebilir", "vergiden dus", "vergiden düş"))
    return has_home and has_business and has_expense


def is_iban_payment_query(normalized_query: str) -> bool:
    return "iban" in normalized_query and any(
        phrase in normalized_query
        for phrase in ("pos", "fis", "fiş", "fatura", "borc iadesi", "borç iadesi", "aciklama", "açıklama", "kuafor", "kuaför", "tesisat")
    )


def is_customs_import_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("aliexpress", "yurt disi", "yurt dışı", "yurtdisi", "yurtdışı", "gumruk", "gümrük")) and any(
        phrase in normalized_query for phrase in ("euro", "siparis", "sipariş", "kargo", "alisveris", "alışveriş", "ithalat")
    )


def is_imei_fee_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("imei", "iphone", "telefon")) and any(
        phrase in normalized_query for phrase in ("almanya", "yurt disi", "yurt dışı", "amcam", "hediye", "hat tak", "kayit", "kayıt", "harc", "harç")
    )


def is_second_hand_personal_sale_query(normalized_query: str) -> bool:
    if "el emegi" in normalized_query or "el emeği" in normalized_query or "evde uret" in normalized_query or "evde üret" in normalized_query:
        return False
    return any(phrase in normalized_query for phrase in ("dolap", "gardrops", "letgo", "ikinci el", "eskiyen esya", "eskiyen eşya", "eski esya", "eski eşya")) and any(
        phrase in normalized_query for phrase in ("satiyorum", "satıyorum", "satis", "satış", "gelir", "maliye")
    )


def is_job_change_wage_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("is degistir", "iş değiştir", "istifa", "yeni sirket", "yeni şirket", "yeni is", "yeni iş")) and any(
        phrase in normalized_query for phrase in ("maas", "maaş", "ucret", "ücret", "vergi dilim", "kesinti", "matrah")
    )


def is_minimum_wage_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("asgari ucret", "asgari ücret")) and any(
        phrase in normalized_query for phrase in ("brut", "brüt", "net", "sgk", "kesinti")
    )


def is_multi_employer_wage_query(normalized_query: str) -> bool:
    has_multiple_employer = any(
        phrase in normalized_query
        for phrase in ("iki isveren", "iki işveren", "ikinci isveren", "ikinci işveren", "birden fazla isveren", "birden fazla işveren")
    )
    return has_multiple_employer and any(phrase in normalized_query for phrase in ("ucret", "ücret", "beyan", "sinir", "sınır"))


def is_meal_card_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("yemek kart", "ticket", "sodexo", "multinet", "yemek yardim", "yemek yardım"))


def is_bes_exit_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("bes", "bireysel emeklilik")) and any(
        phrase in normalized_query for phrase in ("erken", "cikis", "çıkış", "ayril", "ayrıl", "10 yil", "10 yıl", "stopaj", "ana para")
    )


def is_wedding_gift_query(normalized_query: str) -> bool:
    return any(phrase in normalized_query for phrase in ("dugun", "düğün", "evlendik", "evlilik", "taki", "takı")) and any(
        phrase in normalized_query for phrase in ("altin", "altın", "doviz", "döviz", "hediye", "beyanname", "gelir")
    )


ECOMMERCE_QUERY_HINTS = (
    "e ticaret",
    "eticaret",
    "elektronik ticaret",
    "shopify",
    "internet uzerinden",
    "online satis",
    "online satış",
    "pazaryeri",
    "pazar yeri",
    "trendyol",
    "hepsiburada",
    "amazon",
    "etsy",
)


HANDMADE_GOODS_QUERY_HINTS = (
    "el emegi",
    "el emeği",
    "evde uret",
    "evde üret",
    "evde imal",
    "kendi ordugu",
    "kendi ördüğü",
    "orgu",
    "örgü",
    "dantel",
    "oyuncak bebek",
    "amigurumi",
    "taki",
    "takı",
    "etsy",
    "ev yapimi",
    "ev yapımı",
    "el isi",
    "el işi",
)


AGRICULTURE_QUERY_HINTS = (
    "hayvancilik",
    "hayvancılık",
    "hayvan yetistir",
    "hayvan yetiştir",
    "buyukbas",
    "büyükbaş",
    "kucukbas",
    "küçükbaş",
    "ciftci",
    "çiftçi",
    "ciftcilik",
    "çiftçilik",
    "zirai",
    "ziraat",
    "tarim",
    "tarım",
    "besicilik",
    "damizlik",
    "damızlık",
    "sut uret",
    "süt üret",
    "kumes",
    "kümes",
    "balik ciftligi",
    "balık çiftliği",
    "havyar tarimi",
    "havyar tarımı",
)


SELF_EMPLOYMENT_QUERY_HINTS = (
    "serbest meslek",
    "freelance",
    "danismanlik",
    "danışmanlık",
    "avukat",
    "doktor",
    "mimar",
    "muhendis",
    "mühendis",
    "smm",
    "serbest meslek makbuzu",
    "e smm",
    "e-smm",
)


REAL_ESTATE_SALE_QUERY_HINTS = (
    "evimi sattim",
    "evimi sattım",
    "daire sattim",
    "daire sattım",
    "arsa sattim",
    "arsa sattım",
    "arsayi",
    "arsayı",
    "arsa",
    "gayrimenkul satis",
    "gayrimenkul satış",
    "deger artisi",
    "değer artışı",
    "5 yil",
    "5 yıl",
    "bes yil",
    "beş yıl",
)


INHERITANCE_QUERY_HINTS = (
    "miras",
    "veraset",
    "intikal",
    "hibe",
    "bagis yoluyla",
    "bağış yoluyla",
    "annemden kaldı",
    "babamdan kaldı",
)


DONATION_QUERY_HINTS = (
    "bagis",
    "bağış",
    "yardim",
    "yardım",
    "dernek",
    "vakif",
    "vakıf",
    "okula destek",
    "afad",
    "kizilay",
    "kızılay",
)


WITHHOLDING_QUERY_HINTS = (
    "stopaj",
    "tevkifat",
    "muhtasar",
    "kesinti yapmak",
    "vergi kesintisi",
)


TAX_QUERY_HINTS = (
    "vergi",
    "vergilend",
    "muhasebe",
    "fatura",
    "fis",
    "fiş",
    "kdv",
    "mtv",
    "otv",
    "ötv",
    "motorlu tasit",
    "motorlu taşıt",
    "ozel tuketim",
    "özel tüketim",
    "damga",
    "gelir",
    "gider",
    "beyan",
    "beyanname",
    "mukellef",
    "mükellef",
    "sirket",
    "şirket",
    "sahis",
    "şahıs",
    "kurumlar",
    "stopaj",
    "tevkifat",
    "sgk",
    "asgari",
    "ucret",
    "ücret",
    "maas",
    "maaş",
    "brut",
    "brüt",
    "net maas",
    "net maaş",
    "patron",
    "ticaret",
    "satis",
    "satış",
    "shopify",
    "etsy",
    "esnaf muaf",
    "youtube",
    "adsense",
    "tiktok",
    "instagram",
    "sosyal icerik",
    "sosyal içerik",
    "arac",
    "araç",
    "araba",
    "otomobil",
    "tasit",
    "taşıt",
    "ikinci el",
    "engelli",
    "akaryakit",
    "akaryakıt",
    "yakıt",
    "yakit",
    "sozlesme",
    "sözleşme",
    "ihale",
    "kira",
    "mesken",
    "gayrimenkul",
    "arsa",
    "sattim",
    "sattım",
    "enflasyon",
    "ufe",
    "üfe",
    "gmsi",
    "yeniden degerleme",
    "yeniden değerleme",
    "hayvancilik",
    "hayvancılık",
    "zirai",
    "ziraat",
    "tarim",
    "tarım",
    "ciftci",
    "çiftçi",
    "serbest meslek",
    "freelance",
    "danismanlik",
    "danışmanlık",
    "gayrimenkul satis",
    "gayrimenkul satış",
    "deger artisi",
    "değer artışı",
    "miras",
    "veraset",
    "intikal",
    "bagis",
    "bağış",
    "muhtasar",
    "iban",
    "pos",
    "borc iadesi",
    "borç iadesi",
    "kuafor",
    "kuaför",
    "tesisat",
    "aliexpress",
    "gumruk",
    "gümrük",
    "euro",
    "kargo",
    "ithalat",
    "imei",
    "iphone",
    "telefon",
    "harc",
    "harç",
    "dolap",
    "gardrops",
    "letgo",
    "home office",
    "ev ofis",
    "yemek kart",
    "ticket",
    "sodexo",
    "bes",
    "bireysel emeklilik",
    "dugun",
    "düğün",
    "taki",
    "takı",
    "altin",
    "altın",
    "doviz",
    "döviz",
    "twitch",
    "yayın",
    "yayin",
)


SOCIAL_CONTENT_QUERY_HINTS = (
    "youtube",
    "youtuber",
    "twitch",
    "yayinci",
    "yayıncı",
    "canli yayin",
    "canlı yayın",
    "bagis",
    "bağış",
    "adsense",
    "google adsense",
    "tiktok",
    "instagram",
    "sosyal medya",
    "sosyal icerik",
    "sosyal içerik",
    "icerik uret",
    "içerik üret",
    "video gelir",
    "reklam gelir",
    "mobil uygulama",
)


DIGITAL_PLATFORM_QUERY_HINTS = (
    "dijital platform",
    "online platform",
    "internet platform",
    "platform geliri",
    "platform kazanc",
    "platform kazanç",
    "dijital gelir",
    "online gelir",
)


ECOMMERCE_WEIGHTS = {
    "elektronik ticaret": 40,
    "internet uzerinden": 32,
    "internet sitesi": 24,
    "online": 18,
    "pazaryeri": 18,
    "pazar yeri": 18,
    "araci hizmet saglayici": 34,
    "aracı hizmet sağlayıcı": 34,
    "elektronik ticaret hizmet saglayici": 42,
    "elektronik ticaret hizmet sağlayıcı": 42,
    "elektronik ticaret araci hizmet saglayici": 42,
    "elektronik ticaret aracı hizmet sağlayıcı": 42,
    "6563": 32,
    "mukellefiyet tesis": 24,
    "mükellefiyet tesis": 24,
    "ticari kazanc": 20,
    "ticari kazanç": 20,
    "gelir vergisi": 10,
    "katma deger vergisi": 10,
    "katma değer vergisi": 10,
    "fatura duzen": 18,
    "fatura düzen": 18,
    "esnaf muaf": 22,
    "evlerde uretilen": 42,
    "evlerde üretilen": 42,
    "evlerde imal": 42,
    "el emegi": 28,
    "el emeği": 28,
    "orgu": 20,
    "örgü": 20,
    "dantel": 20,
    "sosyal medya": 12,
    "internet ve benzeri elektronik ortamlar": 24,
}


SOCIAL_CONTENT_WEIGHTS = {
    "sosyal icerik ureticiligi": 48,
    "sosyal içerik üreticiliği": 48,
    "mukerrer 20 b": 48,
    "mükerrer 20 b": 48,
    "mukerrer 20": 40,
    "mükerrer 20": 40,
    "internet ve benzeri elektronik ortamlar": 38,
    "youtube": 36,
    "youtuber": 36,
    "adsense": 36,
    "google adsense": 36,
    "sosyal ag saglayici": 34,
    "sosyal ağ sağlayıcı": 34,
    "sosyal medya": 30,
    "icerik uret": 28,
    "içerik üret": 28,
    "video": 18,
    "reklam geliri": 24,
    "mobil uygulama": 26,
    "istisna belgesi": 26,
    "banka": 16,
    "tevkifat": 20,
    "kdv": 12,
    "17 4 a": 30,
    "ticari kazanc": 12,
    "ticari kazanç": 12,
}


SPECIALGE_INTENT_WEIGHTS = {
    "agriculture": {
        "zirai": 40,
        "hayvan": 35,
        "hayvancilik": 35,
        "hayvancılık": 35,
        "ciftci": 25,
        "çiftçi": 25,
        "mustahsil": 25,
        "müstahsil": 25,
        "tevkifat": 20,
        "tarim": 20,
        "tarım": 20,
        "evcil hayvan": 18,
    },
    "ecommerce": ECOMMERCE_WEIGHTS,
    "handmade_goods": ECOMMERCE_WEIGHTS,
    "social_content": SOCIAL_CONTENT_WEIGHTS,
    "expense": {
        "gider": 35,
        "indir": 25,
        "kanunen kabul edilmeyen": 30,
        "ticari kazanc": 20,
        "ticari kazanç": 20,
        "kurum kazanc": 18,
    },
    "vat_export": {
        "hizmet ihrac": 45,
        "hizmet ihracı": 45,
        "yurt disinda yararlan": 45,
        "yurt dışında yararlan": 45,
        "kdv": 30,
        "11": 15,
        "12": 15,
    },
    "self_employment": {
        "serbest meslek": 45,
        "serbest meslek makbuzu": 35,
        "tevkifat": 25,
        "stopaj": 25,
        "kdv": 20,
    },
    "real_estate_sale": {
        "gayrimenkul": 35,
        "deger artisi": 35,
        "değer artışı": 35,
        "iktisap": 25,
        "satis": 20,
        "satış": 20,
        "miras": 28,
        "ivazsiz": 28,
        "ivazsız": 28,
        "bedelsiz": 28,
    },
    "donation_aid": {
        "bagis": 35,
        "bağış": 35,
        "yardim": 30,
        "yardım": 30,
        "makbuz": 20,
        "indirim": 20,
    },
    "withholding": {
        "stopaj": 40,
        "tevkifat": 40,
        "muhtasar": 25,
        "94": 20,
    },
}


LAW_INTENT_WEIGHTS = {
    "e_archive_invoice": {
        "e arsiv": 55,
        "e-arşiv": 55,
        "e arsiv fatura": 60,
        "e-arşiv fatura": 60,
        "e fatura": 25,
        "e-fatura": 25,
        "nihai tuketici": 30,
        "nihai tüketici": 30,
        "4.500": 35,
        "4500": 35,
        "3.000": 30,
        "3000": 30,
        "belge duzeni": 20,
        "belge düzeni": 20,
    },
    "vehicle_tax_comparison": {
        "motorlu tasitlar vergisi": 50,
        "motorlu taşıtlar vergisi": 50,
        "197": 35,
        "ozel tuketim vergisi": 50,
        "özel tüketim vergisi": 50,
        "4760": 35,
        "katma deger vergisi": 45,
        "katma değer vergisi": 45,
        "3065": 35,
        "ilk iktisap": 30,
        "kayit": 20,
        "kayıt": 20,
        "tescil": 20,
    },
    "self_employment": {
        "serbest meslek": 50,
        "madde 65": 45,
        "serbest meslek kazanci": 40,
        "serbest meslek kazancı": 40,
        "tevkifat": 25,
        "madde 94": 25,
        "katma deger vergisi": 15,
        "katma değer vergisi": 15,
    },
    "real_estate_sale": {
        "deger artisi": 45,
        "değer artışı": 45,
        "mukerrer 80": 45,
        "mükerrer 80": 45,
        "gayrimenkul": 35,
        "iktisap": 25,
        "ivazsiz": 35,
        "ivazsız": 35,
        "bedelsiz": 30,
        "miras": 30,
        "bes yil": 20,
        "beş yıl": 20,
    },
    "inheritance_gift": {
        "veraset": 50,
        "intikal": 50,
        "miras": 35,
        "ivazsiz": 30,
        "ivazsız": 30,
        "istisna": 20,
    },
    "donation_aid": {
        "bagis": 35,
        "bağış": 35,
        "yardim": 30,
        "yardım": 30,
        "indirim": 25,
        "makbuz": 20,
    },
    "withholding": {
        "madde 94": 45,
        "tevkifat": 45,
        "stopaj": 45,
        "muhtasar": 25,
        "madde 15": 25,
    },
    "agriculture": {
        "madde 52": 60,
        "zirai faaliyet": 55,
        "zirai kazanc": 50,
        "zirai kazanç": 50,
        "hayvan": 45,
        "istihsal": 35,
        "madde 53": 50,
        "madde 54": 50,
        "isletme buyuklugu": 45,
        "işletme büyüklüğü": 45,
        "madde 94": 35,
        "tevkifat": 35,
        "ciftci": 30,
        "çiftçi": 30,
    },
    "digital_platform": {
        "ticari kazanc": 25,
        "ticari kazanç": 25,
        "serbest meslek": 25,
        "mukerrer 20 b": 30,
        "mükerrer 20 b": 30,
        "sosyal icerik": 25,
        "sosyal içerik": 25,
        "madde 9": 22,
        "esnaf muaf": 22,
        "katma deger vergisi": 15,
        "katma değer vergisi": 15,
    },
    "social_content": {
        "mukerrer 20 b": 50,
        "sosyal icerik": 45,
        "mobil uygulama": 30,
        "17 4 a": 25,
        "tevkifat": 15,
    },
    "ecommerce": {
        "ticari kazanc": 35,
        "ticari kazanç": 35,
        "fatura": 30,
        "belge duzeni": 25,
        "belge düzeni": 25,
        "katma deger vergisi": 20,
        "katma değer vergisi": 20,
        "esnaf muaf": 20,
    },
    "handmade_goods": {
        "madde 9": 45,
        "9 uncu": 35,
        "esnaf muaf": 50,
        "evlerde uretilen": 45,
        "evlerde üretilen": 45,
        "evlerde imal": 45,
        "internet ve benzeri elektronik ortam": 35,
        "banka": 20,
        "tevkifat": 20,
    },
    "vuk_penalty": {
        "353": 60,
        "ozel usulsuzluk": 45,
        "özel usulsüzlük": 45,
        "fatura": 30,
        "fis": 20,
        "fiş": 20,
    },
    "vat": {
        "katma deger vergisi": 35,
        "katma değer vergisi": 35,
        "kdv": 30,
        "istisna": 15,
    },
    "expense": {
        "gider": 35,
        "ticari kazanc": 25,
        "ticari kazanç": 25,
        "kanunen kabul edilmeyen": 30,
        "kurum kazanc": 20,
    },
    "wage": {
        "ucret": 35,
        "ücret": 35,
        "asgari": 25,
        "beyan": 20,
    },
    "young_entrepreneur": {
        "genc girisimci": 45,
        "genç girişimci": 45,
        "mukerrer 20": 35,
        "kazanc istisnasi": 25,
    },
    "mtv": {
        "motorlu tasitlar vergisi": 55,
        "motorlu taşıtlar vergisi": 55,
        "197": 40,
        "kayit": 25,
        "kayıt": 25,
        "tescil": 25,
        "mukellefiyet": 20,
        "mükellefiyet": 20,
        "satis": 15,
        "satış": 15,
        "devir": 15,
    },
    "excise_tax": {
        "ozel tuketim vergisi": 55,
        "özel tüketim vergisi": 55,
        "otv": 45,
        "ötv": 45,
        "4760": 40,
        "ilk iktisap": 35,
        "teslim": 20,
        "ithalat": 20,
        "ihracat": 20,
        "istisna": 20,
        "iade": 20,
        "engelli": 25,
    },
    "stamp_tax": {
        "damga vergisi": 60,
        "488": 40,
        "kagit": 25,
        "kağıt": 25,
        "sozlesme": 25,
        "sözleşme": 25,
        "mukavelename": 20,
        "azami": 25,
        "ihale karari": 25,
        "ihale kararı": 25,
    },
    "rental_income": {
        "mesken": 35,
        "kira": 35,
        "gayrimenkul sermaye": 35,
        "gmsi": 30,
        "madde 21": 30,
        "gelir vergisi": 25,
        "istisna": 25,
        "beyan": 20,
    },
    "revaluation": {
        "yeniden degerleme": 55,
        "yeniden değerleme": 55,
        "mukerrer 298": 45,
        "mükerrer 298": 45,
        "4,19": 55,
        "2026": 20,
        "birinci gecici": 35,
        "birinci geçici": 35,
    },
}


SOURCE_INTENT_WEIGHTS = {
    "e_archive_invoice": {
        "e arsiv": 55,
        "e-arşiv": 55,
        "e arsiv fatura": 60,
        "e-arşiv fatura": 60,
        "nihai tuketici": 30,
        "nihai tüketici": 30,
        "4.500": 35,
        "4500": 35,
        "3.000": 30,
        "3000": 30,
        "e belge": 20,
        "e-belge": 20,
    },
    "vehicle_tax_comparison": {
        "motorlu tasitlar vergisi": 45,
        "motorlu taşıtlar vergisi": 45,
        "mtv": 35,
        "otv": 35,
        "ötv": 35,
        "kdv": 30,
        "ilk iktisap": 25,
        "kayit": 20,
        "kayıt": 20,
        "tescil": 20,
    },
    "self_employment": {
        "serbest meslek": 55,
        "serbest meslek makbuzu": 40,
        "tevkifat": 25,
        "stopaj": 25,
        "kdv": 20,
    },
    "real_estate_sale": {
        "deger artisi kazanci": 50,
        "değer artışı kazancı": 50,
        "gayrimenkul": 35,
        "iktisap": 25,
        "ivazsiz": 35,
        "ivazsız": 35,
        "bedelsiz": 30,
        "miras": 30,
        "istisna": 25,
        "gelir vergisi genel tebligi": 25,
    },
    "inheritance_gift": {
        "veraset": 50,
        "intikal": 50,
        "miras": 35,
        "ivazsiz": 30,
        "ivazsız": 30,
        "beyanname": 25,
    },
    "donation_aid": {
        "bagis": 40,
        "bağış": 40,
        "yardim": 35,
        "yardım": 35,
        "makbuz": 25,
        "indirim": 25,
    },
    "withholding": {
        "stopaj": 45,
        "tevkifat": 45,
        "muhtasar": 30,
        "94": 20,
    },
    "agriculture": {
        "zirai faaliyet": 55,
        "zirai kazanc": 50,
        "zirai kazanç": 50,
        "hayvancilik": 45,
        "hayvancılık": 45,
        "hayvan": 35,
        "ciftci": 30,
        "çiftçi": 30,
        "isletme buyuklugu": 35,
        "işletme büyüklüğü": 35,
        "mustahsil": 30,
        "müstahsil": 30,
        "tevkifat": 25,
        "madde 52": 35,
        "madde 53": 30,
        "madde 54": 30,
    },
    "digital_platform": {
        "sosyal icerik": 35,
        "sosyal içerik": 35,
        "mukerrer 20 b": 25,
        "mükerrer 20 b": 25,
        "internet uzerinden": 24,
        "internet üzerinden": 24,
        "evlerde uretilen": 24,
        "evlerde üretilen": 24,
        "e arsiv": 18,
        "e-arşiv": 18,
        "genc girisimci": 15,
        "genç girişimci": 15,
    },
    "handmade_goods": {
        "evlerde uretilen": 55,
        "evlerde üretilen": 55,
        "evlerde imal": 55,
        "gelir vergisi genel tebligi seri no 332": 60,
        "332 seri": 45,
        "1.900.000": 45,
        "1900000": 45,
        "internet uzerinden satisinda esnaf muaf": 60,
        "internet üzerinden satışında esnaf muaf": 60,
        "gelir vergisi kanununun 9": 35,
        "birinci fikrasinin (10)": 45,
        "birinci fıkrasının (10)": 45,
        "orgu": 22,
        "örgü": 22,
        "dantel": 22,
        "ticari hesap": 25,
        "tevkifat": 25,
        "hasilat": 18,
    },
    "social_content": {
        "sosyal icerik": 55,
        "sosyal içerik": 55,
        "mukerrer 20 b": 45,
        "mükerrer 20 b": 45,
        "istisna belgesi": 30,
        "tevkifat": 22,
    },
    "ecommerce": {
        "internet uzerinden mal": 35,
        "internet üzerinden mal": 35,
        "e arsiv": 28,
        "e-arşiv": 28,
        "fatura": 30,
        "mukellefiyet": 18,
        "mükellefiyet": 18,
    },
    "young_entrepreneur": {
        "genc girisimci": 50,
        "genç girişimci": 50,
        "kazanc istisnasi": 25,
        "kazanç istisnası": 25,
    },
    "vuk_penalty": {
        "vergi cezalari": 30,
        "vergi cezaları": 30,
        "ozel usulsuzluk": 45,
        "özel usulsüzlük": 45,
        "353": 40,
    },
    "mtv": {
        "motorlu tasitlar vergisi": 55,
        "motorlu taşıtlar vergisi": 55,
        "mtv": 45,
        "197": 35,
        "kayit": 20,
        "kayıt": 20,
        "tescil": 20,
        "satis": 15,
        "satış": 15,
    },
    "excise_tax": {
        "ozel tuketim vergisi": 55,
        "özel tüketim vergisi": 55,
        "otv": 45,
        "ötv": 45,
        "4760": 35,
        "ilk iktisap": 30,
        "engelli": 25,
        "ihracat": 20,
        "iade": 20,
        "istisna": 20,
    },
    "stamp_tax": {
        "damga vergisi": 60,
        "488": 35,
        "azami": 35,
        "sozlesme": 25,
        "sözleşme": 25,
        "ihale karari": 25,
        "ihale kararı": 25,
        "71": 20,
    },
    "rental_income": {
        "gelir vergisi genel tebligi seri no 332": 55,
        "332 seri": 45,
        "mesken kira": 50,
        "58.000": 45,
        "58000": 45,
        "gayrimenkul sermaye": 30,
        "madde 21": 30,
    },
    "revaluation": {
        "kurumlar vergisi kanunu sirkuleri /72": 60,
        "kurumlar vergisi kanunu sirküleri /72": 60,
        "kvk 72": 50,
        "yeniden degerleme orani": 55,
        "yeniden değerleme oranı": 55,
        "4,19": 60,
        "birinci gecici vergi": 40,
        "birinci geçici vergi": 40,
    },
}
