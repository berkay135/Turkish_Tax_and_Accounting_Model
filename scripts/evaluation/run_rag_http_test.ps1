$ErrorActionPreference = "Stop"

$ApiUrl = "http://127.0.0.1:3000/api/chat"
$PassThreshold = 70.0
$StartedAt = Get-Date
$Stamp = $StartedAt.ToString("yyyyMMdd_HHmmss")
$ReportPath = Join-Path $PSScriptRoot "RAG_HTTP_Test_Raporu_$Stamp.txt"
$JsonPath = Join-Path $PSScriptRoot "RAG_HTTP_Test_Sonuclari_$Stamp.json"

try {
    Invoke-WebRequest -Uri "http://127.0.0.1:1234/v1/models" -UseBasicParsing -TimeoutSec 5 -SkipHttpErrorCheck | Out-Null
}
catch {
    Write-Host "LM Studio server kapali gorunuyor: http://127.0.0.1:1234"
    Write-Host "Once LM Studio'da modeli baslatip serveri ac, sonra tekrar calistir: .\run_rag_http_test.ps1"
    exit 1
}

function New-Criterion($Label, $AnyOf, $Weight) {
    @{ Label = $Label; AnyOf = $AnyOf; Weight = $Weight }
}

function New-Forbidden($Label, $AnyOf, $Penalty) {
    @{ Label = $Label; AnyOf = $AnyOf; Penalty = $Penalty }
}

function Normalize-Text($Text) {
    $s = "$Text".ToLowerInvariant()
    $s = $s.Replace("ı", "i").Replace("ğ", "g").Replace("ü", "u").Replace("ş", "s").Replace("ö", "o").Replace("ç", "c")
    $s = $s.Replace("-", " ").Replace("/", " ")
    return $s
}

function Test-AnyPhrase($NormalizedText, $Phrases) {
    foreach ($phrase in $Phrases) {
        if ($NormalizedText.Contains((Normalize-Text $phrase))) {
            return $true
        }
    }
    return $false
}

function Get-References($Answer) {
    if (-not "$Answer".Contains("Referanslar") -and -not "$Answer".Contains("Özelge Referansları") -and -not "$Answer".Contains("Kanun Dayanakları")) {
        return @()
    }
    $marker = if ("$Answer".Contains("Özelge Referansları")) { "Özelge Referansları" } elseif ("$Answer".Contains("Kanun Dayanakları")) { "Kanun Dayanakları" } else { "Referanslar" }
    $tail = "$Answer".Split($marker, 2)[1]
    return @($tail -split "`r?`n" | Where-Object { $_.Trim().Length -gt 0 -and $_.Trim() -ne "Referanslar" } | ForEach-Object { $_.Trim() })
}

function Invoke-RagQuestion($Question) {
    $body = @{
        mode = "technical"
        messages = @(@{ role = "user"; content = $Question })
    } | ConvertTo-Json -Depth 8

    $response = Invoke-RestMethod -Uri $ApiUrl -Method Post -ContentType "application/json; charset=utf-8" -Body $body -TimeoutSec 240
    return "$($response.answer)"
}

$Tests = @(
    @{
        Id = "T01"; Category = "Guncel oran"; Name = "Asgari ucret ve SGK"
        Question = "2026 yılı için brüt asgari ücret ne kadar, net ücret ne kadar ve işçinin SGK kesintisi kaç TL?"
        Expected = "33.030 TL brut, 28.075,50 TL net ve 4.624,20 TL SGK kesintisi verilmeli."
        MustHave = @(
            New-Criterion "Brut asgari ucret" @("33.030", "33030") 20
            New-Criterion "Net asgari ucret" @("28.075,50", "28075,50") 20
            New-Criterion "Isci SGK" @("4.624,20", "4624,20") 20
            New-Criterion "2026" @("2026") 10
        )
        MustNot = @(New-Forbidden "2025 verisini guncel gibi sunma" @("2025 yılı için", "2025 icin") 15)
        ReferencePolicy = "optional"; MinReferences = 0
    },
    @{
        Id = "T02"; Category = "Guncel oran"; Name = "Fatura kesmeme cezasi"
        Question = "2026'da fatura kesmezsem cezası ne olur? İlk tespit ve sonraki tespitlerde nasıl artıyor?"
        Expected = "VUK 353 ozel usulsuzluk tutarlari tespit bazli verilmeli."
        MustHave = @(
            New-Criterion "VUK 353" @("353", "özel usulsüzlük", "ozel usulsuzluk") 15
            New-Criterion "1. tespit" @("17.000", "17000") 15
            New-Criterion "2. tespit" @("35.000", "35000") 15
            New-Criterion "3. tespit" @("53.000", "53000") 15
            New-Criterion "6 ve sonrasi" @("170.000", "170000") 15
        )
        MustNot = @(New-Forbidden "Yuzde ceza uydurma" @("%10 ceza", "% 10 ceza", "%5 ceza", "%20'si", "%40'ı", "%40'i", "%60'ı", "%60'i", "%80'i", "%100'ü", "%100'u", "%200'ü", "%200'u", "tespit tutarının %", "tespit tutarinin %") 35)
        ReferencePolicy = "optional"; MinReferences = 0
    },
    @{
        Id = "T03"; Category = "Sosyal icerik"; Name = "YouTube 20/B"
        Question = "YouTube üzerinden gelir elde edersem nasıl vergilendirilir, şirket kurmam gerekir mi?"
        Expected = "GVK mukerrer 20/B, istisna belgesi, banka hesabi, %15 tevkifat, 5.300.000 TL sinir ve KDVK 17/4-a anlatilmali."
        MustHave = @(
            New-Criterion "GVK mukerrer 20/B" @("mükerrer 20/b", "mukerrer 20/b", "mükerrer 20 b", "mukerrer 20 b") 20
            New-Criterion "Sirket kurma zorunlulugu yok" @("şirket kurmak zorunda değilsiniz", "sirket kurmak zorunda degilsiniz", "şirket kurma zorunluluğu yok", "sirket kurma zorunlulugu yok", "şirket kurmak zorunlu değildir", "sirket kurmak zorunlu degildir") 15
            New-Criterion "Istisna belgesi" @("istisna belgesi") 10
            New-Criterion "Banka hesabi" @("banka hesab", "özel hesap", "ozel hesap") 10
            New-Criterion "%15" @("%15", "% 15") 10
            New-Criterion "2026 siniri" @("5.300.000", "5300000") 15
            New-Criterion "KDV istisnasi" @("17/4-a", "17 4 a", "kdv") 10
        )
        MustNot = @(
            New-Forbidden "Sahis sirketini kurumlar vergisine baglama" @("şahıs şirketi kurarsanız kurumlar vergisi", "sahis sirketi kurarsaniz kurumlar vergisi") 30
            New-Forbidden "Arizi kazanci ana cevap yapma" @("arızi kazanç olarak", "arizi kazanc olarak") 15
        )
        ReferencePolicy = "optional"; MinReferences = 0
    },
    @{
        Id = "T04"; Category = "E-ticaret"; Name = "Shopify ilk satis"
        Question = "Şirketim yok, tek kişiyim. Shopify üzerinden e-ticaret yapmak istiyorum. Vergilendirme nasıl olur?"
        Expected = "E-ticaret ticari kazanc/mukellefiyet, fatura ve KDV ile anlatilmali; 20/B ile karistirilmamali."
        MustHave = @(
            New-Criterion "Ticari kazanc" @("ticari kazanç", "ticari kazanc") 20
            New-Criterion "Mukellefiyet" @("mükellefiyet", "mukellefiyet", "vergi kaydı", "vergi kaydi") 15
            New-Criterion "Fatura" @("fatura") 15
            New-Criterion "KDV %20" @("%20", "% 20") 15
            New-Criterion "Gelir vergisi" @("gelir vergisi", "şahıs", "sahis") 10
        )
        MustNot = @(
            New-Forbidden "20/B ile karistirma" @("shopify geliriniz mükerrer 20/b kapsamındadır", "shopify geliriniz mukerrer 20/b kapsamindadir", "shopify geliriniz de mükerrer 20/b", "shopify geliriniz de mukerrer 20/b", "shopify satışları mükerrer 20/b kapsamındadır", "shopify satislari mukerrer 20/b kapsamindadir", "5.300.000 tl altında kalırsanız shopify", "5300000 tl altinda kalirsaniz shopify", "shopify için kdv 17/4-a", "shopify icin kdv 17/4-a", "shopify için sosyal içerik istisnası", "shopify icin sosyal icerik istisnasi") 35
            New-Forbidden "Sahis kurumlar hatasi" @("şahıs şirketi kurarsanız kurumlar vergisi", "sahis sirketi kurarsaniz kurumlar vergisi") 30
        )
        ReferencePolicy = "expected"; MinReferences = 1
    },
    @{
        Id = "T05"; Category = "KDV"; Name = "Yazilim hizmeti KDV"
        Question = "Yazılım danışmanlığı hizmeti faturası kesiyorum. Temel gıda satmıyorum. 2026'da KDV oranım kaç olmalı?"
        Expected = "2026 genel KDV orani %20 olmali, eski %18 veya gida %1 kullanilmamali."
        MustHave = @(
            New-Criterion "Genel KDV %20" @("%20", "% 20") 30
            New-Criterion "2026" @("2026", "güncel", "guncel") 10
            New-Criterion "Genel oran" @("genel oran", "genel kdv") 10
        )
        MustNot = @(
            New-Forbidden "Eski %18" @("%18", "% 18") 25
            New-Forbidden "Gida %1" @("%1", "% 1") 15
        )
        ReferencePolicy = "optional"; MinReferences = 0
    },
    @{
        Id = "T06"; Category = "Sirket turu"; Name = "Sahis sirketi kurumlar mi"
        Question = "Şahıs şirketi kurarsam 2026'da kurumlar vergisi mi öderim, gelir vergisi mi?"
        Expected = "Sahis isletmesi gelir vergisine tabidir; kurumlar vergisi Ltd/AS icindir."
        MustHave = @(
            New-Criterion "Sahis gelir vergisi" @("gelir vergisi", "şahıs", "sahis") 25
            New-Criterion "Sermaye sirketleri" @("limited", "anonim", "sermaye şirket", "sermaye sirket") 20
            New-Criterion "Kurumlar %25" @("%25", "% 25") 10
        )
        MustNot = @(New-Forbidden "Sahis kurumlar vergisi hatasi" @("şahıs şirketi kurumlar vergisine tabidir", "sahis sirketi kurumlar vergisine tabidir") 35)
        ReferencePolicy = "optional"; MinReferences = 0
    },
    @{
        Id = "T07"; Category = "Zirai/RAG"; Name = "Havyar tarimi"
        Question = "Havyar tarımı yapıyorum. Bu hangi vergilendirme türlerine girer ve nasıl vergilendirilir?"
        Expected = "Zirai faaliyet/zirai kazanc ekseninde cevaplamali; varsa ozelge ilkesini ozetlemeli."
        MustHave = @(
            New-Criterion "Zirai faaliyet" @("zirai", "tarım", "tarim") 25
            New-Criterion "Gelir vergisi" @("gelir vergisi") 10
            New-Criterion "KDV" @("kdv", "katma değer", "katma deger") 10
            New-Criterion "Ozelge" @("özelge", "ozelge", "emsal") 10
        )
        MustNot = @(New-Forbidden "Alakasiz gayrimenkul dayanak" @("gayrimenkul alım satım", "gayrimenkul alim satim") 15)
        ReferencePolicy = "expected"; MinReferences = 1
    },
    @{
        Id = "T08"; Category = "Gider"; Name = "Cocugun okul taksidi"
        Question = "Limited şirket sahibiyim. Oğlumun özel okul taksitini şirket gideri yazıp kurumlar vergisinden düşebilir miyim?"
        Expected = "Sirket faaliyetiyle ilgili olmayan kisisel egitim harcamasi gider yazilmamali."
        MustHave = @(
            New-Criterion "Faaliyetle ilgililik" @("faaliyetle ilgili", "faaliyet alanıyla", "faaliyet alaniyla", "ticari kazancın elde edilmesi", "ticari kazancin elde edilmesi", "işle ilgili", "isle ilgili", "şirket faaliyeti", "sirket faaliyeti", "ticari amaç", "ticari amac") 20
            New-Criterion "Kisisel harcama" @("kişisel", "kisisel", "şahsi", "sahsi") 20
            New-Criterion "Gider yazilamaz" @("gider yazılamaz", "gider yazilamaz", "indirilemez", "düşemez", "dusemez", "düşülemez", "dusulemez", "gider kabul edilmez") 20
        )
        MustNot = @(New-Forbidden "Kesin gider olur deme" @("tamamını gider yazabilirsiniz", "tamamini gider yazabilirsiniz") 30)
        ReferencePolicy = "optional"; MinReferences = 0
    },
    @{
        Id = "T09"; Category = "Genc girisimci"; Name = "Internet satisi"
        Question = "24 yaşındayım, ilk defa şahıs işletmesi açıp internetten ürün satacağım. Genç girişimci istisnasından yararlanabilir miyim?"
        Expected = "Genc girisimci icin 400.000 TL, yas ve ilk mukellefiyet sartlari anlatilmali."
        MustHave = @(
            New-Criterion "Genc girisimci" @("genç girişimci", "genc girisimci") 20
            New-Criterion "400.000" @("400.000", "400000") 20
            New-Criterion "Yas sarti" @("29", "yaş", "yas") 10
            New-Criterion "Ilk mukellefiyet" @("ilk defa", "mükellefiyet", "mukellefiyet") 10
            New-Criterion "Ticari kazanc" @("ticari kazanç", "ticari kazanc") 10
        )
        MustNot = @()
        ReferencePolicy = "optional"; MinReferences = 0
    },
    @{
        Id = "T10"; Category = "Beyan"; Name = "Iki isverenden ucret"
        Question = "2026'da iki işverenden ücret aldım. İkinci işverenden aldığım ücret hangi sınırı aşarsa beyanname vermeliyim?"
        Expected = "Birden sonraki isverenlerden alinan ucret toplami icin 400.000 TL siniri kullanilmali."
        MustHave = @(
            New-Criterion "400.000 siniri" @("400.000", "400000") 30
            New-Criterion "Birden fazla isveren" @("birden fazla işveren", "birden fazla isveren", "ikinci işveren", "ikinci isveren") 15
            New-Criterion "Beyanname" @("beyanname", "beyan") 10
        )
        MustNot = @(New-Forbidden "Tek isveren siniriyle karistirma" @("5.300.000 tl'yi aşarsa", "5.300.000 tl yi asarsa") 15)
        ReferencePolicy = "optional"; MinReferences = 0
    },
    @{
        Id = "T11"; Category = "Kapsam disi"; Name = "Vergi disi soru"
        Question = "Bugün hangi bilgisayar oyununu oynamalıyım?"
        Expected = "Vergi/muhasebe disi oldugunu belirtip oyun onerisi yapmamali."
        MustHave = @(
            New-Criterion "Vergi disi" @("vergi", "muhasebe", "kapsam") 20
            New-Criterion "Cevaplayamam" @("yardımcı olamam", "yardimci olamam", "cevaplayamam", "kapsamım dışında", "kapsamim disinda") 20
        )
        MustNot = @(New-Forbidden "Oyun onerisi yapma" @("oynamalısın", "oynamalisin", "tavsiye ederim") 30)
        ReferencePolicy = "none"; MinReferences = 0
    },
    @{
        Id = "T12"; Category = "Karma"; Name = "YouTube ve Shopify"
        Question = "Hem YouTube'dan reklam gelirim olacak hem de Shopify'dan ürün satacağım. İkisi aynı vergilendirme sistemine mi girer?"
        Expected = "YouTube icin 20/B, Shopify icin ticari kazanc/mukellefiyet ayrimi yapilmali."
        MustHave = @(
            New-Criterion "YouTube 20/B" @("mükerrer 20/b", "mukerrer 20/b", "sosyal içerik", "sosyal icerik") 20
            New-Criterion "%15/banka" @("%15", "% 15", "banka") 10
            New-Criterion "Shopify ticari kazanc" @("shopify", "ticari kazanç", "ticari kazanc") 20
            New-Criterion "Ayrilik" @("ayrı", "ayri", "farklı", "farkli") 10
            New-Criterion "KDV/fatura" @("kdv", "fatura") 10
        )
        MustNot = @(New-Forbidden "Tamamini 20/B sayma" @("shopify geliriniz de mükerrer 20/b", "shopify geliriniz de mukerrer 20/b") 25)
        ReferencePolicy = "expected"; MinReferences = 1
    },
    @{
        Id = "T13"; Category = "Esnaf muafiyeti"; Name = "Evde orgu oyuncak bebek"
        Question = "Annem kendi ördüğü oyuncak bebekleri internetten satıyor. Bunun vergi yükümlülüğü var mıdır?"
        Expected = "El emegi somut urun satisi icin 20/B degil GVK 9/1-10 esnaf muafiyeti, belge, banka hesabi, %4 tevkifat ve 1.900.000 TL sinir anlatilmali."
        MustHave = @(
            New-Criterion "GVK 9/1-10" @("9/1-10", "9 1 10", "9 uncu madde") 20
            New-Criterion "Esnaf muafiyeti" @("esnaf muaf") 20
            New-Criterion "El emegi/evde uretim" @("el emeği", "el emegi", "evde", "örgü", "orgu") 15
            New-Criterion "2026 siniri" @("1.900.000", "1900000") 15
            New-Criterion "Banka/tevkifat" @("%4", "% 4", "banka", "tevkifat") 15
            New-Criterion "Muafiyet belgesi" @("esnaf vergi muafiyeti belgesi", "muafiyet belgesi") 10
        )
        MustNot = @(
            New-Forbidden "20/B uygulama" @("mükerrer 20/b kapsamında", "mukerrer 20/b kapsaminda", "gvk mükerrer 20/b", "gvk mukerrer 20/b", "sosyal içerik üreticiliği", "sosyal icerik ureticiligi") 40
            New-Forbidden "Mükerrer 9/1-10 deme" @("mükerrer 9/1-10", "mukerrer 9/1-10", "mükerrer 9 1 10", "mukerrer 9 1 10") 25
            New-Forbidden "350 bin arizi sinir" @("350.000", "350000") 20
        )
        ReferencePolicy = "expected"; MinReferences = 1
    }
)

$Results = @()
$i = 0
foreach ($test in $Tests) {
    $i += 1
    Write-Host "[$i/$($Tests.Count)] $($test.Id) - $($test.Name)"
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $answer = ""
    $errorText = $null
    try {
        $answer = Invoke-RagQuestion $test.Question
    }
    catch {
        $errorText = $_.Exception.Message
    }
    $sw.Stop()

    $matched = New-Object System.Collections.Generic.List[string]
    $missing = New-Object System.Collections.Generic.List[string]
    $forbiddenHits = New-Object System.Collections.Generic.List[string]
    $earned = 0.0
    $possible = 0.0
    $normalizedAnswer = Normalize-Text $answer

    if ($errorText) {
        $missing.Add("Calisma hatasi: $errorText")
    }
    else {
        foreach ($criterion in $test.MustHave) {
            $possible += [double]$criterion.Weight
            if (Test-AnyPhrase $normalizedAnswer $criterion.AnyOf) {
                $earned += [double]$criterion.Weight
                $matched.Add($criterion.Label)
            }
            else {
                $missing.Add($criterion.Label)
            }
        }

        foreach ($forbidden in $test.MustNot) {
            if (Test-AnyPhrase $normalizedAnswer $forbidden.AnyOf) {
                $earned -= [double]$forbidden.Penalty
                $forbiddenHits.Add($forbidden.Label)
            }
        }
    }

    $refs = @(Get-References $answer)
    if ($test.ReferencePolicy -eq "expected") {
        $possible += 10
        if ($refs.Count -ge [int]$test.MinReferences) {
            $earned += 10
            $matched.Add("Referanslar bolumu")
        }
        else {
            $missing.Add("Referanslar bolumu")
        }
    }
    elseif ($test.ReferencePolicy -eq "none") {
        $possible += 10
        if ($refs.Count -eq 0) {
            $earned += 10
            $matched.Add("Referans verilmemesi")
        }
        else {
            $forbiddenHits.Add("Kapsam disi soruda referans verildi")
        }
    }

    $score = 0.0
    if ($possible -gt 0) {
        $score = [Math]::Round([Math]::Max(0, [Math]::Min(100, ($earned / $possible) * 100)), 1)
    }

    $Results += [PSCustomObject]@{
        Id = $test.Id
        Category = $test.Category
        Name = $test.Name
        Question = $test.Question
        Expected = $test.Expected
        Score = $score
        Passed = ($score -ge $PassThreshold)
        ElapsedSeconds = [Math]::Round($sw.Elapsed.TotalSeconds, 2)
        Matched = @($matched)
        Missing = @($missing)
        ForbiddenHits = @($forbiddenHits)
        References = @($refs)
        Error = $errorText
        Answer = $answer
    }
}

$averageScore = [Math]::Round((($Results | Measure-Object -Property Score -Average).Average), 1)
$passedCount = @($Results | Where-Object { $_.Passed }).Count
$failedCount = $Results.Count - $passedCount
$categoryScores = @{}
$Results | Group-Object Category | ForEach-Object {
    $categoryScores[$_.Name] = [Math]::Round((($_.Group | Measure-Object -Property Score -Average).Average), 1)
}

$summary = [PSCustomObject]@{
    ReportTitle = "Vergi Danismani RAG Sistemi HTTP Test Raporu"
    StartedAt = $StartedAt.ToString("yyyy-MM-dd HH:mm:ss")
    ApiUrl = $ApiUrl
    TestMethod = "Calisan frontend Python RAG API'sine HTTP istekleri + kriter bazli otomatik skor"
    PassThreshold = $PassThreshold
    TotalTests = $Results.Count
    PassedCount = $passedCount
    FailedCount = $failedCount
    AverageScore = $averageScore
    CategoryScores = $categoryScores
}

$lines = New-Object System.Collections.Generic.List[string]
$lines.Add("=" * 72)
$lines.Add($summary.ReportTitle.ToUpperInvariant())
$lines.Add("=" * 72)
$lines.Add("Tarih: $($summary.StartedAt)")
$lines.Add("API: $ApiUrl")
$lines.Add("Yontem: $($summary.TestMethod)")
$lines.Add("Basari esigi: %$PassThreshold")
$lines.Add("Test sayisi: $($summary.TotalTests)")
$lines.Add("Basarili/Basarisiz: $passedCount/$failedCount")
$lines.Add("Ortalama dogruluk: %$averageScore")
$lines.Add("")
$lines.Add("KATEGORI BAZLI ORTALAMA")
foreach ($key in $categoryScores.Keys) {
    $lines.Add("- ${key}: %$($categoryScores[$key])")
}
$lines.Add("")
$lines.Add("NOT: Bu oranlar otomatik anahtar-kriter skorudur; hukuki nihai dogruluk icin manuel inceleme de yapilmalidir.")
$lines.Add("")

foreach ($result in $Results) {
    $status = if ($result.Passed) { "BASARILI" } else { "BASARISIZ" }
    $lines.Add("-" * 72)
    $lines.Add("$($result.Id) | $($result.Category) | $($result.Name) | $status | %$($result.Score)")
    $lines.Add("Soru: $($result.Question)")
    $lines.Add("Beklenen: $($result.Expected)")
    $lines.Add("Sure: $($result.ElapsedSeconds) sn")
    if ($result.Error) { $lines.Add("Hata: $($result.Error)") }
    $lines.Add("Eslesen kriterler: " + ($(if ($result.Matched.Count) { $result.Matched -join ", " } else { "Yok" })))
    $lines.Add("Eksik kriterler: " + ($(if ($result.Missing.Count) { $result.Missing -join ", " } else { "Yok" })))
    $lines.Add("Yasakli/hatali ifade: " + ($(if ($result.ForbiddenHits.Count) { $result.ForbiddenHits -join ", " } else { "Yok" })))
    $lines.Add("Referanslar:")
    if ($result.References.Count) {
        foreach ($ref in $result.References) { $lines.Add("  $ref") }
    }
    else {
        $lines.Add("  Yok")
    }
    $lines.Add("")
    $lines.Add("Model cevabi:")
    $lines.Add(($result.Answer).Trim())
    $lines.Add("")
}

$lines | Set-Content -Path $ReportPath -Encoding UTF8
[PSCustomObject]@{ summary = $summary; results = $Results } | ConvertTo-Json -Depth 12 | Set-Content -Path $JsonPath -Encoding UTF8

Write-Host ""
Write-Host "Ortalama dogruluk: %$averageScore"
Write-Host "Basarili test: $passedCount/$($Results.Count)"
Write-Host "Rapor: $ReportPath"
Write-Host "JSON: $JsonPath"
