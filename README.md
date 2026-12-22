# MNIST | Açıklama doğrulama · 12. hafta

Bir model değerlendiricisi, seçilen pikseller korunurken diğerlerinin değişmesiyle tahminin değişip değişmeyeceğini sınayabilir. Bu çalışma Form 3'teki T1–T4 için bir araştırma prototipidir. Ekip içi protokol onayı henüz belgelenmedi.

## Deney protokolü

- T1 (1–4) ve T2 (3–8). PyTorch CPU, tohum 17, standart MNIST eğitim/test ayrımı 60000/10000. 784 → 48 ReLU → 10, Adam 0.003, 6 tur, 256 örnek. Eğitimden sonra ağırlıklar 1/1024 adımına yuvarlandı. Dondurulan tamsayı ağ testte 9651/10000 doğru (%96,51). Testten sıra ile ilk 50 doğru örnek seçildi. Bu seçim tüm popülasyonu temsil etmeyebilir.
- T3 (6–14). Piksel indisleri satır sıralı ve sıfır tabanlı. S kümesinde x'=x, dışında x' ∈ [max(0,x−26), min(255,x+26)]. Normalize yarıçap 26/255. Her rakip k için logit(y)−logit(k)>0 yeterlidir. İlk katmanda her çarpımın uç değerlerini topla, ReLU uygula, çıkışta ağırlık farklarıyla her marjı aşağıdan sınırla. Pozitif alt sınırlar tüm kutuyu kapsar. Tamsayı ölçeği 255×1024². audit.py sınırları altında ara toplamlar int64 aralığında kalır (gizli <2,1×10⁹, marj <2,1×10¹⁵).
- FAME'den esinlenen IBP-delete tüm pikseller sabitken başlar. Mutlak hedef logit gradyanı küçükten büyüğe gidilir. Pikseli serbest bırakınca sertifika korunuyorsa değişiklik kalıcıdır. Kutu genişledikçe IBP alt sınırı artamaz. Sonuç bu sınama için indirgenemez, gerçek en küçük küme garantisi yoktur. Özel aralık doğrulayıcısı kullanıldı. FAME'in özgün LiRPA uygulaması ve VeriX+ henüz entegre edilmedi. T3 için yayın yöntemi tekrarının doğrulanması açık.
- T4 (11–18). Aynı görüntüde aynı bütçeyle en yüksek mutlak gradyanlı pikseller tutulur. Eşitlikte büyük indeks önce gelir. Ek 32 piksel deneyi ayrı raporlanır. Sınır yetmezse rakip marj gradyanı yönünde kutu içinde somut giriş denenir. Yalnız değişen tahmin karşı örnektir. Diğer sonuçlar ve olası zaman aşımı belirsizdir. Bu pilotta zaman sınırı yoktur.

| Yöntem | Ortalama sabit piksel | Doğrulandı | Karşı örnek | Belirsiz |
|---|---:|---:|---:|---:|
| IBP-delete |606,6|50|0|0|
| Saliency eş bütçe |606,6|2|0|48|
| Saliency ilk 32 |32|0|50|0|

Eş bütçede 36 ve 49 doğrulandı. Görüntü 0 için 634 pikselde saliency belirsiz kaldı. İlk 32 sabitken 7 tahmini 8 oldu. results.csv içinde witness_hex değişmiş 784 baytlık görüntüdür. generate_s seçim süresini (arama dahil), verify_s son kontrolü saniye olarak verir. margin en düşük ölçekli alt sınırdır.

## Tekrar çalıştırma

Windows, Python 3.12.8. İlk kullanımda torchvision MNIST indirir. pilot.py CSV'yi yeniler. Yeniden eğitim için ayrı kopyada python model.py --train kullanın. Farklı donanımda süre ve eğitim değişebilir.

    python -m pip install -r requirements.txt
    python model.py --index 0
    python audit.py
    python pilot.py
    python audit.py

model.npz SHA256 23113518533BE9C440CD0D1E9D02B4594FFD378254565310BBAC17D6FE31906E

## Literatür ve kalan kapsam

1. [Wu vd., VeriX+](https://doi.org/10.1609/aaai.v40i42.40900) kompakt açıklama aramasında boyut ve süre için referans.
2. [Bassan vd., ICML 2025](https://proceedings.mlr.press/v267/) soyutlama ve iyileştirmeyle doğrulama maliyetini ele alır. Aynı modelde ikinci yöntem adayı.
3. [FAME](https://arxiv.org/abs/2603.10661) soyut minimaliteyi temel alır. Burada basit aralık sınırları bağımlılıkları kaybettiğinden çok piksel gerekebilir.
4. [TorchLean](https://arxiv.org/abs/2602.22631) bağımsız Lean denetimi için koşullu uzantıdır.
5. Zhou vd., SoundnessBench, TMLR 2025. Doğrulayıcı hataları riski nedeniyle tanıklar yeniden çalıştırılır. audit.py aynı sınır kodunu kullandığından bağımsız ispat değildir.

İlk ağ erişimi engellendi, izinli indirme başarılı oldu. Harici çözücü kurulumu denenmedi. T5 yayın kıyası için mimari, yarıçap, örnekler ve donanım eşleştirilmeli. GTSRB, Lean ve dönem sonu sunumu bu teslimin dışında.
