# 🌑 Ay Rover Otonom Navigasyon Sistemi (Lunar Traversability & Pathfinding)

Türkiye Uzay Ajansı (TUA) Ay Misyonu konsepti kapsamında, Ay'a gönderilecek insansız kara aracının (Rover) yüzeyde güvenle ilerleyebilmesi için geliştirilmiş **Multimodal Sensör Füzyonu ve Otonom Navigasyon** sistemidir.

Proje, standart A* (A-Star) algoritmasını çok öteye taşıyarak sadece yüzey eğimini değil, **zeminin fiziksel kalitesini, pudra tozuna batma riskini ve radar mikrodalga gerisaçılımını** eş zamanlı analiz eder. NASA'nın gerçek LRO (Lunar Reconnaissance Orbiter) uydu veritabanı (GeoTIFF) dosyalarını kullanarak coğrafi matris eşleşmesi yapar.

---

## 🚀 4 Katmanlı Multimodal Risk Haritası

Klasik algoritmalar sadece Yükseklik Modeli (DEM) kullanır. Bu sistem ise 4 farklı sensörü üst üste (Bounding Box ile hizalayarak) işler:

1. **Yükseklik & Eğim (LRO LOLA DEM - 128 PPD):** 
   Yüzeyin devrilme limitleri analiz edilir. 45° ve üstü eğimler matematiksel olarak "Kesinlikle Geçilemez (Risk = 1.0)" olarak mühürlenir.
2. **Yüzey Pürüzlülüğü (LRO Mini-RF CPR):** 
   Mikrodalga radar saçılımıyla zemin altı pürüzleri ve krater içi buzulları sezer. Rover'ın süspansiyon sistemini korur.
3. **Zemin Sertliği / Termal İnersiya (LRO Diviner Gece Sıcaklığı):** 
   *En kritik katman.* Pudra formundaki ince ay tozu (regolit) ısıyı çok hızlı kaybeder. Sistem yüzeyin geceki soğuma hızını baz alarak "tekerleğin kuma batma" riskini (Rover Yutu-Tragedyası) önceden tahmin eder ve rotayı solid (katı) zeminlere çeker.
4. **Kaya Yoğunluğu (LRO Diviner Rock Abundance):** 
   Görsel spektrumda seçilemeyen 1 metreden büyük, tekerleği sıkıştırabilecek kayalık arazileri atlar.

---

## 🛠️ Kurulum Gereksinimleri

Proje saf **Python** ile yazılmıştır. Ağır coğrafi verileri işlemek için `rasterio` ve optimizasyon için `scipy`/`numpy` kütüphanelerinden güç alır.

```bash
# Gerekli kütüphanelerin yüklenmesi
pip install numpy scipy matplotlib rasterio
```

---

## 🎯 Kullanım

### 1. Simülasyon Modu (NASA Verisi Olmadan)
Eğer devasa .tif dosyalarını indirmek istemiyorsanız kod, kendi içerisinde Fraktal Matematik kullanarak yapay bir ay arazi simülasyonu çalıştırabilir.

```bash
python lunar_nav.py --size 400 --interactive
```

### 2. %100 Orijinal NASA Sensörleriyle Otonom Görev (Önerilen)
LRO veri setlerini aynı dizine ekledikten sonra (Örn: LRO DEM, Diviner Rock, vb.), sistemi gerçek uydu görüntüleri üzerinden çalıştırabilirsiniz. `--interactive` parametresi sayesinde karşınıza çıkan risk haritası üzerinden **fareniz ile Başlangıç ve Hedef noktalarını tıklayarak** verebilirsiniz.

```bash
python lunar_nav.py \
  --real-data \
  --dem LRO_LOLA_DEM_Global_128ppd_v04.tif \
  --cpr LRO_MiniRF_CPR_Gray_Global_128ppd.tif \
  --ti temp_avg_hour/temp_avg_hour02.tif \
  --ra Diviner_avg_RockAbundance.tif \
  --interactive \
  --size 800
```

> **Not:** Sistem, büyük dosyaların tamamını RAM'e yükleyip bilgisayarı çökertmek yerine, Rasterio Window modülünü kullanarak verilerin sadece *gerekli bölgelerini* aynı enlem-boylam (BBOX) sınırlarına göre kırpar ve senkronize eder.

---

## 📊 Çıktı ve Raporlama (Dashboard)
Sistem çalıştıktan sonra uzay ajanslarındaki veri kontrol panellerine (HUD) benzer bir dashboard `.png` çıktısı üretir. Ayrıca rota ile detaylı navigasyon istatistiklerini (Toplam mesafe, Güvenli adım oranı, vb.) hesaplayıp **`stats.json`** dosyasına aktararak dış sistemler (örn: ROS) tarafından okunmaya hazır bırakır.

## ⚖️ Lisans ve Kullanım
Bu proje, insansız uzay araştırmaları için akademik/savunma konsept projesi olarak hazırlanmıştır. Kullanılan uydu haritaları PDS Geosciences (NASA) açık verileridir.
