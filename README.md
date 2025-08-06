# YOLOv5 Nesne Tanıma Sistemi

Bu proje, YOLOv5 (You Only Look Once v5) derin öğrenme modelini kullanarak gerçek zamanlı nesne tespiti yapan bir Python uygulamasıdır.

## 🎯 Proje Amacı

4 farklı nesne türünü (kulaklık, kulaklık kabı, kalem, telefon) tespit eden bir nesne tanıma sistemi geliştirmek.

## 📋 Özellikler

- ✅ **Gerçek Zamanlı Tespit:** Webcam ile canlı nesne tespiti
- ✅ **Tek Resim Analizi:** Belirtilen resimlerde nesne tespiti
- ✅ **Model Eğitimi:** Özel veri seti ile YOLOv5 eğitimi
- ✅ **Test Sistemi:** Model performans değerlendirmesi
- ✅ **Modüler Yapı:** Yeniden kullanılabilir kod organizasyonu

## 🛠️ Teknolojiler

- **Python 3.8+**
- **PyTorch** - Derin öğrenme framework'ü
- **OpenCV** - Görüntü işleme
- **YOLOv5** - Nesne tespit algoritması
- **Roboflow** - Veri seti hazırlama platformu

## 📁 Proje Yapısı

```
istenen/
├── main.py              # Ana uygulama (webcam + tek resim testi)
├── train_new_model.py   # Model eğitimi
├── test_model.py        # Model testi
├── library.py           # Yardımcı kütüphane
├── dataset/             # Veri seti
│   ├── data.yaml        # Veri seti konfigürasyonu
│   ├── train/           # Eğitim verileri
│   ├── valid/           # Doğrulama verileri
│   └── test/            # Test verileri
└── yolov5/              # YOLOv5 framework'ü
```

## 🚀 Kurulum

### 1. Gereksinimler

```bash
pip install torch torchvision
pip install opencv-python
pip install pandas
pip install matplotlib
```

### 2. YOLOv5 Kurulumu

```bash
git clone https://github.com/ultralytics/yolov5
cd yolov5
pip install -r requirements.txt
```

### 3. Veri Seti Hazırlama

Veri seti Roboflow platformundan alınmıştır:
- **4 sınıf:** kulaklık, kulaklık kabı, kalem, telefon
- **Toplam resim:** 127 adet
- **Bölümler:** Train (111), Valid (11), Test (5)

## 📖 Kullanım

### 1. Model Eğitimi

```bash
python train_new_model.py
```

**Eğitim Parametreleri:**
- Epochs: 50
- Batch Size: 16
- Resim Boyutu: 640x640
- Başlangıç Ağırlığı: yolov5s.pt

### 2. Gerçek Zamanlı Tespit

```bash
python main.py
# Seçenek 1'i seçin
```

### 3. Tek Resim Testi

```bash
python main.py
# Seçenek 2'yi seçin
```

### 4. Model Testi

```bash
python test_model.py
```

## 📊 Sonuçlar

### Tespit Örnekleri

Proje başarıyla aşağıdaki nesneleri tespit edebilmektedir:

- **Kulaklık:** %81 güven skoru
- **Kulaklık Kabı:** %73 güven skoru  
- **Kalem:** %71 güven skoru
- **Telefon:** %78 güven skoru

### Ekran Görüntüleri

Proje çıktıları `resimler/` klasöründe bulunmaktadır:
- Gerçek zamanlı tespit örnekleri
- Test sonuçları
- Model performans görselleri

## 🔧 Konfigürasyon

### Model Ayarları

`main.py` dosyasında model parametrelerini değiştirebilirsiniz:

```python
setattr(self.model, 'conf', 0.50)  # Güven eşiği
setattr(self.model, 'iou', 0.45)   # NMS eşiği
```

### Veri Seti Konfigürasyonu

`dataset/data.yaml` dosyasında veri seti ayarları:

```yaml
train: ../dataset/train/images
val: ../dataset/valid/images
test: ../dataset/test/images
nc: 4
names: ['kulaklik', 'kulaklik kabi', 'pen', 'telefon']
```

## 📝 Staj Defteri İçin Önemli Noktalar

### Öğrenilen Kavramlar

1. **Derin Öğrenme:** YOLOv5 modeli ile nesne tespiti
2. **Veri Seti Yönetimi:** Roboflow ile veri hazırlama
3. **Model Eğitimi:** Transfer learning ve fine-tuning
4. **Gerçek Zamanlı İşleme:** OpenCV ile video akışı
5. **Performans Değerlendirmesi:** Güven skorları ve metrikler

### Geliştirilen Beceriler

- Python programlama
- PyTorch framework kullanımı
- OpenCV ile görüntü işleme
- Git versiyon kontrolü
- Proje dokümantasyonu

## 🤝 Katkıda Bulunma

1. Fork yapın
2. Feature branch oluşturun (`git checkout -b feature/AmazingFeature`)
3. Commit yapın (`git commit -m 'Add some AmazingFeature'`)
4. Push yapın (`git push origin feature/AmazingFeature`)
5. Pull Request açın

## 📄 Lisans

Bu proje MIT lisansı altında lisanslanmıştır.

## 👨‍💻 Geliştirici

**Staj Projesi** - YOLOv5 ile Nesne Tanıma Sistemi

---

⭐ Bu projeyi beğendiyseniz yıldız vermeyi unutmayın! 