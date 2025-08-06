import cv2
import torch
from pathlib import Path
import os

def test_model_on_dataset():
    # Eğitimden çıkan modeli yükleyip test görselleri üzerinde deniyoruz

    try:
        model = torch.hub.load('yolov5', 'custom',
                               path='yolov5/runs/train/exp/weights/best.pt',
                               source='local', force_reload=True)
        model.conf = 0.1
        print(" Model başarıyla yüklendi")
    except Exception as e:
        print(f" Model yüklenirken hata oluştu: {e}")
        return

    # Test görsellerinin bulunduğu klasör
    test_dir = "dataset/train/images"

    if not os.path.exists(test_dir):
        print(f" Belirtilen klasör bulunamadı: {test_dir}")
        return

    # Klasördeki ilk 5 görseli al
    image_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    print(f" Toplam {len(image_files)} görsel bulundu")

    for i, img_file in enumerate(image_files[:5]):
        img_path = os.path.join(test_dir, img_file)
        print(f"\n🔍 Görsel {i+1}: {img_file}")


        img = cv2.imread(img_path)
        if img is None:
            print(" Görsel okunamadı, atlanıyor")
            continue

        # Model ile tespit işlemi yap
        results = model(img)
        detections = results.pandas().xyxy[0]

        print(f"   Toplam tespit: {len(detections)}")
        if not detections.empty:
            print(f"   En yüksek güven skoru: {detections['confidence'].max():.3f}")
            print(f"   Tespit edilen sınıflar: {detections['name'].tolist()}")

        # Tespitleri görsel üzerine çiz
        annotated = results.render()[0].copy()
        cv2.putText(annotated, f"Dosya: {img_file}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated, f"Tespit sayısı: {len(detections)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Sonuçları ekranda göster
        cv2.imshow('Test Sonucu', annotated)

        print("    Görsel gösteriliyor. Devam etmek için bir tuşa basın...")
        cv2.waitKey(0)

    cv2.destroyAllWindows()
    print(" Test işlemi tamamlandı")

if __name__ == "__main__":
    test_model_on_dataset()
