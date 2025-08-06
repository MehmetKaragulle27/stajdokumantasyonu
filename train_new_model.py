import os
import subprocess
import sys

def train_yolo_model():
    # YOLOv5 modelini yeni veri setiyle eğitir
    print("YOLOv5 model eğitimi başlatılıyor")
    print("=" * 50)

    yolo_dir = "yolov5"
    if not os.path.exists(yolo_dir):
        print("yolov5 klasörü bulunamadı")
        return False

    data_file = "dataset/data.yaml"
    if not os.path.exists(data_file):
        print("data.yaml dosyası eksik")
        return False

    print("Gerekli dosyalar kontrol edildi")

    params = [
        "python", "train.py",
        "--img", "640",
        "--batch", "16",
        "--epochs", "50",
        "--data", "../dataset/data.yaml",
        "--weights", "yolov5s.pt"
    ]

    print("Eğitim parametreleri:")
    print("  Görsel boyutu: 640x640")
    print("  Batch size: 16")
    print("  Epochs: 50")
    print("  Dataset: ../dataset/data.yaml")
    print("  Başlangıç ağırlığı: yolov5s.pt")
    print()

    original_dir = os.getcwd()

    try:
        os.chdir(yolo_dir)
        print(f"Çalışma dizini: {os.getcwd()}")
        print("Eğitim başlatılıyor")
        print("-" * 50)

        process = subprocess.Popen(
            params,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True
        )

        if process.stdout:
            for line in process.stdout:
                print(line.strip())

        return_code = process.wait()

        if return_code == 0:
            print("\nEğitim tamamlandı")
            print("Model dosyası: runs/train/exp/weights/best.pt")
            return True
        else:
            print(f"\nEğitim sırasında hata oluştu. Kod: {return_code}")
            return False

    except Exception as e:
        print(f"Hata oluştu: {e}")
        return False

    finally:
        os.chdir(original_dir)

def check_training_status():
    # Eğitimin tamamlanıp tamamlanmadığını kontrol eder
    model_path = "yolov5/runs/train/exp/weights/best.pt"

    if os.path.exists(model_path):
        size = os.path.getsize(model_path) / (1024 * 1024)
        print(f"Model bulundu: {model_path}")
        print(f"Boyut: {size:.1f} MB")
        return True
    else:
        print("Model henüz eğitilmemiş")
        return False

if __name__ == "__main__":
    print("YOLOv5 Eğitim Aracı")
    print("=" * 30)

    if check_training_status():
        choice = input("\nZaten eğitilmiş model var. Yeniden eğitmek ister misiniz? (y/n): ")
        if choice.lower() != 'y':
            print("Eğitim iptal edildi")
            sys.exit()

    success = train_yolo_model()

    if success:
        print("\n" + "=" * 50)
        print("Eğitim başarıyla tamamlandı")
        print("=" * 50)
        print("Model yolu: yolov5/runs/train/exp/weights/best.pt")
        print("main.py dosyasındaki model yolunu güncellemeyi unutmayın")
    else:
        print("\nEğitim başarısız oldu")
        print("Hata mesajlarını kontrol edin")
