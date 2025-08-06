import cv2
import torch
import os
from pathlib import Path

def check_model_exists(model_path='yolov5/runs/train/exp/weights/best.pt'):
    # Model dosyasının varlığını kontrol eder
    return os.path.exists(model_path)

def load_yolo_model(model_path='yolov5/runs/train/exp/weights/best.pt'):
    # YOLOv5 modelini yükler
    if not check_model_exists(model_path):
        print(f"Model bulunamadı: {model_path}")
        print("Model eğitimi tamamlanmamış olabilir.")
        return None

    try:
        model = torch.hub.load('yolov5', 'custom',
                               path=model_path,
                               source='local',
                               force_reload=True)
        setattr(model, 'conf', 0.15)
        setattr(model, 'iou', 0.45)
        print(f"Model yüklendi: {model_path}")
        return model
    except Exception as e:
        print(f"Model yüklenemedi: {e}")
        return None

def detect_objects_in_image(model, image_path):
    # Verilen görselde nesne tespiti yapar
    if model is None:
        print("Model hazır değil.")
        return None, None

    img = cv2.imread(image_path)
    if img is None:
        print(f"Görsel bulunamadı: {image_path}")
        return None, None

    results = model(img)
    detections = results.pandas().xyxy[0]
    annotated_img = results.render()[0]

    return annotated_img, detections

def start_webcam_detection(model_path='yolov5/runs/train/exp/weights/best.pt'):
    # Webcam üzerinden gerçek zamanlı tespit başlatır
    model = load_yolo_model(model_path)
    if model is None:
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Kamera açılamadı.")
        return

    print("Webcam başlatıldı. Çıkmak için 'q' tuşuna basın.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame)  # type: ignore
            annotated_frame = results.render()[0]
            cv2.imshow('YOLOv5 Nesne Tespiti', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        print("İşlem durduruldu.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

def get_training_status():
    # Modelin eğitilip eğitilmediğini kontrol eder
    model_path = 'yolov5/runs/train/exp/weights/best.pt'

    status = {
        'model_exists': check_model_exists(model_path),
        'model_path': model_path,
        'training_completed': False
    }

    if status['model_exists']:
        try:
            model_size = os.path.getsize(model_path)
            status['model_size_mb'] = round(model_size / (1024 * 1024), 2)
            status['training_completed'] = model_size > 1_000_000
        except:
            pass

    return status

if __name__ == "__main__":
    print("YOLOv5 Yardımcı Kütüphane")
    print("-" * 30)

    status = get_training_status()
    print(f"Model var mı: {status['model_exists']}")
    print(f"Eğitim tamamlandı mı: {status['training_completed']}")

    if status['model_exists']:
        print(f"Model boyutu: {status.get('model_size_mb', 'Bilinmiyor')} MB")
        choice = input("Webcam testi başlatılsın mı? (y/n): ")
        if choice.lower() == 'y':
            start_webcam_detection()
    else:
        print("Model eğitimi henüz tamamlanmamış.")
