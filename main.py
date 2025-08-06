import cv2
import torch
import numpy as np
from pathlib import Path


class YOLOv5Detector:
    def __init__(self, model_path='yolov5/runs/train/exp/weights/best.pt'):
        # YOLOv5 modelini başlat
        self.model_path = model_path
        self.model = None
        self.load_model()

    def load_model(self):
        # Eğitilmiş modeli yükle
        try:
            self.model = torch.hub.load('yolov5', 'custom',
                                        path=self.model_path,
                                        source='local', force_reload=True)
            print(f"Model yüklendi: {self.model_path}")
            setattr(self.model, 'conf', 0.50)  # Güven eşiği
            setattr(self.model, 'iou', 0.45)  # NMS eşiği
        except Exception as e:
            print(f"Model yüklenemedi: {e}")
            print("Model yolunu kontrol edin veya eğitimi tamamlayın.")
            self.model = None

    def detect(self, frame):
        # Karedeki nesneleri tespit et
        if self.model is None:
            cv2.putText(frame, "Model yuklenmedi!", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            return frame

        results = self.model(frame)  # type: ignore
        annotated_frame = results.render()[0].copy()

        detections = results.pandas().xyxy[0]
        num_detections = len(detections)
        max_conf = detections['confidence'].max() if not detections.empty else 0

        cv2.putText(annotated_frame, f"Tespit edilen: {num_detections}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Max Guven: {max_conf:.2f}",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

        return annotated_frame


def main():
    print("YOLOv5 Webcam Nesne Tespiti Başlatılıyor...")

    detector = YOLOv5Detector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Kamera açılamadı!")
        return

    print("Çıkmak için 'q' tuşuna basın")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Görüntü alınamadı!")
            break

        detected_frame = detector.detect(frame)
        cv2.imshow('YOLOv5 - Nesne Tespiti (q: Çıkış)', detected_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Program sonlandırıldı")


def test_single_image(image_path='dataset/train/images/1.jpg'):
    detector = YOLOv5Detector()

    if detector.model is None:
        print("Model yüklenemedi!")
        return

    img = cv2.imread(image_path)
    if img is None:
        print(f"Resim bulunamadı: {image_path}")
        return

    result = detector.detect(img)
    cv2.imshow('Test Sonucu', result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("YOLOv5 Nesne Tespiti Programı")
    print("-" * 40)

    choice = input("1: Webcam Tespiti\n2: Tek Resim Testi\nSeçiminiz (1/2): ")

    if choice == "1":
        main()
    elif choice == "2":
        test_single_image()
    else:
        print("Geçersiz seçim!")
