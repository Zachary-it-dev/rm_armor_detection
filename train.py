from ultralytics import YOLO
import torch

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    model = YOLO(r'C:\Users\wxdyd\rm_armor_detection\yolov8n.pt')  # 首次运行会自动下载

    results = model.train(
        data='data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        device=device,
        workers=4,
        patience=20,
        save=True,
        project='runs',
        name='armor_detection',
        exist_ok=True,
        pretrained=True,
        optimizer='auto',
        lr0=0.01,
        augment=True,
    )

    print("训练完成！最佳模型保存在 runs/detect/armor_detection/weights/best.pt")

if __name__ == '__main__':
    main()