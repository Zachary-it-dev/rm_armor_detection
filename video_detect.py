import cv2
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/armor_detection/weights/best.pt')

# 输入视频路径（改成你自己的视频文件路径）
video_path = 'C:/Users/wxdyd/Desktop/test3.mp4'   # 举例，请修改
cap = cv2.VideoCapture(video_path)

# 获取视频信息用于保存结果
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output_video.avi', cv2.VideoWriter_fourcc(*'XVID'), fps, (width, height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO 检测
    results = model(frame)
    annotated = results[0].plot()

    # 保存帧到输出视频
    out.write(annotated)

    # 显示结果
    cv2.imshow('Video Detection', annotated)

    # 按 q 退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("视频检测完成，结果已保存为 output_video.avi")