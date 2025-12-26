from ultralytics import YOLO
from config import settings


class FaceDetector:
    def __init__(self):
        """初始化：加载模型"""
        print(f"正在加载模型: {settings.MODEL_PATH} 到 {settings.DEVICE}...")
        self.model = YOLO(settings.MODEL_PATH)

    def detect(self, frame):
        """
        执行推理
        :param frame: 原始图像
        :return: 推理结果
        """
        # stream=True 对于视频流可以减少内存累积
        results = self.model(frame, device=settings.DEVICE, conf=settings.CONF_THRESHOLD, verbose=False)

        detections = []

        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])

            detections.append({
                'box' : [x1, y1, x2, y2],
                'conf' : conf,
                'name' : 'unknown'
            })

        return detections