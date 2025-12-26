import torch
import os

# 设备配置
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 模型配置
current_file_path = os.path.abspath(__file__)
BASE_DIR = os.path.dirname(os.path.dirname(current_file_path))
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'yolov8n-face.pt')  # 后面我们会换成专门的人脸模型
CONF_THRESHOLD = 0.5       # 置信度阈值：低于 50% 的认为是干扰，不显示

# 摄像头配置
CAMERA_ID = 0

# 窗口设置
WINDOW_NAME = "YOLOv8 Face Detection System"
WINDOW_WIDTH = 1280  # 默认显示宽度
WINDOW_HEIGHT = 720  # 默认显示高度

# MySQL 配置
DB_CONFIG = {
    'host': 'localhost',
    'port': 3306,
    'user': 'root',
    'password': 'password',
    'db': 'yolo_face_db',
    'charset': 'utf8mb4'
}
print("Torch Version:", torch.__version__)
print("CUDA Version:", torch.version.cuda)
print(torch.cuda.is_available())