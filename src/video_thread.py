import cv2
import numpy as np
import time  # 引入 time 模块
from PyQt5.QtCore import QThread, pyqtSignal, QMutex
from config import settings
from src.detector import FaceDetector
from src.recognizer import FaceRecognizer
from src.visualizer import Visualizer
from src.stabilizer import NameStabilizer, BoxStabilizer

class VideoThread(QThread):
    # 信号定义：(原始图, 画框图, 数据列表)
    change_pixmap_signal = pyqtSignal(np.ndarray, np.ndarray, list)

    def __init__(self):
        super().__init__()
        self._run_flag = True

        self.mutex = QMutex()

        # 初始化 AI 模型
        self.detector = FaceDetector()
        self.recognizer = FaceRecognizer()
        self.visualizer = Visualizer()

        # 初始化防抖器
        self.name_stabilizer = NameStabilizer(history_len=10, threshold=0.6)
        self.box_stabilizer = BoxStabilizer(alpha=0.5)

    def run(self):
        cap = cv2.VideoCapture(settings.CAMERA_ID)

        # 设置合理的 FPS 限制 (例如 30 FPS -> 每次循环约 33ms)
        target_fps = 30
        frame_time = 1.0 / target_fps

        while self._run_flag:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            self.mutex.lock()
            try:
                # 必须转连续内存，否则 detector 会崩
                frame = np.ascontiguousarray(frame)
                detections = self.detector.detect(frame)
                # raw_frame = frame.copy()

                # --- 处理防抖逻辑 ---
                final_detections = []


                if not detections:
                    self.box_stabilizer.pre_box = None

                if detections:

                    primary_face = detections[0]
                    raw_box = primary_face['box']

                    x1, y1, x2, y2 = raw_box
                    h, w, _ = frame.shape
                    x1, y1 = max(0, int(x1)), max(0, int(y1))
                    x2, y2 = min(w, int(x2)), min(h, int(y2))
                    face_crop = frame[y1:y2, x1:x2]

                    raw_name = "Unknown"
                    if face_crop.size > 0:
                        raw_name = self.recognizer.recognize(face_crop)

                    stable_name = self.name_stabilizer.update(raw_name)
                    stable_box = self.box_stabilizer.update(raw_box)

                    # 更新
                    primary_face['name'] = stable_name
                    primary_face['box'] = stable_box

                    final_detections.append(primary_face)

            except Exception as e:
                print(f"[Thread Error] {e}")
                final_detections = []
            finally:
                # 【核心 3】解锁
                self.mutex.unlock()

            # 3. 绘制
            annotated_frame = self.visualizer.draw(frame, final_detections)
            # 4. 发送信号
            self.change_pixmap_signal.emit(frame, annotated_frame, final_detections)

            # 核心限速逻辑
            process_time = time.time() - start_time
            if process_time < frame_time:
                time.sleep(frame_time - process_time)

        cap.release()

    def stop(self):
        self._run_flag = False
        self.wait()