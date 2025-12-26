from collections import deque, Counter
import numpy as np

class NameStabilizer:
    def __init__(self, history_len=10, threshold=0.6):
        self.history = deque(maxlen=history_len)
        self.threshold = threshold

    def update(self, name):
        if not name:
            return "Unknown"

        # 入队
        self.history.append(name)

        if not self.history:
            return "Unknown"

        # 计票
        most_common = Counter(self.history).most_common(1)[0]
        winner_name = most_common[0]
        winner_count = most_common[1]

        # 3. 判定
        required_votes = int(len(self.history) * self.threshold)

        if  winner_count > required_votes:
            return winner_name
        else:
            return "Analyzing..."

    def reset(self):
        self.history.clear()

class BoxStabilizer:
    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.pre_box = None

    def update(self, current_box):
        """
        传入当前帧检测到的 [x1, y1, x2, y2]，返回平滑后的框
        """
        if current_box is None or len(current_box) == 0:
            self.pre_box = None
            return None

        current_box = np.array(current_box, dtype=np.float32)

        # 第一帧提取
        if self.pre_box is None:
            self.pre_box = current_box
            return current_box.astype(int)

        # EMA 平滑
        # 新坐标 = 0.5 * 当前观测值 + 0.5 * 上一帧平滑值
        smoothed_box = self.alpha * current_box + (1 - self.alpha)* self.pre_box

        self.pre_box = smoothed_box

        return smoothed_box.astype(int)