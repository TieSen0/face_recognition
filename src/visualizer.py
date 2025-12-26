import cv2


class Visualizer:
    def draw(self, frame, detections):
        """
        :param frame: 原始图片
        :param detections: detector.py 返回的列表
        :return: 画好框的图片
        """
        # 复制一份，不污染原图
        canvas = frame.copy()

        for data in detections:
            x1, y1, x2, y2 = data['box']
            name = data['name']
            conf = data['conf']

            # 1. 画矩形框 (绿色, 线宽2)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # 2. 准备标签文字
            label = f"{name} {conf:.2f}"

            # 3. 画文字背景 (为了看清楚)
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(canvas, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)

            # 4. 写文字 (白色)
            cv2.putText(canvas, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        return canvas