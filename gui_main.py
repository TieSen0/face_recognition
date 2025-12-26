import sys
import os

# --- 防止库冲突 ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QWidget, QLabel, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLineEdit, QMessageBox, QFileDialog, QGroupBox, QInputDialog)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt

from src.video_thread import VideoThread
from src.detector import FaceDetector

class App(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("YOLO Face Recognition System (CUDA)")
        self.resize(1200, 800)

        self.current_raw_frame = None
        self.current_detections = []

        self.init_ui()

        self.thread = VideoThread()
        self.thread.change_pixmap_signal.connect(self.update_image)
        self.thread.start()

    def init_ui(self):
        # 显示区
        self.image_label = QLabel(self)
        self.image_label.resize(1280, 720)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("background-color: black;")

        # 控制栏
        group_live = QGroupBox("实时操作 / Live Action")
        layout_live = QHBoxLayout()

        # 输入框
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("请输入姓名 (按 R 聚焦, 按回车注册)")
        self.name_input.setFixedHeight(40)
        self.name_input.setStyleSheet("font-size: 14px; padding: 5px;")
        # 【功能】回车直接注册
        self.name_input.returnPressed.connect(self.register_face)

        # 注册按钮
        btn_reg = QPushButton("注册 / Register")
        btn_reg.setFixedHeight(35)
        btn_reg.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; border-radius: 5px;")
        btn_reg.clicked.connect(self.register_face)

        # 删除按钮
        btn_del = QPushButton("删除 / Delete")
        btn_del.setFixedHeight(35)
        btn_del.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; border-radius: 5px;")
        btn_del.clicked.connect(self.delete_face)

        layout_live.addWidget(self.name_input)
        layout_live.addWidget(btn_reg)
        layout_live.addWidget(btn_del)
        group_live.setLayout(layout_live)

        # 数据管理区域
        group_data = QGroupBox("数据管理")
        layout_data = QHBoxLayout()

        # 修改按钮
        btn_rename = QPushButton("修改 / rename")
        btn_rename.setFixedHeight(35)
        btn_rename.setStyleSheet("background-color: ")
        btn_rename.clicked.connect(self.modify_user_name)

        # 清空按钮
        btn_clear = QPushButton("清空 / Clear")
        btn_clear.setFixedHeight(35)
        btn_clear.setStyleSheet("background-color: ")
        btn_clear.clicked.connect(self.clear_face)

        layout_data.addWidget(btn_rename)
        layout_data.addWidget(btn_clear)
        group_data.setLayout(layout_data)

        # 离线
        group_offline = QGroupBox("离线导入 / Offline Import")
        layout_offline = QHBoxLayout()

        # 单张导入按钮
        btn_import_one = QPushButton("单张导入 / Register")
        btn_import_one.setFixedHeight(35)
        btn_import_one.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; border-radius: 5px;")
        btn_import_one.clicked.connect(self.import_single_image)

        # 批量导入按钮
        btn_import_batch = QPushButton("批量导入 / Register")
        btn_import_batch.setFixedHeight(35)
        btn_import_batch.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; border-radius: 5px;")
        btn_import_batch.clicked.connect(self.import_batch_image)

        layout_offline.addWidget(btn_import_one)
        layout_offline.addWidget(btn_import_batch)
        group_offline.setLayout(layout_offline)


        control_layout = QVBoxLayout()
        control_layout.addWidget(group_live, 2)
        control_layout.addWidget(group_data, 1)
        control_layout.addWidget(group_offline, 1)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.image_label)
        main_layout.addLayout(control_layout)

        self.setLayout(main_layout)

    # 读取图片
    def read_image_safe(self, path):
        try:
            # cv2.imread 不支持中文路径，改用 imdecode
            img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), -1)
            return img
        except Exception as e:
            return None

    def process_static_image(self, img, name):
        # 自动边框修复 + 通道修正
        if img is None:
            return False

        h, w = img.shape[:2]
        print(f"正在处理: {name}")
        print(f"原始尺寸: {w}x{h}")

        #  1. 检查通道数 (PNG 透明图修复) 
        if len(img.shape) == 3 and img.shape[2] == 4:
            print("发现 PNG 透明通道，转为 BGR...")
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        #  2. 尺寸过大保护 
        if w > 1920:
            scale = 1920 / w
            new_w, new_h = 1920, int(h * scale)
            img = cv2.resize(img, (new_w, new_h))

        # 内存对齐
        img = np.ascontiguousarray(img)

        self.thread.mutex.lock()
        try:
            # 第 1 次尝试：直接检测
            print("--- [DEBUG] 第 1 次尝试检测...")
            detections = self.thread.detector.detect(img)

            # 第 2 次尝试：加边框重试 (针对证件照)
            if len(detections) == 0:
                print("未检测到人脸，可能是脸太大/太靠边。尝试添加边框重试...")

                # 上下左右各加 150 像素的灰色边框 [114, 114, 114] 是 YOLO 训练时的默认背景色
                pad_size = 150
                img_padded = cv2.copyMakeBorder(
                    img,
                    pad_size, pad_size, pad_size, pad_size,
                    cv2.BORDER_CONSTANT,
                    value=[114, 114, 114]
                )

                # 对加了边框的图进行检测
                detections_retry = self.thread.detector.detect(img_padded)

                if len(detections_retry) > 0:
                    print(f"--- [DEBUG] ✅ 边框重试成功！检测到 {len(detections_retry)} 张脸")
                    # 【关键】如果重试成功，我们后续就使用这张“加了边框的图”来抠图
                    # 因为检测出的坐标是基于加框图的，必须配套使用
                    detections = detections_retry
                    img = img_padded
                else:
                    print("边框重试依然失败。")

        except Exception as e:
            print(f"检测过程崩溃: {e}")
            detections = []
        finally:
            self.thread.mutex.lock()

        if not detections:
            print("最终结果：未检测到人脸")
            return False

        # 取最大的一张脸
        data = detections[0]
        x1, y1, x2, y2 = data['box']
        h, w, _ = img.shape  # 注意：这里的 img 可能是加了边框后的图
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w, int(x2)), min(h, int(y2))

        face_crop = img[y1:y2, x1:x2]

        if face_crop.size == 0:
            print("裁剪大小为 0")
            return False

        # 注册
        return self.thread.recognizer.register_face(face_crop, name)

    # 单张导入
    def import_single_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.png *.jpeg *.bmp)")
        if not file_path:
            return

        # 弹窗询问名字（默认使用文件名）
        default_name = os.path.splitext(os.path.basename(file_path))[0]

        img = self.read_image_safe(file_path)

        if img is None:
            QMessageBox.warning(self, "错误", "无法读取图片")
            return

        if self.process_static_image(img, default_name):
            QMessageBox.information(self, "成功", f"用户 [{default_name}] 导入成功！")
        else:
            QMessageBox.warning(self, "错误", "未检测到人脸")

    def import_batch_image(self):
        folder_path, _ = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if folder_path is None:
            return

        confirm = QMessageBox.question(self, "确认", f"将使用 [文件名] 作为人名进行注册。\n确定要扫描文件夹吗？", QMessageBox.Yes | QMessageBox.No)
        if confirm != QMessageBox.Yes:
            return

        valid_exts = ["jpg", "jpeg", "png", "webp", ".bmp"]
        success_count = 0
        fail_count = 0

        files = [f for f in os.listdir(folder_path) if os.path.splitext(f)[1].lower() in valid_exts]

        if not files:
            QMessageBox.warning(self, "提示", "文件夹里没有图片")
            return

        process = QMessageBox(self)
        process.setWindowTitle("正在处理")
        process.setText("<UNK>")
        process.setStandardButtons(QMessageBox.NoButton)
        process.show()
        QApplication.processEvents()

        for file_name in files:
            name = os.path.splitext(file_name)[0]
            path = os.path.join(folder_path, file_name)

            img = self.read_image_safe(path)
            if self.process_static_image(img, name):
                success_count += 1
                print(f"[Import] Success: {name}")
            else:
                fail_count += 1
                print(f"[Import] Failed: {name}")

        process.close()
        QMessageBox.information(self, "完成", f"批量导入结束！\n成功: {success_count}\n失败: {fail_count}")

    #  键盘事件监听 
    def keyPressEvent(self, event):
        # 1. 如果正在输入框打字
        if self.name_input.hasFocus():
            if event.key() == Qt.Key_Escape:  # 打字时按 Esc 退出
                self.close()
            return  # 其他键（如 D, R）交给输入框，否则打不出名字里的这些字母

        # 2. 如果焦点不在输入框（全局快捷键）
        key = event.key()

        if key == Qt.Key_Escape or key == Qt.Key_Q:  # 退出
            self.close()

        elif key == Qt.Key_Delete or key == Qt.Key_D:  # 删除
            self.delete_face()

        elif key == Qt.Key_R:  # 快速聚焦输入框
            self.name_input.setFocus()
            self.name_input.selectAll()

    def update_image(self, raw_img, annotated_frame, detections):
        self.current_raw_frame = raw_img
        self.current_detections = detections
        if annotated_frame is not None and annotated_frame.size > 0:
            qt_img = self.convert_cv_qt(annotated_frame)
            if qt_img:
                self.image_label.setPixmap(qt_img)

    def convert_cv_qt(self, cv_img):
        try:
            if cv_img is None: return QPixmap()
            rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            rgb_image = np.ascontiguousarray(rgb_image)  # 内存对齐
            h, w, ch = rgb_image.shape
            qt_image = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
            return QPixmap.fromImage(qt_image.copy()).scaled(1280, 720, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        except Exception as e:
            return QPixmap()

    def register_face(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "提示", "请输入姓名！")
            return

        if not self.current_detections:
            QMessageBox.warning(self, "提示", "未检测到人脸")
            return

        if self.current_raw_frame is None: return

        try:
            data = self.current_detections[0]
            x1, y1, x2, y2 = data['box']
            h, w, _ = self.current_raw_frame.shape
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))

            face_crop = self.current_raw_frame[y1:y2, x1:x2]

            if face_crop.size == 0: return

            success = self.thread.recognizer.register_face(face_crop, name)
            if success:
                QMessageBox.information(self, "成功", f"用户 [{name}] 已注册！")
                self.name_input.clear()  # 清空输入框
                # 注册完后，把焦点移开，方便下次直接按快捷键
                self.image_label.setFocus()
            else:
                QMessageBox.warning(self, "失败", "注册失败")
        except Exception as e:
            print(f"Register error: {e}")

    def delete_face(self):
        if not self.current_detections: return
        name = self.current_detections[0].get('name')
        if name and name != "Unknown":
            # 弹窗确认
            reply = QMessageBox.question(self, '确认删除', f"确定删除用户 [{name}] 吗？",
                                         QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                self.thread.recognizer.delete_user(name)
                QMessageBox.information(self, "成功", f"[{name}] 已删除")
        else:
            QMessageBox.information(self, "提示", "无法删除 Unknown 用户")

    def modify_user_name(self):
        if not self.current_detections:
            QMessageBox.warning(self, "提示", "当前画面中没有人脸")
            return

        old_name = self.current_detections[0].get('name')
        if not old_name or old_name == "Unknown":
            QMessageBox.warning(self, "提示", "无法修改 Unknown 用户，请直接注册。")
            return

        new_name, ok = QInputDialog.getText(self, "修改姓名", f"将用户 [{old_name}] 修改为:", QLineEdit.Normal, "")

        if ok and new_name:
            new_name = new_name.strip()
            if not new_name: return

            # 申请锁
            self.thread.mutex.lock()
            try:
                success, msg = self.thread.recognizer.update_user_name(old_name, new_name)
            finally:
                self.thread.mutex.unlock()

            if success:
                QMessageBox.information(self, "成功", f"修改成功！\n[{old_name}] -> [{new_name}]")
            else:
                QMessageBox.warning(self, "失败", msg)

    def clear_face(self):
        reply = QMessageBox.question(self, '高危操作警告',
                                     "确定要【清空所有】注册用户吗？\n此操作不可恢复！", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)

        if reply == QMessageBox.Yes:
            self.thread.mutex.lock()
            try:
                self.thread.recognizer.clear_all_users()
                QMessageBox.information(self, "完成", "数据库已清空。")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"清空失败: {e}")
            finally:
                self.thread.mutex.unlock()

    def closeEvent(self, event):
        if self.thread.isRunning():
            self.thread.stop()
            self.thread.quit()
            self.thread.wait()
        event.accept()




if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    a = App()
    a.show()
    sys.exit(app.exec_())