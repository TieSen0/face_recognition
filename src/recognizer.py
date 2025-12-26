import os
import torch
from facenet_pytorch import InceptionResnetV1
from config import settings
import cv2
import numpy as np
from src.database import FaceDatabase


class FaceRecognizer:
    def __init__(self):
        print("正在加载 FaceNet 识别模型...")
        # pretrained='vggface2': 使用在 VGGFace2 数据集上训练好的权重
        # eval(): 设置为评估模式（不进行训练更新）
        self.model = InceptionResnetV1(pretrained='vggface2').eval().to(settings.DEVICE)

        # 加载数据库
        self.db = FaceDatabase()
        # 加载人脸到内存
        # self.known_faces = self.db.load_all_users()
        self.known_faces = {}
        self.reload_from_db()

    # 加载数据库人脸信息
    def reload_from_db(self):
        raw_data = self.db.load_all_users()
        self.known_faces = {}

        for name, embedding in raw_data.items():
            self.known_faces[name] = torch.from_numpy(embedding)
        print(f"[System] 内存已同步: 包含 {len(self.known_faces)} 个用户")

    # 特征向量转换
    def get_embedding(self, face_img):
        """
        输入一张人脸图片，返回它的特征向量
        """
        # 1. 预处理
        # FaceNet 需要输入 160x160 的图片
        face_img = cv2.resize(face_img, (160, 160))

        # 转换格式: numpy(H,W,C) -> tensor(C,H,W) -> 归一化 -> 增加 batch 维度
        face_tensor = torch.from_numpy(face_img).permute(2, 0, 1).float()
        face_tensor = (face_tensor - 127.5) / 128.0  # 归一化到 [-1, 1]
        face_tensor = face_tensor.unsqueeze(0).to(settings.DEVICE)

        # 2. 推理 (计算特征向量)
        with torch.no_grad():
            embedding = self.model(face_tensor)

        # 返回 512维 的向量 (放在 CPU 上方便计算)
        return embedding.cpu()

    # 人脸注册
    def register_face(self, face_img, name):
        # 注册一张人脸到数据库
        if face_img.size == 0: return False

        try:
            embedding = self.get_embedding(face_img)
            success = self.db.save_user(name, embedding)
            if success:
                self.known_faces[name] = embedding
                return True
            return False

        except Exception as e:
            print(f"[System Error] 注册时发生错误: {e}")
            return False

    # 删除
    def delete_user(self, name):
        # 1. 删数据库
        self.db.delete_user(name)

        # 2. 删内存
        if name in self.known_faces:
            del self.known_faces[name]
            print(f"[System] 内存缓存已清除: {name}")

    # 修改
    def update_user_name(self, old_name, new_name):
        if old_name not in self.known_faces:
            return False, "用户不存在"
        if new_name in self.known_faces:
            return False, "新名字已存在"

        feature_vector = self.known_faces.pop(old_name)
        self.known_faces[new_name] = feature_vector

        if hasattr(self.db, 'rename_user'):
            self.db.rename_user(old_name, new_name)

        return True, "修改成功"

    # 清空
    def clear_all_users(self):
        # 1. 清空库
        self.db.clear_all()

        # 2. 清空内存
        self.known_faces.clear()
        print("[System] 内存缓存已重置")


    """
    def face_crop_get(self, data, frame):
        x1, y1, x2, y2 = data['box']
        h, w, _ = frame.shape
        face_crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if face_crop.size == 0:
            print(f"截取人脸失败")
            return False
        else:
            return face_crop
    """

    def recognize(self, face_img):
        # 识别输入的人脸是谁
        if not self.known_faces:
            return "Unknown"

        # 1. 计算当前人脸的特征
        current_embedding = self.get_embedding(face_img)

        best_name = "Unknown"
        min_dist = float('inf')  # 初始距离设为无穷大

        # 2. 遍历数据库，找最像的 (计算欧氏距离)
        for name, known_embedding in self.known_faces.items():
            # 计算两个向量的距离 (L2 norm)
            dist = torch.dist(current_embedding, known_embedding).item()

            # 如果距离更小，说明更像
            if dist < min_dist:
                min_dist = dist
                best_name = name

        # 3. 阈值判定
        # 经验值：小于 0.8~1.0 通常认为是同一个人
        # 如果最像的那个人距离还是很远，那就还是 Unknown
        if min_dist > 0.7:
            return "Unknown"

        return best_name