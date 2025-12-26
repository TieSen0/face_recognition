# src/database.py
import pymysql
import pickle
import numpy as np
from config import settings


class FaceDatabase:
    def __init__(self):
        self.conn = None
        self.connect()

    def connect(self):
        """连接数据库 (带重连机制)"""
        try:
            self.conn = pymysql.connect(**settings.DB_CONFIG)
            self.cursor = self.conn.cursor()
            print("[DB] 数据库连接成功")
        except Exception as e:
            print(f"[DB Error] 连接失败: {e}")

    def _serialize(self, embedding):
        """内部工具: 将 Tensor/Numpy 转为 二进制"""
        # 统一转为 Numpy 再存，兼容性最好
        if hasattr(embedding, 'cpu'):
            data = embedding.cpu().numpy()
        elif isinstance(embedding, np.ndarray):
            data = embedding
        else:
            data = np.array(embedding)
        return pickle.dumps(data)

    def _deserialize(self, blob):
        """内部工具: 将 二进制 转为 Numpy"""
        return pickle.loads(blob)

    # ================= CRUD 接口 =================

    def add_user(self, name, embedding):
        """[增] 添加新用户 (如果名字存在则报错)"""
        if not self.conn: return False
        try:
            binary_data = self._serialize(embedding)
            sql = "INSERT INTO users (name, embedding) VALUES (%s, %s)"
            self.cursor.execute(sql, (name, binary_data))
            self.conn.commit()
            print(f"[DB] 用户 '{name}' 注册成功")
            return True
        except pymysql.err.IntegrityError:
            print(f"[DB] 用户 '{name}' 已存在，请使用 update_user")
            return False
        except Exception as e:
            print(f"[DB Error] 添加失败: {e}")
            return False

    def update_user(self, name, embedding):
        """[改] 更新已有用户的特征"""
        if not self.conn: return False
        try:
            binary_data = self._serialize(embedding)
            # 这里的逻辑是：如果名字存在，就更新 embedding 和 时间
            sql = "UPDATE users SET embedding = %s, created_at = NOW() WHERE name = %s"
            result = self.cursor.execute(sql, (binary_data, name))
            self.conn.commit()

            if result > 0:
                print(f"[DB] 用户 '{name}' 特征已更新")
                return True
            else:
                print(f"[DB] 未找到用户 '{name}'，无法更新")
                return False
        except Exception as e:
            print(f"[DB Error] 更新失败: {e}")
            return False

    def save_user(self, name, embedding):
        """[增/改] 智能保存：不存在则新增，存在则更新"""
        if not self.conn: return False
        try:
            binary_data = self._serialize(embedding)
            # REPLACE INTO 是 MySQL 特有的语法，非常方便
            sql = "REPLACE INTO users (name, embedding) VALUES (%s, %s)"
            self.cursor.execute(sql, (name, binary_data))
            self.conn.commit()
            print(f"[DB] 用户 '{name}' 保存成功 (Insert/Update)")
            return True
        except Exception as e:
            print(f"[DB Error] 保存失败: {e}")
            return False

    def delete_user(self, name):
        """[删] 删除指定用户"""
        if not self.conn: return False
        try:
            sql = "DELETE FROM users WHERE name = %s"
            self.cursor.execute(sql, (name,))
            self.conn.commit()
            print(f"[DB] 用户 '{name}' 已删除")
        except Exception as e:
            print(f"[DB Error] 删除失败: {e}")

    def rename_user(self, old_name, new_name):
        if not self.conn: return False
        try:
            # 1. 直接执行 SQL 更新语句
            # 尝试把 name 字段从 old_name 改成 new_name
            sql = "UPDATE users SET name = %s WHERE name = %s"

            # execute 会返回受影响的行数
            affected_rows = self.cursor.execute(sql, (new_name, old_name))
            self.conn.commit()

            if affected_rows > 0:
                print(f"[DB] 用户 '{old_name}' 已成功重命名为 '{new_name}'")
                return True
            else:
                # 如果受影响行数为 0，说明 old_name 根本不存在
                print(f"[DB] 改名失败: 数据库中未找到用户 '{old_name}'")
                return False

        except pymysql.err.IntegrityError:
            # 如果 new_name 已经存在于数据库中，SQL 会报“主键/唯一键冲突”错误
            print(f"[DB] 改名失败: 新名字 '{new_name}' 已存在")
            return False
        except Exception as e:
            print(f"[DB Error] 改名操作异常: {e}")
            return False

    def clear_all(self):
        """[清] 清空整张表"""
        if not self.conn: return False
        try:
            sql = "TRUNCATE TABLE users"
            self.cursor.execute(sql)
            self.conn.commit()
            print("[DB] 数据库已清空")
        except Exception as e:
            print(f"[DB Error] 清空失败: {e}")

    def load_all_users(self):
        """[查] 加载所有用户数据"""
        if not self.conn: return {}
        try:
            sql = "SELECT name, embedding FROM users"
            self.cursor.execute(sql)
            rows = self.cursor.fetchall()

            users = {}
            for row in rows:
                name = row[0]
                embedding = self._deserialize(row[1])
                users[name] = embedding

            print(f"[DB] 加载完成: 共 {len(users)} 个用户")
            return users
        except Exception as e:
            print(f"[DB Error] 加载失败: {e}")
            return {}


    def close(self):
        if self.conn:
            self.conn.close()