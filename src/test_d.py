import sys
from PyQt5.QtWidgets import QApplication, QLabel, QWidget

if __name__ == "__main__":
    try:
        app = QApplication(sys.argv)
        w = QWidget()
        w.resize(400, 200)
        w.setWindowTitle("Test Qt")
        label = QLabel("Hello Qt", w)
        label.move(100, 80)
        w.show()
        print("Qt window started...")
        sys.exit(app.exec_())
    except Exception as e:
        print(f"Crash: {e}")