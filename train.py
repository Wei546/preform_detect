import time
from ultralytics import YOLO

def train_model():
    start_time = time.time()  # 記錄開始時間

    # 載入模型
    model = YOLO("yolo11n-seg.pt")

    # 訓練
    train_results = model.train(
        data="specks_dust_v3_yolo/data.yaml",
        epochs=150,
        imgsz=640,
        optimizer="SGD",
        batch=8,
        device=0,  # GPU
        lr0=0.003,
        lrf=0.01,
        weight_decay=0.0005,
        momentum=0.7
    )

    # 驗證
    metrics = model.val()
    print("驗證結果:", metrics)

    # 計算耗時
    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"訓練總耗時: {elapsed_time:.2f} 秒")
    print(f"約等於 {elapsed_time/60:.2f} 分鐘")

if __name__ == "__main__":   # ★ Windows 必須這樣寫
    train_model()
