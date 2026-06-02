import os
import cv2
import numpy as np
import joblib

def main():
    # 1. 讓使用者選擇要使用的模型
    model_files = {
        '1': ('SVM (支持向量機)', 'rps_svm_model.pkl'),
        '2': ('Random Forest (隨機森林)', 'rps_rf_model.pkl'),
        '3': ('MLP (多層感知器神經網路)', 'rps_mlp_model.pkl')
    }

    print("=== 請選擇要用於即時辨識的模型 ===")
    for key, (name, filename) in model_files.items():
        status = "已偵測到" if os.path.exists(filename) else "未偵測到，請先訓練"
        print(f"[{key}] {name} ({filename}) - [{status}]")
    
    choice = input("請輸入編號 (預設為 1): ").strip()
    if choice not in model_files:
        choice = '1'
        
    model_name, model_path = model_files[choice]
    
    if not os.path.exists(model_path):
        print(f"❌ 錯誤：找不到模型檔案 '{model_path}'，請先執行對應的訓練程式。")
        return

    # 2. 載入模型
    print(f"⏳ 正在載入 {model_name} 模型...")
    try:
        clf = joblib.load(model_path)
        print("✅ 模型載入成功！")
    except Exception as e:
        print(f"❌ 載入模型失敗: {e}")
        return

    # 3. 啟動相機
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ 錯誤：無法開啟視訊鏡頭 (Camera)。")
        return

    print("\n" + "="*50)
    print("🎥 即時相機辨識已啟動！")
    print("💡 提示：請將您的手放入畫面中央的「綠色方框」內。")
    print("💡 提示：按 'q' 鍵可退出程式。")
    print("="*50 + "\n")

    # 定義類別名稱對照
    classes = ['Rock (石頭)', 'Paper (布)', 'Scissors (剪刀)']

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ 無法取得影像畫面")
            break

        # 取得畫面寬高並計算中央方框 (Region of Interest, ROI)
        height, width, _ = frame.shape
        box_size = 250
        x1 = int((width - box_size) / 2)
        y1 = int((height - box_size) / 2)
        x2 = x1 + box_size
        y2 = y1 + box_size

        # 擷取方框內的影像 (ROI)
        roi = frame[y1:y2, x1:x2]

        # 進行前處理 (與訓練時完全一致)
        # 1. 轉灰階
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # 2. 縮放至 64x64
        resized_roi = cv2.resize(gray_roi, (64, 64))
        # 3. 攤平為一維並正規化
        flat_roi = resized_roi.flatten().reshape(1, -1) / 255.0

        # 進行預測
        prediction = clf.predict(flat_roi)[0]
        confidence = None

        # 嘗試取得預測機率 (部分模型如 RF, MLP 支援 predict_proba)
        if hasattr(clf, "predict_proba"):
            try:
                probabilities = clf.predict_proba(flat_roi)[0]
                confidence = probabilities[prediction]
                
                # 如果最高機率低於 0.55，判定為「Error (其他錯誤手勢)」
                if confidence < 0.55:
                    label_text = "Error (Unknown Gesture)"
                else:
                    label_text = f"{classes[prediction]} ({confidence*100:.1f}%)"
            except Exception:
                label_text = classes[prediction]
        else:
            # 不支援機率時 (如未開啟 probability=True 的 SVM)，直接顯示預測標籤
            label_text = classes[prediction]

        # 在畫面上畫出中央方框與辨識結果
        # 畫綠色方框
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # 顯示當前使用模型
        cv2.putText(frame, f"Model: {model_name}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        # 顯示辨識結果
        color = (0, 0, 255) if "Error" in label_text else (0, 255, 0)
        cv2.putText(frame, f"Result: {label_text}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # 顯示畫面
        cv2.imshow("Rock-Paper-Scissors Live Demo", frame)
        # 同步在小視窗展示模型實際看到的 64x64 灰階畫面
        cv2.imshow("Model Input (64x64)", resized_roi)

        # 按 'q' 鍵退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
