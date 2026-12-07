# RULA RTMPose

以電腦視覺輔助執行 **RULA（Rapid Upper Limb Assessment）** 的 Windows 桌面應用程式。它可從網路攝影機即時擷取影像，或分析使用者選取的影片，估計人體關鍵點並呈現姿勢風險分數。

> RULA 結果僅供人體工學初步篩檢與輔助判讀；正式職業安全或醫療判定仍應由合格專業人員依完整作業情境進行。

## 功能

- 即時攝影機姿勢分析與左右側 RULA 分數顯示
- 上傳影片的離線分析、影格預覽與結果視覺化
- MediaPipe（2D／3D）與 RTMW2D 姿勢後端
- RULA 參數設定：手腕扭轉、腿部姿勢、肌肉使用與外力負荷
- 本機分析歷史、單筆 CSV 匯出、快照與錄影
- 中英文介面

## 系統需求

- Windows
- Python 3.11 以上
- 網路攝影機（僅即時模式需要）
- RTMW 後端首次使用時可能需要網路下載模型。程式會優先嘗試 CUDA，初始化失敗時改用 CPU；CPU 推論速度會較慢。

## 安裝與啟動

建議使用 [uv](https://docs.astral.sh/uv/) 建立可重現的環境：

```powershell
uv sync
uv run rula
```

若使用一般 Python 虛擬環境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
rula
```

若 Windows 的啟動器被安全性原則阻擋，也可以使用：

```powershell
python -m rula_realtime_app
```

直接進入即時模式：

```powershell
rula --realtime
```

可用參數：

```text
--pose-backend MEDIAPIPE|RTMW2D
--display-mode RULA|COORDINATES
--realtime
```

即時模式可選擇 MediaPipe 或 RTMW2D；選擇 3D 分析模式時，系統會使用 MediaPipe。

## 使用方式

啟動後可在首頁選擇：

1. **即時分析**：開啟攝影機後開始／暫停／停止姿勢評估，也可擷取快照或錄影。
2. **上傳影片分析**：選取影片、填寫作業與 RULA 參數後執行離線分析；完成後可檢視影格、圖表和匯出 CSV。
3. **分析紀錄**：檢視先前儲存在本機的結果，或匯出／刪除紀錄。

## 專案結構

```text
src/rula_realtime_app/
├── core/  # 關鍵點偵測、RULA 計分、影片與攝影機處理
└── ui/    # PyQt6 視窗、元件、樣式與多語系文字
```

## 開發備註

- 預設姿勢後端與 RULA 參數位於 `src/rula_realtime_app/core/config.py`。
- 影片格式支援情況取決於本機 OpenCV／FFmpeg 建置；上傳前請先確認影片可正常播放。
