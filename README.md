# TAVAG 台灣立面分析

從街景照片抽出色彩、材質與立面模組（B + M×n + T + A），再用 Geometry Nodes 組成街道。

## 資料夾

| 路徑 | 內容 | 進 Git |
|---|---|---|
| `photos/` | 50 張原始街景照 | 是（私有庫） |
| `annotations/` | 人工標的立面四角、樓層、招牌 | 是 |
| `previews/_meta.json` | 照片清單與尺寸（`make_previews.py` 產生） | 是 |
| `v2/` | 拉正、SAM、深度、樓層切分；`v2/out/` 是後續步驟要用的基礎資料 | 是 |
| `v4/` | 分析核心、模組庫、Blender 產生器、標註工具與人工標註 (`v4/gt/`) | 是 |
| `v5/` | 目前版本：不裁切拉正、深度分層、清除附加物、報告頁 | 程式是，輸出否 |

## 安裝

1. 取得這個資料庫（GitHub Desktop 或 Code → Download ZIP）。
2. `pip install -r requirements.txt`
3. 把 `config.example.json` 複製成 `config.local.json`，改成你電腦上的路徑。
4. `python check_env.py` 看哪些步驟你的電腦能跑。

| 要做的事 | 需要 |
|---|---|
| 改程式、改介面、重跑分析與報告（已有 SAM／深度結果） | Python |
| 新照片、重跑 SAM 與深度 | NVIDIA GPU（原機 RTX 3080 10 GB）、ComfyUI（含 SAM 3 節點）、torch、transformers |
| 重建 3D | Blender 4.5 |

模型權重不在資料庫裡：

- SAM 3.1：`sam3.1_multiplex_fp16.safetensors`（約 1.6 GB）放到 `ComfyUI/models/checkpoints/`。官方權重在 Hugging Face 需要申請同意授權。
- Depth Pro (`apple/DepthPro-hf`)、CLIP (`openai/clip-vit-base-patch32`)：第一次執行時自動下載。
- 對外公開或商用前，請自行確認上述模型的授權條款。

## 執行（v5）

在 `v5/` 裡，`<key>` 是 `照片/棟`，例如 `IMG_0938/B1`：

```
python wide5.py <key>
<GPU_PYTHON> depth_wide5.py <key>
<GPU_PYTHON> sam_wide5.py <key>
python run5.py <key>          # 分析 → 清除 → 貼圖 → 材質 → 檢查 → 立面圖
python run5.py --post         # 模組庫、Blender、評分、材質命名、轉角、報告
```

本機看報告：`python v4/gt_server.py`，開 `http://127.0.0.1:8766/v5/report/index.html`。

線上版：`python v5/report_online5.py <版本名>` 產生 `v5/report_online/<版本名>/`。

`v4/out/`（尚未跑 v5 的立面在報告裡顯示的 v4 結果）沒有放進來；要的話在 `v4/` 執行 `python analyze4.py`。

### 從照片重做基礎資料（v2）

平常不需要。順序：`make_previews.py` → 在 `annotations/` 標四角 → `v2/rectify.py` → `v2/sam3_segment.py`（`SAM_MODE=base`，再 `extra`）→ `stack.py` → `depth_crop.py` → `facade_depth.py` → `modules.py` → `depth_check.py` → `materials.py` → `color_eval.py`。`depth_crop.py` 和 `sam3_segment.py` 用 GPU_PYTHON。**會覆寫 `v2/out/`，請在自己的分支做。**

## 一起改

1. 每個人開自己的分支，不直接改 `main`。
2. 改完跑 `python v5/score5.py` 和 `python v4/gt_eval.py`，把前後數字寫在 Pull Request 裡。
3. 介面是 `v5/report_template.html`（本機）與 `v5/report_online_template.html`（線上）。線上正式版由擁有者在合併後發布。
4. 用 Claude Code 的人：在自己的帳號開這個資料庫，規則在 `CLAUDE.md`。

## 隱私（上傳前看）

- 50 張照片**全部帶 GPS 位置**，街景裡也可能有人臉與車牌。
- 這個資料庫是**公開**的，GPS **刻意保留**（2026-12-18 決定：之後要做分區分析、用位置判斷同一棟）。
- 新增照片前請想清楚：上傳後任何人都能下載，照片裡的位置、人臉、車牌也一樣。

## 還沒驗證

- 只在原機 (Windows 10) 的乾淨副本上用 `IMG_0938/B1` 跑通過；另一台電腦、Linux、Kaggle、Colab 還沒試。
- v2 重做基礎資料的腳本沒有重跑過。
- 樓板線、開口等精度仍低於目標，詳見 v5 改版 note 的「實作狀態」。
