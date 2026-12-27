# 早期做法：四支相機拼成俯視環景（2026-08 ~ 09）

> **這是早期的紀錄，現在直接執行拼不起來。** 相機的位置在那之後改過：車尾的 USB 相機搬到雲台上，車尾改裝 CSI 相機；
> 前後換了鏡頭；左右相機交換了 USB 孔，也調過高度。要再用，四支相機都要重新校正。現在的相機配置看
> [camera_hardware.json](../../Code/Server/camera_hardware.json)。

把前、後、左、右四支魚眼相機的畫面攤平到地面上，拼成一張從正上方看下來的圖。這是幾何方法（IPM，逆透視映射），
不是深度學習：拉直魚眼畫面，用每支相機的單應矩陣 `H` 投影到地面，再把接縫淡化。

**拼得起來的關鍵**是量準四面棋盤在地面上的座標和車身四個角的位置，寫進
[metric_layout_aug3.json](../../Code/Server/calibration_patterns/metric_layout_aug3.json)，不需要從上方拍的照片。
只要有一面量錯，那支相機的畫面就會歪掉。相機沒有動過的話，換場地可以沿用同一組校正。

| 程式（在 `Code/Server/`） | 用途 |
|---|---|
| `metric_extrinsic_from_boards.py` | 由四面棋盤算出每支相機的 `H` |
| `capture_live_surround.py` | 四支相機各拍一張，加 `--stitch` 直接拼 |
| `bev_deploy.py`、`bev_stitch.py` | 套用 `H`、拼接 |
| `fisheye_ground_bev.py` | 9 月換鏡頭後的版本：前後相機直接用魚眼模型投影到地面 |

## 結果

左邊是四支相機的原圖，右邊是拼好的環景，上方是車頭。

| 場景 | 原圖 | 環景 |
|---|---|---|
| 在桌上 | ![在桌上的四張原圖](../bev_examples/在桌上/raw_2x2.jpg) | ![在桌上的環景](../bev_examples/在桌上/surround_square.jpg) |
| 在綠色桌墊 | ![在綠色桌墊的四張原圖](../bev_examples/在綠色桌墊/raw_2x2.jpg) | ![在綠色桌墊的環景](../bev_examples/在綠色桌墊/surround_square.jpg) |
| 放在地上 | ![放在地上的四張原圖](../bev_examples/放在地上/raw_2x2.jpg) | ![放在地上的環景](../bev_examples/放在地上/surround_square.jpg) |
| 有放磁鐵 | ![有放磁鐵的四張原圖](../bev_examples/有放磁鐵/raw_2x2.jpg) | ![有放磁鐵的環景](../bev_examples/有放磁鐵/surround_square.jpg) |

---

以下是 2026-08-06 當時的操作筆記，USB 孔和相機位置都是當時的。

## 1. 相機對應（勿憑 video 編號硬記）

| 位置 | 介面 | 解析方式 | 備註 |
|------|------|----------|------|
| front | CSI Picamera2 | `camera_num=1` | IMX219，用 `create_csi_still_configuration` 保留全 FOV |
| left | USB | `camera_hardware.json` → `usb_bus: usb-xhci-hcd.1-1` | 編號會變；重開機後用 `v4l2-ctl --list-devices` 對 bus |
| right | USB | `usb_bus: usb-xhci-hcd.0-2` | 同上 |
| rear | USB | `usb_bus: usb-xhci-hcd.0-1.2` | 同上 |

每個 USB Camera 條目下**第一個** `/dev/videoX` 才是擷取節點（下一個常是 metadata）。

重開機後請先：

```bash
v4l2-ctl --list-devices
```

再用 `camera_devices.resolve_usb_capture_index()`（依 `usb_bus`），不要寫死 video0/10/37。

---

## 2. 建議拍攝順序與參數

**順序：先三路 USB，再 CSI front。**  
（先開 Picamera2 時 libcamera 也會列到 USB，易與 OpenCV V4L2 搶裝置／拖慢。）

### USB（left / right / rear）

| 項目 | 建議 |
|------|------|
| 格式 | **優先 YUYV**，失敗再 MJPG |
| 解析度 | 640×480 |
| 暖機 | 開啟後 sleep **≥ 2.5 s**，再丟棄約 25–40 幀 |
| 緩衝 | `CAP_PROP_BUFFERSIZE = 1` |
| 左側特規 | 連拍多幀，用撕裂分數挑最好的一張（見下） |

### CSI front

| 項目 | 建議 |
|------|------|
| API | Picamera2 + `create_csi_still_configuration(cam, 640, 480)` |
| 控制 | `AeEnable=True`, `AwbEnable=True` |
| 暖機 | ≥ 1.5–2 s，再 capture 約 15–20 幀後存檔 |

一鍵腳本：

```bash
cd Code/Server
python3 capture_live_surround.py
# 產出 camera_labeled_live_now/*.jpg
# 並可選 --stitch 直接拼環景
python3 capture_live_surround.py --stitch
```

---

## 3. 左側相機為何常失敗（已踩過的坑）

1. **MJPG 不完整影格**  
   - 症狀：畫面橫向錯位、底部一條「錯位帶」、地磚縫上下對不齊。  
   - 日誌常見：`Corrupt JPEG data: premature end of data segment`  
   - 對策：改 **YUYV**；多丟棄暖機幀；多抓候選幀挑撕裂最小者。

2. **暖機／曝光太短**  
   - 症狀：整張偏暗、噪點大。  
   - 對策：加長 sleep + 多讀幾幀再存。

3. **裝置被佔用／超時**  
   - 症狀：`select() timeout`、卡很久（右側 `/dev/video18` 也曾在 MJPG 卡住）。  
   - 對策：先 USB 再 CSI；優先 YUYV，有可用畫面就不要再試 MJPG；讀取連續失敗 3 次就換格式。

4. **鏡頭前被線材擋住**  
   - 症狀：畫面邊緣大片糊白／糊黑近物。  
   - 對策：整理左側線材，屬硬體遮擋，不是演算法。

---

## 4. 右側方向（非常重要，勿再改錯）

校正時棋盤角點方向有歧義。右側 `H` 必須套用（見 `metric_extrinsic_from_boards.py`）：

```text
right: flip_h + flip_v   （繞該路棋盤在 BEV 上的中心）
```

| 錯誤現象 | 意義 |
|----------|------|
| 綠膠帶在**右前**，實際在**右後** | 缺 `flip_v`（前後顛倒） |
| 左右物體鏡像錯 | 與 `flip_h` 有關 |

**2026-08-06 確認的正式版：**  
對「已含 flip_h」的 `camera_right_H.npy` 再以**右側棋盤 BEV 中心**做 `flip_v`（board_pivot），左右地縫差約 **dy≈16 px**。  
不要改用車身中心 pivot 覆蓋這一版，除非重新目視確認綠膠帶在右後且地縫仍齊。

驗證口訣：

1. 環景「上=車頭」。  
2. 右後輪附近應看到綠膠帶（若現場有放）。  
3. 左右地板橫縫應大致同一高度（dy 約十幾像素可接受）。

檔案：

- `calibration_patterns/bev_extrinsic_metric_auto/camera_right_H.npy`  
- 程式常數：`MANUAL_ORIENTATION_FIX["right"]`

---

## 5. 拍攝後拼環景

```bash
cd Code/Server
python3 bev_deploy.py \
  --extrinsic-dir calibration_patterns/bev_extrinsic_metric_auto \
  --labeled-dir camera_labeled_live_now

python3 bev_stitch.py --blend --feather 40 \
  --car-width 207 --car-height 333 \
  --car-center-x 506 --car-center-y 511 \
  --output-dir bev_output/live_now_stitch
```

車身遮罩數字來自  
`calibration_patterns/bev_extrinsic_metric_auto/metric_extrinsic_auto_summary.json` → `car_mask_px`。
