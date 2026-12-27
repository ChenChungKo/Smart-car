# 車子的 3D 外觀模型

照實車尺寸畫的外觀模型，包含原廠套件和後來加裝的零件（五支相機、IMU、USB 集線器、音效卡、喇叭）。可以在 RViz 裡轉動查看，也有一個給 Windows 用的檔案。

![模型在 RViz 裡的樣子](preview.jpg)

這個模型只管外觀，**還沒有接進正式的 `car.launch.py`**，所以不影響車子的定位和行駛。

## 在 Pi 上開啟

需要先建好 ROS 2 的映像檔（見[上一層的說明](../README.md)）。

```bash
bash Code/Server/ros2/car_model/show.sh
```

視窗會開在 Pi 的桌面上。左鍵拖曳轉動，滾輪縮放，中鍵拖曳平移，關掉視窗就結束。不會動到馬達、相機或其他硬體。

## 在 Windows 上開啟

下載 [car.glb](car.glb)，整台車都在這一個檔案裡，尺寸和實車相同。

- **瀏覽器**：把檔案拖進 <https://sandbox.babylonjs.com>
- **PowerPoint**：「插入」→「3D 模型」→「此裝置」

檔案格式檢查過，但還沒有在 Windows 上實際開過。

## 檔案

| 檔案 | 內容 |
|---|---|
| `car_shape.py` | 所有零件的形狀、尺寸和顏色，產生 `meshes/` |
| `board_print.py` | 黑色電路板正反面的印刷圖，產生 `textures/` |
| `to_glb.py` | 把整台車合成一個 `car.glb` |
| `view.py`、`go.sh`、`show.sh`、`view.rviz` | 開啟 RViz 用 |
| `factory/` | 原廠手冊裡的電路板圖，`board_print.py` 以它為底 |

修改外觀後重新產生（`to_glb.py` 會一併更新 `meshes/`，它需要 `car.urdf`，先執行過一次 `show.sh` 就會有）：

```bash
cd Code/Server/ros2/car_model
python3 board_print.py
python3 to_glb.py
```

## 尺寸怎麼來的

- 車身長寬 27.5 × 17 公分是用尺量的，其他尺寸從照片量：以切割墊的 1 公分方格當尺，算出每張照片的拍攝位置，再換算零件的座標。
- 平面位置大多在 0.1–0.2 公分內，高度約 ±0.5 公分。
- 黑色電路板以原廠手冊第 1 頁的圖為底。實車的板子比手冊新，看得到的不同處改照實車；被 Pi 和紅色平台遮住的部分照手冊畫。
- 車子底部（電池盒、馬達）還沒有照片，照手冊畫。
- 網路線和電源線沒有畫。

`factory/` 的圖和電路板印刷圖出自 Freenove 的手冊，授權同本專案的 [LICENSE.txt](../../../../LICENSE.txt)。
