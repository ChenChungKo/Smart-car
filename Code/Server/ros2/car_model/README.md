# 車子的 3D 外觀模型

照實車尺寸畫的外觀模型，包含原廠套件和後來加裝的零件（五支相機、IMU、USB 集線器、音效卡、喇叭）。可以在 RViz 裡轉動查看，也有一個給 Windows 用的檔案。

![模型在 RViz 裡的樣子](images/rviz.jpg)

這個模型只管外觀，**還沒有接進正式的 `car.launch.py`**，所以不影響車子的定位和行駛。

## 在 Pi 上開啟

需要先建好 ROS 2 的映像檔（見[上一層的說明](../README.md)）。

```bash
bash Code/Server/ros2/car_model/show.sh
```

視窗會開在 Pi 的桌面上。左鍵拖曳轉動，滾輪縮放，中鍵拖曳平移，關掉視窗就結束。不會動到馬達、相機或其他硬體。

## 在 Windows 上開啟

不用安裝任何軟體，用 Edge 或 Chrome 就可以。整台車都在 [car.glb](car.glb) 這一個檔案裡，尺寸和實車相同。

### 最快：點連結直接看

**[在瀏覽器裡開啟車子模型](https://sandbox.babylonjs.com/?assetUrl=https://raw.githubusercontent.com/ChenChungKo/Smart-car/main/Code/Server/ros2/car_model/car.glb)**

檔案約 6 MB，要等幾秒才會出現。

### 下載後再開

**1. 下載檔案。** 打開 [car.glb](car.glb) 的頁面，按右上角的下載圖示。

![GitHub 頁面上的下載按鈕](images/windows_1_download.png)

**2. 打開 <https://sandbox.babylonjs.com>，把 car.glb 拖進網頁。** 也可以按右下角的箭頭選檔案。

![把檔案拖進網頁](images/windows_2_drop.png)

**3. 車子就會出現。**

![在瀏覽器裡打開的樣子](images/windows_3_car.jpg)

| 操作 | 效果 |
|---|---|
| 左鍵拖曳 | 轉動 |
| 滾輪 | 放大、縮小 |
| 右鍵拖曳 | 平移 |

### 放進 PowerPoint

1. 先照上面第 1 步下載 car.glb。
2. 選「插入」→「3D 模型」→「此裝置」，選 car.glb。
3. 拖曳模型正中間的圖示可以轉動角度。

電腦版的 Microsoft 365 有這個功能；較舊的版本（2016 以前）通常沒有「3D 模型」按鈕。

> 截圖是在樹莓派的 Chromium 上拍的，網頁內容和 Windows 上相同。PowerPoint 的步驟還沒有實際試過。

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
