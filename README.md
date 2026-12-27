# Smart Car：五相機自走車

用 Freenove 4WD 套件（Raspberry Pi 5、麥克納姆輪）改裝的自走車。車子在 139 × 140 cm 的場地裡，靠相機和牆上的
ArUco 標籤知道自己在哪裡，自己建地圖、避開障礙物、開上坡道再繞回來。目前以 **ROS 2 Jazzy**（Ubuntu 24.04）為主。

[![車子的 3D 模型，自動旋轉一圈](Code/Server/ros2/car_model/images/car_spin.gif)](https://sandbox.babylonjs.com/?assetUrl=https://raw.githubusercontent.com/ChenChungKo/Smart-car/main/Code/Server/ros2/car_model/car.glb)

**[點圖片或這裡，用滑鼠轉動車子](https://sandbox.babylonjs.com/?assetUrl=https://raw.githubusercontent.com/ChenChungKo/Smart-car/main/Code/Server/ros2/car_model/car.glb)**：會開啟另一個網頁，等幾秒就會出現。左鍵拖曳轉動，滾輪縮放。
這是照實車尺寸畫的 3D 模型，也可以[下載或在 RViz 裡看](Code/Server/ros2/car_model/README.md)。

## 目前做到哪裡

| 功能 | 狀態 | 日期 | 程式 |
|---|---|---|---|
| 定位：牆上標籤、IMU、里程計用卡爾曼濾波器合併 | ✅ 實車可用 | 2026/12/27 | [ROS 2](Code/Server/ros2/README.md) |
| 原地轉指定角度、走指定距離 | ✅ 實車可用 | 2026/12/27 | ROS 2 的 `/turn`、`/drive` |
| 開過坡道、繞場地一圈回到起點 | ✅ 實車 4 圈都跑完，每圈 85–98 秒 | 2026/12/27 | ROS 2 的 `/lap` |
| 停車時加上左右相機定位（5 支都用） | ✅ 實車跑過 2 圈，預設關閉 | 2026/12/27 | ROS 2 的 `sides:=` |
| 程式當掉或被關掉時自動停輪 | ✅ 實車 0.1 秒內停 | 2026/12/26 | [wheel_guard.py](Code/Server/wheel_guard.py) |
| 自己探索場地、建地圖（[結果](#相機建圖的結果)） | ✅ 實車可用，但要停下來拍照，一次約 7 分鐘 | 2026/12/27 | [explore_map.py](Code/Server/tools/explore_map.py) |
| 建圖後自己找坡道（[說明](#自己找坡道)） | ⏳ 實車 2 次成功 1 次，改良後還沒上車 | 2026/12/27 | [ramp_side.py](Code/Server/tools/ramp_side.py) |
| 沿牆繞一圈，遇到障礙物繞過去 | ✅ 實車可用，一圈約 67–79 秒 | 2026/11/10 | [straight_avoid.py](Code/Server/tools/straight_avoid.py) |
| 光達建圖 | ⏳ 桌上測過，光達還沒裝上車 | | ROS 2 的 `lidar:=slam` |
| Nav2 | ⏳ 只在桌上測過，有已知問題 | | ROS 2 |

還沒解決的問題列在 [ROS 2 說明的〈還沒做 / 要注意〉](Code/Server/ros2/README.md#四還沒做--要注意)。

## 相機建圖的結果

2026/12/27 在實車上跑的一次，停 20 站。車子事先只知道場地大小和牆上標籤的位置，不知道裡面放了什麼。

![左邊是雲台相機看到的畫面，右邊是車子畫出來的地圖](docs/images/mapping_result.jpg)

白色是確認過的空地，黑色是牆和障礙物，灰色是還沒看清楚的地方；藍線是走過的路，數字是停下來拍照的順序。
「積木」「坡道」的標示是事後加上去的。

每停一站，雲台就轉幾個方向拍照，找出地板和障礙物的交界，和前面幾站合併成一張地圖，再決定下一站去哪裡看最有用。
紅色箭頭是下一段要走的路，綠色是要去看的位置和方向：

<img src="docs/images/mapping_steps.png" alt="第 1、8、15 站和走完 20 站的地圖" width="640">

### 要花多久

**一次約 7 分鐘**，平均一站 20 秒。當天在實車跑了兩次，都是 20 站，分別是 6 分 51 秒和 7 分 10 秒。以上面這次為例：

| 在做什麼 | 時間 | 占比 |
|---|---|---|
| 停著看：轉雲台、等超音波、拍照（一站平均 6 個方向） | 約 4 分 40 秒 | 68% |
| 移動：轉彎、直行、到站後重新定位（總共只走 3.3 公尺） | 約 1 分 45 秒 | 25% |
| 計算：更新地圖、決定下一站 | 約 30 秒 | 7% |

慢的原因不是車速，是停下來看的時間太長。雲台每轉一個方向要 1.7 秒，其中約 1 秒在等超音波量好。
下一步是縮短這段等待，估計可以降到 5 分鐘左右，還沒在實車上確認。

### 還不夠好的地方

靠牆的積木有時只畫出一部分（例如下方那塊），坡道也只有邊緣被畫出來。

### 自己找坡道

建圖結束後，車子會從剛才拍的照片裡找坡道：從側面看，坡道的上緣是從地板斜斜往上的一條直線，積木的上緣是平的。
要好幾站從不同方向都看到同一條斜線才算數。車子事先不知道坡道在哪裡、朝哪個方向、是什麼顏色。

- 坡道在右牆（上面那張圖）：整座都找到，兩端和手動給的位置差 1 公分和 5 公分。
- 坡道移到左牆：沒有找到，也沒有認錯。之後改良過，用存下來的 16 次建圖重算，15 次找到整座，還沒在實車上跑。

找到的位置目前只顯示出來，`/lap` 繞圈仍然用手動給的位置。

## 硬體

| 部件 | 內容 |
|---|---|
| 電腦 | Raspberry Pi 5（8 GB） |
| 底盤 | 4 個麥克納姆輪，馬達減速比改成 1:120（原廠 1:48），**沒有編碼器**；車身 27.5 × 17 cm |
| 相機 5 支 | 車頭、車尾各一支 CSI 魚眼；左、右各一支 USB 魚眼；雲台上一支 USB，可以左右、上下轉 |
| 超音波 | 裝在雲台上，跟著左右轉 |
| 姿態 | GY-95T 九軸 IMU（USB） |
| 電源 | 電池；程式讀電壓，用來換算車速 |
| 光達 | LSLIDAR N10，還沒裝上車 |

- 相機接在哪個 USB 孔、鏡頭型號：[camera_hardware.json](Code/Server/camera_hardware.json)
- 車身尺寸、感測器安裝位置、車速：[car_nav.json](Code/Server/car_nav.json)
- 場地尺寸、牆上標籤的位置：[arena_map.json](Code/Server/arena_map.json)
- 左相機目前會送出錯位的畫面，是相機本身或它的線壞了，準備換新的。程式會避開壞掉的畫面。
- 後來加裝的 6 個紅外線避障感測器已經拆掉，原廠的循跡感測器沒有使用。舊程式裡還看得到它們。

## 軟體版本

| 項目 | 版本 |
|---|---|
| ROS 2 | **Jazzy Jalisco** |
| ROS 2 的執行環境 | **Ubuntu 24.04 LTS**（noble），跑在 Docker 容器裡 |
| Raspberry Pi 本身的系統 | Debian 13（trixie），64 位元 |
| Python | 容器裡 3.12，Pi 上 3.13 |
| OpenCV | 4.10.0，兩邊相同 |
| 主要的 ROS 套件 | robot_localization 3.8、slam_toolbox 2.8、Nav2 1.3、RViz 14.1 |

Pi 上裝的是 Debian，ROS 2 Jazzy 的官方套件是給 Ubuntu 24.04 用的，所以放在容器裡執行，不用重灌 Pi。
以上是 2026/12/28 在車上查到的版本。

## 開始使用

> **開車之前**
> - 場地裡只能有積木和坡道，旁邊要有人，隨時可以按 `Ctrl+C` 停車。
> - 馬達、雲台、超音波要裝上電池才有電。
> - 工具要加 `--arm`、ROS 2 要加 `armed:=true`，輪子才會動。
> - ROS 2 和會開車的工具不能同時用，後開的那個會被擋下來。「車上 IMU」視窗可以留著，它會改成顯示 ROS 2 的資料。
> - 3 支 USB 相機不能同時全開，雲台一轉 USB 會斷線。

### ROS 2

```bash
cd ~/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server/ros2
./run.sh ros2 launch car_bringup car.launch.py               # 只讀感測器，車子不會動
./run.sh ros2 launch car_bringup car.launch.py armed:=true   # 可以開車
```

安裝、架構、TF 座標樹、所有參數和指令都在 [ROS 2 說明](Code/Server/ros2/README.md)。

### 不開 ROS 2 的工具

先進入 `Code/Server`：

```bash
cd ~/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server
```

| 指令 | 做什麼 |
|---|---|
| `python3 tools/open_car_imu.py` | 「車上 IMU」視窗：姿態、相機畫面、即時地圖，可以按按鈕開始建圖 |
| `python3 tools/explore_map.py --arm` | 自己探索場地、建地圖，做完回到起點 |
| `python3 tools/ramp_lap.py --line 127 --arm --laps 3` | 用建好的地圖繞坡道 3 圈（127 是坡道中線離左牆幾公分） |
| `python3 tools/straight_avoid.py --arm` | 沿牆繞一圈，遇到障礙物繞過去 |
| `python3 tools/battery_monitor.py` | 電池、供電、溫度的小視窗，和 ROS 2 可以同時開 |

- 不加 `--arm` 就只看、只規劃，輪子不動。
- 繞坡道時，坡道的位置要自己給（`--line`），還不會用車子自己找到的。
- 建好的地圖和行車紀錄只存在車上（`route_follow_debug/`），不在 GitHub 裡，換場地要先重新建圖。
- 每支程式開頭都有完整說明，參數可以用 `--help` 看。

## 說明文件

| 文件 | 內容 |
|---|---|
| [ROS 2 說明](Code/Server/ros2/README.md) | 系統架構、使用方法、安裝 |
| [3D 模型](Code/Server/ros2/car_model/README.md) | 在 Windows 和 RViz 裡開啟車子的模型 |
| [硬體測試](docs/hardware_testing.md) | 單獨測馬達、雲台、超音波、相機、喇叭、電池；重開機後要確認什麼 |
| [校正清單](Code/Server/docs/calibration_checklist.md) | 哪些數值校正過、哪些要重做、怎麼量 |
| [Webots 模擬](webots/README.md) | 在電腦上的模擬場地跑早期的繞圈程式 |

## 資料夾

| 資料夾 | 內容 |
|---|---|
| [Code/Server](Code/Server) | 車上的程式：馬達、感測器、相機、定位 |
| [Code/Server/ros2](Code/Server/ros2) | ROS 2 版本和車子的 3D 模型 |
| [Code/Server/tools](Code/Server/tools) | 建圖、繞圈、校正、檢視視窗 |
| [Code/Server/patrol](Code/Server/patrol) | 巡邏程式；ROS 2 也用它的馬達控制 |
| [Code/Server/calibration_patterns](Code/Server/calibration_patterns) | 相機校正的照片和結果 |
| [docs](docs) | 硬體測試和早期做法的說明 |
| [webots](webots) | 模擬場地 |
| Application、Code/Client、Datasheet、Picture、Tutorial | 原廠的檔案 |

## 早期的做法

這些是一路做過來的紀錄，現在已經被上面的做法取代，程式還留著。

| 時間 | 做法 | 說明 |
|---|---|---|
| 2026-08 ~ 09 | 四支相機拼成俯視環景 | [surround_view.md](docs/first_generation/surround_view.md) |
| 2026-09 | 相機＋超音波＋紅外線避障巡航 | [safe_surround_cruise.md](docs/first_generation/safe_surround_cruise.md) |
| 2026-09 ~ 10 | 看牆上標籤定位，走一段、停一下、再走 | [aruco_route_follow.md](docs/first_generation/aruco_route_follow.md) |
| 2026-10 | 感知與定位架構草案 | [perception_architecture.md](Code/Server/docs/perception_architecture.md) |

## 來源與授權

改裝自 [Freenove 4WD Smart Car Kit for Raspberry Pi](https://github.com/Freenove/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi)，
原廠的教學 PDF、圖片和範例程式都保留在這裡，授權是 [CC BY-NC-SA 3.0](LICENSE.txt)。
