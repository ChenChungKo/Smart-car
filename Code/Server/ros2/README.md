# 車子的 ROS 2（Jazzy，Docker 裡的 Ubuntu 24.04）

Freenove 4WD 麥克納姆輪小車的 ROS 2 版本，包含感測器、底盤、定位（卡爾曼濾波器）、動作（`/turn`、`/drive`）、
繞坡道任務（`/lap`）和光達（LSLIDAR N10）。

ROS 節點直接使用 `Code/Server` 裡原本的程式（以下稱「第一代」），所以車子在 ROS 裡的行為和原本的工具相同。

**目前狀態（2026-12-28）**

| 部分 | 狀態 |
|---|---|
| 感測器、底盤、里程計、卡爾曼濾波器 | ✅ 12/10 實車：停車時濾波器和三支相機的標籤定位差 1–2 cm |
| `/turn`、`/drive` | ✅ 實車（`/lap` 使用） |
| `/lap` 繞坡道 | ✅ 12/27 實車 4 圈都跑完（92、85、98、94 s）；12/14 連續 2 圈（113 s、90 s） |
| 標籤重複觀測降權、繞回路線預先規劃 | ✅ 12/27 的 4 圈都有用到 |
| 左右相機也參與定位（`cameras:=gimbal,right`、`sides:=true`、`sides:=choose`） | ✅ 12/27 實車各跑 1 圈（85、98、94 s）；預設關閉，次數太少，還不能說哪一種比較準 |
| 輪子的守護 | ✅ 12/26 實車：按 Ctrl+C 0.10 秒內停輪，強制關掉 base_node 0.05 秒內停輪 |
| 遙控小視窗（teleop_panel）12/23 的修改 | ⏳ 還沒上車 |
| 光達＋車身過濾＋slam_toolbox | ⏳ 桌上測過，還沒裝上車 |
| 「車上 IMU」視窗顯示 ROS 的資料（場地地圖／光達地圖切換） | ⏳ 12/23 用錄影和不動輪子的整車啟動測過，還沒邊開車邊用 |
| Nav2 | ⏳ 只在桌上測過，有已知問題（見〈Nav2〉） |

---

# 一、系統架構

## 1. 硬體

| 類別 | 部件 | 備註 |
|---|---|---|
| 運算 | Raspberry Pi 5 | ROS 2 跑在 Docker 容器裡 |
| 底盤 | 4 個麥克納姆輪、1:120 直流減速馬達 | **沒有編碼器**；可前後、橫移、原地轉 |
| 姿態 | GY-95T 九軸 IMU（USB 序列埠） | 航向用陀螺儀，不用磁力計 |
| 相機 | 雲台 USB（左右、上下可轉）、左右 USB 魚眼、車頭和車尾 CSI | USB 相機最多同時開 2 支 |
| 距離 | 超音波（裝在雲台上，跟著左右轉） | |
| 光達 | LSLIDAR N10（USB 轉接板） | 還沒裝上車 |
| 電源 | 電池電壓（ADC） | 里程計依電壓換算車速 |
| 場地 | 139 × 140 cm，牆上 8 個 ArUco 標籤 | 積木障礙物、藍色坡道（可開上去） |

## 2. 三層：感知、規劃、控制

| 層 | 回答的問題 | 節點 |
|---|---|---|
| **感知** | 周圍有什麼、車子在哪 | imu_node、ultrasonic_node、battery_node、相機節點、光達驅動、tag_localizer、odom_node、卡爾曼濾波器（ekf_filter_node）、arena_map、slam_toolbox |
| **規劃** | 要去哪、怎麼走 | lap_node（任務流程，加上 body_plan 依車身外形找路線） |
| **控制** | 怎麼讓車照著走 | motion_node（`/turn`、`/drive`，含安全停止）、base_node（陀螺儀轉速回授、馬達）、gimbal_node |

```
感知   感測器：IMU、超音波、電池、相機、光達
         ├─ odom_node：用指令、電池、陀螺儀推算位置（/odom）
         ├─ tag_localizer：相機看牆上標籤算位置（/tag_pose）
         └─► 卡爾曼濾波器：合併成「車子在場地的位置」（/odometry/filtered）
                 │
                 ▼
規劃   lap_node：決定下一段，例如「轉 35°，再前進 28 cm」
                 │ action /turn、/drive
                 ▼
控制   motion_node ─► /cmd_vel ─► base_node（陀螺儀回授）─► 4 個馬達
```
（這張圖的箭頭是**資料流向**，和下面 TF 樹的箭頭意思不同。）

## 3. 和第一代程式的關係

ROS 2 不是重寫，而是把第一代的程式包成節點，第一代的資料夾不能刪。

- **節點 import 第一代的模組**：
  - 硬體驅動：`imu.py`、`motor.py`、`patrol/drive.py`、`route_motion.py`、`servo.py`、`ultrasonic.py`、`adc.py`、
    `foot_cam.py`、`csi_shm.py`；
  - 標籤定位：`aruco_localizer.py`；
  - 坡道模型：`tools/ramp_track.py`；
  - 繞坡道：`tools/ramp_lap.py`、`body_plan.py`、`explore_map.py`、`ahead.py`等。
- **主機上的程式**：容器打不開 CSI 相機，所以 `run.sh` 會先在 Pi 上執行 `tools/csi_bridge.py`，畫面經 `/dev/shm`
  交給容器裡的 csi_camera_node。
- **共用的設定和資料**：
  - `car_nav.json`：車身尺寸、感測器安裝位置、校正值；
  - `arena_map.json`：場地和牆上標籤；
  - `gimbal_home.json`、`calibration_patterns/`：雲台、相機校正；
  - `route_follow_debug/lap_map/`：`/lap` 用的地圖，由第一代的 explore_map 建立。

**兩種模式不能同時用同一個硬體**：
- **不開 ROS**：原本的工具（建圖、繞坡道、「車上 IMU」視窗）完全照舊。
- **開 ROS**：IMU、馬達、雲台、超音波、相機都由節點負責，這時不要再開會用到這些硬體的工具。
- 「車上 IMU」視窗可以留著：`car.launch.py` 一啟動，它會讓出 IMU 和相機，改顯示 ROS 的資料（見〈用「車上 IMU」視窗看〉），
  並擋住「開始建圖」「繞坡道 3 圈」兩個按鈕；ROS 結束後自動接回來。
- 兩邊不會同時控制輪子（`wheel_guard.py`）：輪子一次只給一支程式，launch 執行時屬於 ROS（不管有沒有 `armed`）。
  - 工具正在用車上的硬體時，`run.sh` 不會啟動 `car.launch.py`，會寫出是哪一支、怎麼結束。只做離線分析的程式不影響。
  - ROS 執行時，從終端機開建圖、繞坡道或其他會動輪子的工具，會被拒絕。
- 電池監控視窗兩種模式都可以開著。

## 4. TF 座標樹

```
map（場地：左下角兩面牆的內側交點）
 └─ odom                              卡爾曼濾波器（修正量；lidar:=slam 時改由 slam_toolbox）
     └─ base_footprint                odom_node（推算：平滑、會漂移）
         └─ base_link                 imu_node（車身的 roll、pitch；坡道上抬高）
             ├─ body、wheel_lf/lr/rf/rr
             ├─ imu_link
             ├─ front/rear/left/right_camera_link → *_camera_optical
             ├─ gimbal_pan_link → gimbal_tilt_link → gimbal_camera_link → gimbal_camera_optical
             ├─ sonic_pan_link → sonic_link
             │      以上由 robot_state_publisher 依車子模型發布；雲台、超音波的轉角來自 gimbal_node
             └─ laser                 static_transform_publisher（只有開光達時；位置由 lidar_pose 給）
```

實際的 TF 樹（2026-12-16，`car.launch.py rviz:=false lidar:=scan lidar_driver:=own`，用 rqt_tf_tree 存的；
固定的段落頻率顯示為 10000，`laser` 是預設位置，光達還沒裝上車）：

![TF 樹](docs/tf_tree.png)

- **軸向**依 REP 103：x 朝前、y 朝左、z 朝上；公尺、弧度；逆時針為正。相機的 `_optical` 座標系是影像慣例：
  z 朝前、x 朝右、y 朝下。
- **map / odom / base_link 三層**依 REP 105：
  - `odom`：連續平滑，給短時間的控制用（`/drive` 用 `/odom` 量走了多遠）；
  - `map`：長期準確但修正時會跳，給規劃用（`/lap` 讀濾波器的位置）。
  - 濾波器只發布 `map → odom` 這段修正量，所以標籤修正時 `/odom` 不會跳。
- `base_footprint` 在車身中心正下方的地面。`map` 的 x 沿下方藍牆、y 沿左邊灰牆。
- **車子模型由 `car_nav.json` 產生**（`car_bringup/urdf.py`）：重新校正一個部件，ROS 就跟著改。模型描述實體構造，
  所以沒開的感測器（例如左右相機）也會出現在 TF 上。
- **每段 TF 只能有一個發布者**：`lidar:=slam` 時 slam_toolbox 發布 `map → odom`，標籤定位和濾波器就不開，
  `map` 原點變成車子起步的位置。`lidar:=both` 時 `map → odom` 仍由濾波器發布，slam_toolbox 不發布 TF，
  它的地圖用自己的座標 `lidar_map`（不在 TF 樹上）。
- `tilt:=false` 時 `base_link` 固定平放在 `base_footprint` 上。

## 5. 通訊介面

### Topic（持續的資料流）

| Topic | 型別 | 發布者 | 內容 |
|---|---|---|---|
| `/imu/data` | sensor_msgs/Imu | imu_node | 姿態、轉速、加速度（車子的軸向） |
| `/imu/mag`、`/imu/temperature`、`/imu/module_rpy` | | imu_node | 磁場、溫度、模組自己算的角度（比對用） |
| `/ultrasonic` | sensor_msgs/Range | ultrasonic_node | 超音波距離，量不到是 `+inf`（REP 117） |
| `/battery` | sensor_msgs/BatteryState | battery_node | 電池電壓 |
| `/camera/<gimbal\|left\|right\|front\|rear>/image_raw`、`camera_info` | sensor_msgs/Image、CameraInfo | 相機節點 | 影像和魚眼校正參數 |
| `/scan` | sensor_msgs/LaserScan | 光達（車上時經 laser_filters） | 光達掃描，已去掉打到車身的點 |
| `/joint_states` | sensor_msgs/JointState | gimbal_node | 雲台、超音波的實際轉角 |
| `/cmd_vel` | geometry_msgs/Twist | motion_node、teleop | 速度指令 |
| `/base/cmd_applied` | geometry_msgs/TwistStamped | base_node | 實際給輪子的速度（限速、逾時之後） |
| `/base/wheel_pwm` | std_msgs/Int32MultiArray | base_node | 4 輪 PWM |
| `/gimbal/pan_deg`、`/gimbal/tilt_deg` | std_msgs/Float64 | motion_node、lap_node、手動 | 雲台角度指令（度；+ 左、+ 上） |
| `/odom` | nav_msgs/Odometry | odom_node | 推算的位置和速度 |
| `/tag_pose`、`/tag_pose/<相機>` | geometry_msgs/PoseWithCovarianceStamped | tag_localizer | 標籤算出的位置（場地座標，附誤差） |
| `/set_pose` | geometry_msgs/PoseWithCovarianceStamped | tag_localizer | 濾波器跟丟時，要它從這裡重來 |
| `/pose_measured` | geometry_msgs/PoseWithCovarianceStamped | lap_node | 用牆的回波量到的位置，濾波器從這裡重來 |
| `/echo_pose` | geometry_msgs/PoseWithCovarianceStamped | lap_node | 停車時用牆的回波量到的 x 或 y，濾波器和標籤一起加權 |
| `/side_cameras/looking` | std_msgs/Bool | side_cameras_node | `sides:=choose`：左右相機還沒看完，`/lap` 會等它 |
| `/pose_unconfirmed` | std_msgs/Bool | tag_localizer | 平移後，標籤還沒確認車子停在哪裡 |
| `/odometry/filtered` | nav_msgs/Odometry | 卡爾曼濾波器 | 融合後的位置 |
| `/map`、`/arena_markers`、`/track` | | arena_map（slam 時 `/map` 由 slam_toolbox） | 地圖、牆和標籤、走過的軌跡 |
| `/lidar_map`、`/pose` | nav_msgs/OccupancyGrid、geometry_msgs/PoseWithCovarianceStamped | slam_toolbox（`lidar:=both`；`/pose` 在 `slam` 時也有） | 只用光達建的地圖、車子在那張圖上的位置（原點＝起步的位置） |
| `/lap/plan`、`/lap/trail`、`/lap/goal`、`/lap/ramp` | | lap_node | 規劃路線、走過的位置、目標、坡道（給 rviz） |
| `/tf`、`/tf_static` | tf2_msgs/TFMessage | 見〈TF 座標樹〉 | 座標轉換 |

### Action（要花時間、會回報進度、可以取消；型別在 `car_interfaces`）

| Action | 伺服器 | 做什麼 |
|---|---|---|
| `/turn` | motion_node | 原地轉指定角度，依陀螺儀判斷 |
| `/drive` | motion_node | 前進、後退、橫移指定距離，保持航向；可越過坡道 |
| `/lap` | lap_node | 繞坡道指定圈數；`dry_run` 只規劃不開 |

### Service（一問一答）

| Service | 提供者 | 用途 |
|---|---|---|
| `/set_pose`、`/toggle`、`/reset`、`/enable` | 卡爾曼濾波器（robot_localization） | 設定位置、暫停、重設 |
| `/lidar_node/motor` | lidar_node（`lidar_driver:=own`） | 光達馬達開（true）關（false） |
| `/slam_toolbox/save_map` | slam_toolbox | 存地圖 |

## 6. 節點細節

| 節點 | 硬體 / 沿用的程式 | 發布 | 訂閱 |
|---|---|---|---|
| imu_node | GY-95T / imu.py | `/imu/data`、`/imu/mag`、`/imu/temperature`、`/imu/module_rpy`（模組自己算的角度，弧度）；TF base_footprint→base_link（車身的 roll、pitch，扣掉開機時的水平；`tilt:=false` 關掉）。啟動時沒接 IMU 會一直等，接上就繼續 | |
| base_node | 4 個馬達 / motor.py + patrol/drive.py 的 Wheels；轉速用陀螺儀回授 | `/base/cmd_applied`、`/base/wheel_pwm` | `/cmd_vel`、`/imu/data` |
| odom_node | （計算）指令 × 電池對應車速 − 起步損失 1.2 cm + IMU 航向；平移不乘電池倍率、起步損失 0.5 cm | `/odom`、TF odom→base_footprint | `/base/cmd_applied`、`/imu/data`、`/battery` |
| gimbal_node | 雲台伺服 / servo.py | `/joint_states`（雲台相機實際轉角＝指令 × gimbal_tags 左右比例；超音波轉角＝指令） | `/gimbal/pan_deg`（+ 左）、`/gimbal/tilt_deg`（+ 上） |
| ultrasonic_node | 超音波 / ultrasonic.py；0.5 秒沒有回音（例如電路板沒電）就不發布 | `/ultrasonic` | |
| battery_node | 電池電壓 / adc.py；沒有電池時 `present` 是 false、電壓可能是 NaN，要先看 `present` | `/battery` | |
| usb_camera_node | USB 相機 / foot_cam.py（錯位畫格用 camera_panel.is_torn 濾掉） | `/camera/<gimbal\|left\|right>/image_raw`、`/camera/<…>/camera_info`（魚眼 equidistant，calibration_patterns 的 K、D） | |
| side_cameras_node | 左、右 USB 相機輪流（`sides:=true`），或由 camera_schedule.py 選（`sides:=choose`）；預設不開：停車後各拍一張，行車時關著、只保持不進入省電（v4l2_still.py 直接用 V4L2，開關一支 0.4 秒；驅動程式標示損壞的畫面不用） | `/camera/<right\|left>/image_raw`、`/camera/<…>/camera_info` | `/odom`、`/pose_unconfirmed`；choose 時再加 `/odometry/filtered`、`/tag_pose/<相機>`、`/joint_states` |
| csi_camera_node | 車頭/車尾 CSI 相機 / 主機上的 tools/csi_bridge.py（aruco_localizer.CsiGrabber，1280×960）經 /dev/shm（csi_shm.py） | `/camera/<front\|rear>/image_raw`、`/camera/<…>/camera_info`（每秒 4 張） | |
| tag_localizer | 牆上標籤 / aruco_localizer.py（雲台、車頭、車尾相機，`cameras:=gimbal,right` 時加上右相機，`sides:=true` 時加上左右相機；雲台靜止時的畫面；每支每秒最多 2 張；影像用 reliable 接收，只留最新一張——12/11 桌上 30 秒：best effort 車頭 57–77 張、車尾 9–26 張，reliable 123–150 張，CPU 52% → 85% 一核；擬合允許車子稍微傾斜、高度稍有不同（`fit_tilt`，12/14：離標籤 18 cm 時平貼地面的擬合差 3–5 cm、6°，改後 1.5 cm 內）；車子和雲台都沒動、看到同一組標籤時，同一支相機 `repeat_window_s`（5 秒）內第 k 筆的 σ 乘上 √(k(k−1))，加起來最多算兩筆，濾波器才不會被同一個偏差的位置越平均越有自信） | `/tag_pose`、`/tag_pose/<相機>`（map 座標，附誤差）；濾波器跟丟時 `/set_pose` | `/camera/<gimbal\|front\|rear\|right\|left>/image_raw`、`/joint_states`、`/imu/data`、`/odom`、`/odometry/filtered`、TF |
| ekf_filter_node | robot_localization 卡爾曼濾波器（參數在 car_bringup/ekf_params.py） | TF map→odom、`/odometry/filtered` | `/odom` 速度、`/imu/data` 轉速、各相機的 `/tag_pose/<相機>` |
| motion_node | 原地轉指定角度、直走／平移指定距離（action `/turn`、`/drive`，型別在 car_interfaces）；超音波太近、碰到坡道、側傾，或 IMU、超音波、里程計沒資料就停；轉向學到的滑行時間存在 `ws/state/motion_node.json`，下次開機沿用 | `/cmd_vel`、`/gimbal/pan_deg` | `/imu/data`、`/odom`、`/ultrasonic`、`/joint_states` |
| lap_node | 繞坡道（action `/lap`）：tools/ramp_lap.py 的流程和路線規劃原封不動（存好的地圖 route_follow_debug/lap_map、body_plan 依車身外形找路、一段一段開、每段停下重新定位），開車用 `/turn`、`/drive`，位置用卡爾曼濾波器（不夠確定時照原本用牆的回音，再不行就雲台轉一圈找標籤），坡道腳用車頭相機；地圖這階段不更新；繞回去的路線在對齊、爬坡時就在背景先算好（從預計落地的位置），之後每圈沿用上一圈（或 dry run）的路線；偏離路線時先在 30 cm 內找原路線上的點接回（0.3 秒），接不回才整條重算（12/14 下坡後每次重算 10–16 秒） | `/turn`、`/drive`（action client）、`/gimbal/pan_deg`、`/lap/plan`、`/lap/trail`、`/lap/goal`、`/lap/ramp`（手動給定的坡道：黃色虛線框；dry run 時加上越過坡道的黃線；不是感知到的） | `/odometry/filtered`、`/ultrasonic`、`/camera/front/image_raw`（只在找坡道腳時）、`/battery` |
| arena_map | arena_map.json + 建圖工具存的 map.yaml/map.pgm | `/map`、`/arena_markers`（牆、標籤、起點）、`/track` | `/odometry/filtered` |
| gui_bridge | 給「車上 IMU」視窗：只讀 topic，寫成 `/dev/shm/car_live.json` 和 `/dev/shm/car_ros/` 裡的檔案（視窗不是 ROS 程式）；視窗關著時不寫、也不訂閱相機和 IMU。前相機直接讀 csi_bridge 的共用記憶體 | 無 | `/map`、`/lidar_map`、`/pose`、`/odom`（有光達地圖時）、`/odometry/filtered`、`/imu/*`、`/base/wheel_pwm`、`/scan`、`/camera/gimbal/image_raw`、`/lap/plan`、`/lap/goal` |
| robot_state_publisher | 車子模型：由 car_nav.json 的安裝位置產生（car_bringup/urdf.py） | `/tf`、`/robot_description` | `/joint_states` |
| 光達驅動 | 鐳神官方 lslidar_driver（預設）或 car_bringup/lidar_node；車上時加 laser_filters 去掉車身 | `/scan` | |

**卡爾曼濾波器**（map→odom）：
- 里程計的速度、陀螺儀轉速、各相機的標籤定位，依各自的誤差合併；
- 繞圈停車時，超音波對著 60 cm 內的牆量到的 x 或 y 也是一項量測（`/echo_pose`，1 sigma 1.1 cm）；
- 照片晚到也會插回拍照的時間點（保留 2 秒歷史）；
- 和目前估計差超過 5 個標準差的標籤定位不採用；
- 連續 3 張這樣的定位彼此一致（例如車被手搬走），tag_localizer 會用 `/set_pose` 讓濾波器從那裡重新開始；
- 平移時若一對對角輪正好壓在地板接縫上，常會斜滑（12/26 實車 16 次有 12 次，前後最多偏 15 cm；其他位置 28 次 0 次），里程計看不出來：平移後車子一停，等兩個畫面（兩支相機，或雲台的兩個角度）的定位一致（只有一個畫面看得到近的標籤時，要連續兩張一致、車頭方向也和陀螺儀相符），就和濾波器的位置依誤差加權，從那裡重新開始；在那之前 `/pose_unconfirmed`（std_msgs/Bool）是 true，繞圈會等它；標籤看不到時，繞圈用超音波量側面的牆：橫向走足了就是沒斜滑，把量到的位置用 `/pose_measured` 告訴 tag_localizer；
- `ekf:=false` 改回 tag_localizer 直接套用每張誤差 ≤ 6 cm 的定位。
- 12/10 實車：車停場地中央，雲台 7 個角度的 `/tag_pose` 和主機原本程式差 0–1.5 cm；角度之間差 6–10 cm（誤差模型 1 sigma 約 5 cm）。

**里程計**在坡道上照 tools/ramp_track.py 的 `slope_speed` 算：上坡減、下坡加 0.32 m/s × sin(坡度)（21 次過坡道的紀錄求出），取水平分量，高度放在 `/odom` 的 z
（imu_node 用它抬高 base_link）。

---

# 二、使用方法

所有指令都在 Pi 的終端機執行，先進入這個資料夾：
```bash
cd ~/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server/ros2
```

## 1. run.sh：進入 ROS 2 環境

Pi 跑的是 Debian，ROS 2 Jazzy 裝在 Docker 容器（`car_ros:jazzy`）裡。`run.sh` 會開一個容器並執行你給的指令：

```bash
./run.sh                                          # 進入容器的終端機，可以連續打 ROS 指令，exit 離開
./run.sh ros2 topic list                          # 執行一個指令，做完就離開
./run.sh 'ros2 action send_goal /lap car_interfaces/action/Lap "{laps: 1}"'   # 指令裡有引號、大括號時整行用單引號包起來
```

它做了這些事：
- 讓容器使用 Pi 的硬體（`/dev`、`--privileged`）；
- 和 Pi 共用網路（`--net=host`），不同終端機開的 ROS 程式才能互相溝通；
- 視窗（rviz、rqt、teleop_panel）顯示在 Pi 桌面上，VNC 也看得到；
- `ws/` 掛成容器裡的 `/ws`，`Code/Server` 掛成 `/car`；
- 啟動 `car.launch.py` 時，先在 Pi 上啟動 `tools/csi_bridge.py`（記錄在 `/tmp/car_csi_bridge.log`），launch 結束時一起關掉；
- 結束後把 `ws/` 裡新檔案的擁有者改回 pi，並刪掉容器。

**每打一次 `./run.sh` 就是一個新容器**。終端機 1 跑 launch、終端機 2 下指令，兩者透過共用的網路溝通，
不用「接進」終端機 1。容器裡只有 `/ws`、`/car` 底下的檔案會留下來。

## 2. 啟動整台車：car.launch.py

```bash
./run.sh ros2 launch car_bringup car.launch.py                    # 只讀感測器，輪子和雲台不動，開 rviz2
./run.sh ros2 launch car_bringup car.launch.py armed:=true        # 可以開車
./run.sh ros2 launch car_bringup car.launch.py cameras:=gimbal,left rviz:=false
./run.sh ros2 launch car_bringup car.launch.py armed:=true cameras:=gimbal,right   # 定位多用右相機（預設不用）
./run.sh ros2 launch car_bringup car.launch.py armed:=true sides:=true             # 5 支相機定位：停車時左右輪流拍（預設不用）
```

右相機旁邊的牆上有標籤時，不用轉雲台就能定位（11/09 的 21 個尺量位置：中位數差 1.1 cm，標籤在 55 cm 內時最多 1.8 cm）。
`cameras:=gimbal,left` 的左相機只給畫面、不參與定位：它會送出錯位的畫面，12/27 互換 Pi 上的插孔後確定是這支相機本身或它固定的線有問題，準備換新的。
`sides:=` 會用左相機，但會避開錯位的畫面。

`sides:=true`：雲台、車頭、車尾一直開；左右相機在每次停車後各開一下、拍一張（停車後約 0.5 秒和 0.9 秒），車子一動就關。
三支 USB 相機不能同時開（雲台一轉 USB 會斷線），所以同時最多開兩支；平移後位置還沒確認時，左右會多拍幾輪（最多 4 輪）。

`sides:=choose`：由 `camera_schedule.py` 決定要不要開左或右相機、先開哪支，以及 `/lap` 需要看標籤時雲台轉到哪個角度。
分數 = 可靠度（在附近看過幾次、成功幾次）× 預期減少的位置誤差 ÷ 需要的秒數；位置夠準（3 cm、3°）就不開。
每次停車的選擇會印在 launch 的終端機（`stand (x,y) …`）。學到的可靠度只留到這次 launch 結束。

launch 的終端機要一直開著，按 Ctrl+C 會關掉全部節點。要叫車子做事時，另開一個終端機下指令。
不要直接關掉終端機視窗：容器會留在背景繼續跑。這時用下面這行結束（等於按 Ctrl+C）。不要用 `docker stop`：它等 10 秒後強制砍掉，
節點沒有機會收尾，光達馬達會繼續轉。

```
docker ps -q | xargs -I{} docker exec {} pkill -INT -f "bin/ros2 launch"
```

**輪子的守護**：馬達板會一直保持最後收到的 PWM，所以另外有一支小程式（`wheel_guard.py --guard`，自動啟動）看著：
- 控制輪子的程式當掉或被強制關掉：約 0.06 秒內停輪。第一代工具也適用（都經過 `motor.py`）。
- 停車指令沒有寫進馬達板：守護會一直重試，直到停下來。第一代工具也適用。
- base_node 當住超過 0.6 秒：停輪；恢復後會照當時的 `/cmd_vel` 繼續。第一代工具沒有這一項。
- base_node 結束時，整個 launch 會一起結束。
- 狀態：`python3 wheel_guard.py`（在 Code/Server）；紀錄：`/tmp/car_wheel_guard.log`。
- 擋不住的情況：Pi 本身當機或斷電，而馬達板還有電。這時要關車上的電源開關。

| 參數 | 值 | 預設 | 說明 |
|---|---|---|---|
| `armed` | `false`、`true` | `false` | `false` 時輪子和雲台不動，只發布「會送出的指令」 |
| `cameras` | `none`、`gimbal`、`left`、`right`，逗號分隔 | `gimbal` | USB 相機，**最多兩支，不要三支全開** |
| `csi` | `none`、`front`、`rear`，逗號分隔 | `front,rear` | CSI 相機。原本工具的組合是「雲台 + 兩支 CSI」，側邊 USB 不開 |
| `rviz` | `true`、`false`、`drive` | `true` | `drive` 每秒畫 10 次，開車時用。12/11 量測（車停著）：舊設定吃一核的 37%、`true` 33%、`drive` 19% |
| `localize` | `true`、`false` | `true` | 標籤定位 |
| `ekf` | `true`、`false` | `true` | 卡爾曼濾波器；`false` 時 tag_localizer 直接發布 map→odom |
| `map` | `latest`、`<map.yaml 路徑>`、`""` | `latest` | rviz 顯示的地圖：最新一張 explore_map 的圖；`""` 只畫牆 |
| `tilt` | `true`、`false` | `true` | 車身傾斜進 TF |
| `gui` | `true`、`false` | `true` | 給「車上 IMU」視窗的資料（gui_bridge） |
| `lidar` | `none`、`scan`、`slam`、`both` | `none` | 光達：只出 `/scan`；用 slam_toolbox 建圖；或標籤定位和光達建圖同時跑（見〈光達〉） |
| `lidar_driver` | `official`、`own` | `official` | 鐳神官方驅動，或我們自己的 lidar_node |
| `lidar_pose` | `"x,y,z,yaw_deg"` | `"0,0,0.15,0"` | 光達在 base_link 上的位置，**裝好後要量** |
| `lidar_port` | 序列埠 | by-id 路徑 | 通常不用改 |
| `lidar_range_min` | 公尺 | `0.03` | 比這近的點丟掉 |

**用「車上 IMU」視窗看**（比 rviz 省）：`rviz:=false` 啟動，桌面圖示「車上 IMU」照常開。姿態、航向、相機、馬達指令、
地圖和軌跡都是 ROS 的資料。地圖上面兩個按鈕只切換畫面，不會開關光達或讓車子動：
- **場地地圖**：arena_map 的地圖、牆和標籤，位置來自濾波器（標籤）。原點＝場地左下角。
- **光達地圖**：slam_toolbox 只用光達建的圖，不畫已知的牆和標籤，自動縮放。原點＝起步的位置。要 `lidar:=both` 或 `slam`；
  沒有地圖時畫面上會寫原因。
- 視窗的「停止」停不了 ROS：停車用 teleop_panel 的「停止」，結束在 launch 的終端機按 Ctrl+C。
- CPU（12/23，車停著，整台 Pi）：ROS 不開畫面 36–39%；開這個視窗約再加 8 個百分點，開 rviz 約再加 19 個。
  最大的一塊是 tag_localizer（一核的 54–57%；找標籤改成只二值化一次之前是 90%，整台 48%）。

rviz 也可以在車子跑的時候自己開關：
```bash
./run.sh rviz2 -d /ws/install/car_bringup/share/car_bringup/rviz/car.rviz
```
- 雲台相機畫面和 IMU 方塊預設不顯示，需要時在 Displays 勾選；
- 黃色虛線框是坡道（lap_node 一啟動就畫）；黃線是 dry run 時越過坡道那段；紫色是接下來要開的路線；
  橘色是走過的位置；
- 車上只畫青色的濾波器位置（「Kalman filter」顯示位置與誤差範圍，「Kalman track」是走過的軌跡）。
  標籤定位「Tag pose」預設不顯示。

## 3. 手動開車（整台車要用 `armed:=true` 啟動）

**鍵盤遙控**（另開一個終端機）：
```bash
./run.sh ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.15 -p turn:=0.8
```
`i` 前進、`,` 後退、`j`/`l` 原地左右轉、`J`/`L`（Shift）左右橫移、`k` 停。放開按鍵 0.5 秒後車子會自己停；
速度上限 0.2 m/s、60 度/秒。

**遙控小視窗**（轉指定角度、走指定距離，用陀螺儀保持航向）：
```bash
./run.sh ros2 run car_bringup teleop_panel
```
- 方向鍵上下：按住前進、後退，一次最多 6 秒（要繼續就放開再按）；視窗失去焦點就停。
- 左右：轉 15°，加 Shift 轉 90°；按住不放只算一次。
- 「停」按鈕、空白鍵：停下來，並取消正在跑的 `/lap`、`/turn`、`/drive` 和 Nav2。
- IMU（或走指定距離時的里程計）沒有資料就停，視窗上會寫原因。

## 4. 動作：/turn、/drive

```bash
./run.sh ros2 action send_goal /turn car_interfaces/action/Turn "{angle_deg: 90}" --feedback
./run.sh ros2 action send_goal /drive car_interfaces/action/Drive "{way: forward, distance_m: 0.3, sonic_gap_m: 0.04}" --feedback
```
- `/turn`：`angle_deg` + 為左轉。
- `/drive`：
  - `way`：`forward`、`back`、`left`、`right`；
  - `sonic_gap_m`：超音波轉向行進方向，離障礙物剩這麼多就停（負值不看）；
  - `aim_deg`：行進時對準「起點航向 + aim_deg」；
  - `until_level`：從平地出發要先上坡再下坡、回到平地才停（越過坡道）；從坡上出發則一平就停。這時
    `distance_m` 只是上限。
- 會自己停的情況：超音波太近、從平地開上斜坡（除非 `onto_slope`）、側傾超過 6°、IMU 沒資料、超時、被取消。
- 要看超音波時（`sonic_gap_m` ≥ 0），先確認雲台已經轉向行進方向（`/joint_states`），2 秒內沒轉到或 gimbal_node 沒在跑就不出發；
  途中雲台被轉走也會停。伺服馬達沒電時量不出來，所以 S2 要打開。
- 同樣要看超音波時，`/ultrasonic` 1 秒沒資料就停，一開始就沒資料則不會出發。12/14 實車紀錄裡最久只斷過
  0.70 秒。
- 一次只做一個動作，新指令會被拒絕。

**實測轉向和直行準不準**（車子要看得到標籤；一次一個動作）：
```bash
./run.sh ros2 run car_bringup motion_check turn 90         # 度，+ = 左轉
./run.sh ros2 run car_bringup motion_check forward 0.3     # 公尺；back、left、right 也可以
./run.sh ros2 run car_bringup motion_check summary         # 列出測過的全部和平均誤差
```
動作前後各停 2.5 秒，把三支相機的標籤定位合併（和里程計、陀螺儀無關），算出實際轉了幾度、走了幾公分；
結果累積在 `ws/log/motion_check.csv`。

## 5. 繞坡道：/lap

車先放在坡道前面，整台車用 `armed:=true` 啟動：
```bash
./run.sh ros2 launch car_bringup car.launch.py armed:=true map:=/car/route_follow_debug/lap_map/map.yaml
./run.sh 'ros2 action send_goal /lap car_interfaces/action/Lap "{laps: 1, dry_run: true}"'   # 只規劃，不會動：rviz 畫出繞回坡道前的路線
./run.sh 'ros2 action send_goal /lap car_interfaces/action/Lap "{laps: 1}" --feedback'      # 真的開；Ctrl+C 會取消並停車
```
- 坡道位置是**手動給定**的 lap_node 參數 `ramp_line_m`（1.27）、`ramp_feet_m`（[0.365, 1.11]）。
  建圖（tools/explore_map.py）結束後，`tools/ramp_side.py` 會自己找坡道並顯示出來，但 `/lap` 還不讀它。
- 每次的紀錄在 `ws/log/lap/<時間>/`：console.log、trail.json；真的開車的那幾次還有 `bag/`，包含里程計、濾波器、
  IMU、各相機的標籤定位、輪子指令、雲台、超音波、電池、TF、規劃路線和 /turn /drive 的回報。不錄影像，一圈約
  10 MB；lap_node 參數 `record_bag:=false` 可關掉。
- 事後看：`./run.sh ros2 bag info /ws/log/lap/<時間>/bag`。

## 6. 光達（LSLIDAR N10，原廠確認；用附的 USB 轉接板）

**單獨測光達**（不在車上）：
```bash
./run.sh ros2 launch car_bringup lidar.launch.py               # 只看掃描（rviz 固定座標 laser，格子 10 cm）
./run.sh ros2 launch car_bringup lidar.launch.py slam:=true    # slam_toolbox 建圖，沒有里程計：拿著慢慢移動
```
參數：`driver`（`official`／`own`）、`slam`、`rviz`、`port`。

**裝在車上**：
```bash
./run.sh ros2 launch car_bringup car.launch.py lidar:=scan lidar_pose:="x,y,z,0"     # 只出 /scan
./run.sh ros2 launch car_bringup car.launch.py armed:=true lidar:=slam lidar_pose:="x,y,z,0" rviz:=drive   # 建圖
./run.sh ros2 launch car_bringup car.launch.py armed:=true lidar:=both lidar_pose:="x,y,z,0" rviz:=false   # 兩張地圖同時，用「車上 IMU」視窗切換
```
- `lidar_pose`：光達中心在 base_link 上的位置（公尺；x 向前、y 向左、z 是掃描面離地高度＝光達底座高度＋0.028；
  yaw 0＝三角形朝車頭）。`lidar_range_min`：車身被掃到時調大。
- `lidar:=slam`：slam_toolbox 用光達＋車子的里程計建圖。這時標籤定位和 arena_map 不開，map 座標的原點是車子起步的
  位置。slam_toolbox 在 Jazzy 是 lifecycle 節點，要 configure＋activate 才會收掃描（car_bringup/slam_params.py 的
  slam_nodes 會做）。
- `lidar:=both`：標籤定位照常（`/map`、TF 都不變），slam_toolbox 在旁邊用同一趟的掃描建自己的圖（`/lidar_map`、`/pose`），
  不發布 TF，兩邊互不影響，用來比較兩種方法。**兩者不融合**。兩張圖的原點不同，數字不能直接相減。
- 存地圖：`./run.sh ros2 service call /slam_toolbox/save_map slam_toolbox/srv/SaveMap "{name: {data: /ws/log/lidar_map1}}"`
- 車身過濾：laser_filters 的 LaserScanBoxFilter（box 在 base_link 上＝car_nav.json 的車身＋1.5 cm），驅動出
  `/lidar/scan_raw`，過濾後是 `/scan`。lidar.launch（光達不在車上）沒有過濾，驅動直接出 `/scan`。

**馬達（停轉）**：光達通電就轉。
- 官方驅動：`./run.sh ros2 topic pub --once /lidar/motor_control std_msgs/msg/Int8 "{data: 0}"`（1＝轉）。
  官方驅動自己結束時不會停轉，所以 launch 另外開了 lidar_off：按 Ctrl+C 時由它送停止指令。被強制關閉
  （kill -9、直接停掉容器）時還是會繼續轉。
- 自己的 lidar_node：`./run.sh ros2 service call /lidar_node/motor std_srvs/srv/SetBool "{data: false}"`；
  結束時會自動停轉。
- launch 開始 2 秒後會送一次「轉」，以防光達之前被停掉。剛啟動的前幾圈是錯的（光達先送約 0.12 s 假資料、轉速約
  1.5 s 才穩），所以 slam_toolbox 晚 4 秒才開（lidar_launch.py 的 SLAM_DELAY）。

**驅動**：
- 預設用**鐳神官方的 ROS 2 驅動**，`own` 是我們自己的 car_bringup/lidar_node（備用）。共用的部分在
  car_bringup/lidar_launch.py。
- 官方驅動不在 git 裡，新的機器要自己抓、套用修正、再編譯（見〈安裝與編譯〉）。
- 修正（patches/lslidar_driver_port_lost.patch）：原版拔掉 USB 後不報錯、吃滿一顆 CPU（100%）、永遠不會恢復；
  修正後會印「serial port ... lost (unplugged?) - exiting」並結束，launch 的 respawn 每 2 秒重開一次，插回去約
  3 秒後 `/scan` 恢復（實測）。

**其他**：
- port 用 `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CF0021745-if00`（預設）：拔插後轉接板可能變成 ttyACM1，
  by-id 的名字不會變。IMU 是 `/dev/ttyUSB0`，port 不要填它。
- 通訊：230400 bps、58 bytes 一包（N10 通訊協定 V1.1.1）。說明書寫的停轉指令 01 00 沒用，要用 03 00（官方驅動和
  lidar_node 都是 03 00）。
- 光達的角度從上往下看是順時針、0 度在頂上的三角形；`/scan` 已轉成 ROS 的逆時針，laser 座標的 x 就是三角形方向。

## 7. 看資料的工具

```bash
./run.sh ros2 node list                    # 現在有哪些節點
./run.sh ros2 topic list -t                # 有哪些 topic 和型別
./run.sh ros2 topic echo /ultrasonic       # 看資料（Ctrl+C 結束）
./run.sh ros2 topic hz /odom               # 每秒幾筆
./run.sh rqt_graph                         # 節點之間的連線圖
./run.sh ros2 run rqt_tf_tree rqt_tf_tree  # TF 樹（視窗，可存成圖片，要存在 /ws/log/ 底下）
./run.sh 'cd /ws/log && ros2 run tf2_tools view_frames'   # TF 樹存成 PDF（ws/log/frames_<UTC 時間>.pdf）
./run.sh ros2 run rqt_plot rqt_plot /imu/data/linear_acceleration/z /battery/voltage
./run.sh ros2 run rqt_image_view rqt_image_view /camera/gimbal/image_raw
./run.sh rqt                               # 全部外掛在同一個視窗（Plugins 選單）
./run.sh ros2 topic pub --once /gimbal/pan_deg std_msgs/msg/Float64 "{data: 30.0}"   # 雲台左轉 30 度（armed）
```
這些都要先有 launch 在跑。TF 圖若是空的（`frame_yaml='[]'`），表示當時沒有 launch 在跑。

## 8. Nav2（只在桌上測過，還沒上車）

和 `car.launch.py` 一起開：Smac 2D 在場地地圖上規劃，MPPI（全向）跟隨。不要和 `/lap`、`/turn`、`/drive`
同時用，它們都會送 `/cmd_vel`。
```bash
./run.sh ros2 launch car_bringup nav.launch.py
./run.sh ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
    "{pose: {header: {frame_id: map}, pose: {position: {x: 0.6, y: 0.5}, orientation: {w: 1.0}}}}" --feedback
```
已知問題：
- 地圖把坡道當障礙物，車在坡道後方時 MPPI 找不到不碰撞的路線；
- MPPI 起步和接近目標時速度很小（0.03–0.04 m/s），PWM 太低輪子不會轉。要先在 base_node 加死區補償，並在實車量出
  直行和橫移的最小 PWM。

---

# 三、安裝與編譯

- 修改 `Dockerfile` 後要重建映像檔：`./build.sh`。
- 節點的 main 用 `car_bringup/spin.py` 的 `spin()`，不要直接用 `rclpy.spin()`：在 launch 按 Ctrl+C，每個節點會收到兩次中斷
  （終端機一次、launch 轉送一次），第二次會打斷收尾。12/23 用假馬達測：base_node 停輪子停到一半被打斷，輪子會一直轉
  （24 次有 19 次）；改用 `spin()` 後 24 次都停。
- 修改節點程式（Python）不用重新編譯；新增檔案或 launch 後，在容器裡 `cd /ws && colcon build --symlink-install`。
- 容器裡的 OpenCV 是 pip 的 4.10（和 Pi 主機同版本；Ubuntu 的 4.6 沒有 ArucoDetector）。
- 鐳神官方光達驅動（`ws/src/lslidar_ros2` 被 .gitignore）：
  ```bash
  cd ws/src && git clone -b LS-S1_V1.0 https://github.com/Lslidar/Lslidar_ROS2_driver.git lslidar_ros2
  cd lslidar_ros2 && git checkout e23139673c34c51d07053837910020aaa81736fa && git apply ../../../patches/lslidar_driver_port_lost.patch
  cd ../../.. && ./run.sh 'cd /ws && colcon build --symlink-install --packages-select lslidar_msgs lslidar_driver'
  ```
- `ws/src/sllidar_ros2` 是思嵐 C1 的驅動。C1 在 12/22 到貨，已在 Pi 上單獨測過；`car.launch.py` 目前只支援 N10。

---

# 四、還沒做 / 要注意

**定位與感知**
- `/odom` 沒有輪子編碼器，是推算的，會累積誤差（共變異數隨距離加大：1 cm + 5 %），由標籤修正。
  12/10 實車：0.1、0.2 m/s 各前進後退 1 秒，和標籤量的距離差 −0.2 ~ +2.8 cm。
- imu_node 把**起跑時的姿勢當水平**。地板不平時，到別處相機的 TF 會歪（12/14 停車時 pitch 隨位置在 −1.6～+2.2°
  之間變化）。之後改成「地板斜度＋IMU 裝歪」的模型。
- imu_node 量陀螺儀偏差時會等車子靜止（啟動時雲台回中會晃車），最多等 20 秒。
- 用相機找障礙物（第一代的 foot_cam、scene_map）還沒搬進 ROS；`/lap` 的地圖跑的時候不更新。
- `/lap` 的坡道位置是手動給的；車子建圖後自己找到的位置（tools/ramp_side.py）還沒接上。
- 光達和標籤可以同時跑（`lidar:=both`），但還不能一起定位：光達的位置（`/pose`）沒有交給濾波器。計畫：和標籤、里程計、
  陀螺儀一起融合；地圖用多層（光達＋相機和 IMU 判斷坡道可通行）。

**硬體與數值**
- 超音波偶爾一啟動就完全沒有回波（12/27 開 7 次 ROS 遇到 1 次，原因還不清楚）。這時 `/lap` 會拒絕出發，關掉 launch 再開一次就好。
- 光達還沒裝上車，`lidar_pose` 是預設值；裝好量完後，建議把位置寫進 car_nav.json，讓它和其他感測器一樣由模型產生。
- 超音波的高度（urdf.py 的 SONIC_Z = 0.09 m）是估的，沒有量過；讀數比尺量短約 1.1 cm，還沒修正。
- 雲台方向 12/10 用畫面平移確認：pan + 向左、tilt + 抬頭（tilt_sign = 1）。tilt 回 0 時會差約 1°（伺服齒隙）。
- 轉速回授（base_node）：原地轉直接修 PWM（PI），並學一個整體偏移量（電壓會讓轉彎曲線整體平移）；移動時
  wz = 0 會保持航向。12/10 實車 8.0 V：要求 43° 轉 43–45°、57° 轉 64°（起步那一下會多轉）；直行偏航 ≤ 1.6°。
  `rate_feedback:=false` 回到開迴路。

**刻意保留的例外**
- `/gimbal/*_deg` 用「度」方便手動下指令；`/cmd_vel` 用 Twist（Jazzy 的 teleop 預設）；`/base/wheel_pwm` 用
  Int32MultiArray。
