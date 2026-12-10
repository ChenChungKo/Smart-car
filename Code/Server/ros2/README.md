# 車子的 ROS 2（Jazzy，Docker 裡的 Ubuntu 24.04）

ROS 節點直接使用 `Code/Server` 裡原本的程式（imu.py、motor.py、servo.py、ultrasonic.py、adc.py、foot_cam.py、
patrol/drive.py），所以車子在 ROS 裡的行為和原本的工具相同。

## 兩種模式，不能同時用同一個硬體
- **不開 ROS**：原本的工具（建圖、繞坡道、「車上 IMU」視窗）完全照舊。
- **開 ROS**：IMU、馬達、雲台、超音波、相機都由節點負責；這時不要再開會用到這些硬體的工具。
- 電池監控視窗兩種模式都可以開著。

## 常用指令（在 Pi 的終端機）
```bash
cd ~/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server/ros2

./run.sh                                  # 進入 ROS 2 環境（exit 離開）
./run.sh ros2 launch car_bringup car.launch.py                 # 整台車，只讀感測器，輪子和雲台不動，開 rviz2
./run.sh ros2 launch car_bringup car.launch.py armed:=true     # 輪子跟著 /cmd_vel、雲台跟著 /gimbal/*
./run.sh ros2 launch car_bringup car.launch.py cameras:=gimbal,left rviz:=false
```
- `armed`：`false`（預設，輪子和雲台不動，只顯示「會送出的指令」）或 `true`
- `cameras`：`none`、`gimbal`、`left`、`right`，用逗號分隔，預設 `gimbal`；**最多兩支，不要三支 USB 全開**
- `csi`：`none`、`front`、`rear`，預設 `front,rear`。容器打不開 CSI 相機（要 Pi 的 libcamera），`run.sh` 會在主機上自動啟動
  `tools/csi_bridge.py`，launch 結束時一起關掉（記錄在 /tmp/car_csi_bridge.log）。原本工具的組合是「雲台 + 兩支 CSI」，側邊 USB 不開。
- `rviz`：`true`（預設）或 `false`

### 鍵盤遙控（另開一個終端機，整台車要用 `armed:=true` 啟動）
```bash
./run.sh ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args -p speed:=0.15 -p turn:=0.8
```
`i` 前進、`,` 後退、`j`/`l` 原地左右轉、`J`/`L`（Shift）左右橫移、`k` 停。
放開按鍵 0.5 秒後車子會自己停；速度上限 0.2 m/s、60 度/秒。

### 其他看資料的工具
```bash
./run.sh ros2 run rqt_plot rqt_plot /imu/data/linear_acceleration/z /battery/voltage
./run.sh ros2 run rqt_image_view rqt_image_view /camera/gimbal/image_raw
./run.sh rqt_graph
./run.sh rqt                               # 全部外掛在同一個視窗（Plugins 選單）
./run.sh ros2 topic echo /ultrasonic
./run.sh ros2 topic pub --once /gimbal/pan_deg std_msgs/msg/Float64 "{data: 30.0}"   # 雲台左轉 30 度（armed）
```

## 節點與 topic
| 節點 | 硬體 / 沿用的程式 | 發布 | 訂閱 |
|---|---|---|---|
| imu_node | GY-95T / imu.py | `/imu/data`、`/imu/mag`、`/imu/temperature`、`/imu/module_rpy`（模組自己算的角度，弧度）；TF base_footprint→base_link（車身的 roll、pitch，扣掉開機時的水平；`tilt:=false` 關掉） | |
| base_node | 4 個馬達 / motor.py + patrol/drive.py 的 Wheels；轉速用陀螺儀回授 | `/base/cmd_applied`、`/base/wheel_pwm` | `/cmd_vel`、`/imu/data` |
| odom_node | （計算）指令 × 電池對應車速 − 起步損失 1.2 cm + IMU 航向 | `/odom`、TF odom→base_footprint | `/base/cmd_applied`、`/imu/data`、`/battery` |
| gimbal_node | 雲台伺服 / servo.py | `/joint_states`（雲台相機實際轉角＝指令 × gimbal_tags 左右比例；超音波轉角＝指令） | `/gimbal/pan_deg`（+ 左）、`/gimbal/tilt_deg`（+ 上） |
| ultrasonic_node | 超音波 / ultrasonic.py | `/ultrasonic` | |
| battery_node | 電池電壓 / adc.py | `/battery` | |
| usb_camera_node | USB 相機 / foot_cam.py（錯位畫格用 camera_panel.is_torn 濾掉） | `/camera/<gimbal|left|right>/image_raw`、`/camera/<…>/camera_info`（魚眼 equidistant，calibration_patterns 的 K、D） | |
| csi_camera_node | 車頭/車尾 CSI 相機 / 主機上的 tools/csi_bridge.py（aruco_localizer.CsiGrabber，1280×960）經 /dev/shm（csi_shm.py） | `/camera/<front|rear>/image_raw`、`/camera/<…>/camera_info`（每秒 5 張） | |
| tag_localizer | 牆上標籤 / aruco_localizer.py（雲台、車頭、車尾相機；雲台靜止時的畫面；每支每秒最多 2 張） | `/tag_pose`、`/tag_pose/<相機>`（map 座標，附誤差）；濾波器跟丟時 `/set_pose` | `/camera/<gimbal|front|rear>/image_raw`、`/joint_states`、`/imu/data`、`/odometry/filtered`、TF |
| ekf_filter_node | robot_localization 卡爾曼濾波器（參數在 car_bringup/ekf_params.py） | TF map→odom、`/odometry/filtered` | `/odom` 速度、`/imu/data` 轉速、各相機的 `/tag_pose/<相機>` |
| motion_node | 原地轉指定角度、直走／平移指定距離（action `/turn`、`/drive`，型別在 car_interfaces）；超音波太近、碰到坡道、側傾、IMU 沒資料就停；轉向學到的滑行時間存在 `ws/state/motion_node.json`，下次開機沿用 | `/cmd_vel`、`/gimbal/pan_deg` | `/imu/data`、`/odom`、`/ultrasonic`、`/joint_states` |
| arena_map | arena_map.json + 建圖工具存的 map.yaml/map.pgm | `/map`、`/arena_markers`（牆、標籤、起點） | |
| robot_state_publisher | 車子模型：由 car_nav.json 的安裝位置產生（car_bringup/urdf.py） | `/tf`、`/robot_description` | `/joint_states` |

座標：x 朝前、y 朝左、z 朝上；`base_footprint` 在車子中心正下方的地面。
`map` = 場地：原點在左下角兩面牆的內側交點（arena_map.json），x 沿下方藍牆、y 沿左邊灰牆。launch 參數 `localize:=false` 關掉標籤定位，`map:=<map.yaml>` 換地圖（預設最新一張建圖，`map:=""` 只畫牆）。
12/10 實車：車停場地中央，雲台 7 個角度的 `/tag_pose` 和主機原本程式差 0–1.5 cm；角度之間差 6–10 cm（誤差模型 1 sigma 約 5 cm）。
里程計在坡道上照 tools/ramp_track.py 的模型算（上坡 ×0.84、下坡 ×1.19、水平分量、高度放在 /odom 的 z，imu_node 用它抬高 base_link）。

試動作（要 `armed:=true`）：`ros2 action send_goal /turn car_interfaces/action/Turn "{angle_deg: 90}" --feedback`、`ros2 action send_goal /drive car_interfaces/action/Drive "{way: forward, distance_m: 0.3, sonic_gap_m: 0.04}" --feedback`。

map→odom 由卡爾曼濾波器發布：里程計的速度、陀螺儀轉速、各相機的標籤定位依各自的誤差合併；照片晚到也會插回拍照的時間點。和目前估計差超過 5 個標準差的標籤定位不採用；連續 3 張這樣的定位彼此一致（例如車被手搬走），tag_localizer 會用 `/set_pose` 讓濾波器從那裡重新開始。`ekf:=false` 改回 tag_localizer 直接套用每張誤差 ≤ 6 cm 的定位。rviz 的「Kalman filter」顯示濾波器的軌跡與誤差範圍。

## 還沒做 / 要注意
- 光達：到貨後加 sllidar_ros2（`ws/src/sllidar_ros2` 已編譯好，C1 用 `serial_port:=/dev/ttyAMA0`）。
- `/odom` 沒有輪子編碼器，是推算的，會累積誤差（共變異數隨距離加大：1 cm + 5 %）；之後由標籤或光達修正。
  12/10 實車：0.1、0.2 m/s 各前進後退 1 秒，和標籤量的距離差 −0.2 ~ +2.8 cm。
- 雲台方向 12/10 用畫面平移確認：pan + 向左、tilt + 抬頭（tilt_sign = 1）。tilt 回 0 時會差約 1°（伺服齒隙）。
- 轉速回授（base_node）：原地轉直接修 PWM（PI），並學一個整體偏移量（電壓會讓轉彎曲線整體平移）；移動時 wz = 0 會保持航向。
  12/10 實車 8.0 V：要求 43° 轉 43–45°、57° 轉 64°（起步那一下會多轉）；直行偏航 ≤ 1.6°。`rate_feedback:=false` 回到開迴路。
- imu_node 量陀螺儀偏差時會等車子靜止（啟動時雲台回中會晃車），最多等 20 秒。
- 超音波的高度（urdf.py 的 SONIC_Z = 0.09 m）是估的，沒有量過。
- 例外（刻意保留）：`/gimbal/*_deg` 用「度」方便手動下指令；`/cmd_vel` 用 Twist（Jazzy 的 teleop 預設）；`/base/wheel_pwm` 用 Int32MultiArray。
- 容器裡的 OpenCV 是 pip 的 4.10（和 Pi 主機同版本；Ubuntu 的 4.6 沒有 ArucoDetector）。
- 修改 Dockerfile 後要 `./build.sh`；修改節點程式（Python）不用重新編譯；新增檔案或 launch 後在容器裡 `cd /ws && colcon build --symlink-install`。
