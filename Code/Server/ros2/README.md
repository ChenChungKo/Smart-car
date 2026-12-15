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
- `rviz`：`true`（預設）、`false` 或 `drive`（每秒畫 10 次，車子在開的時候用，比較省 CPU）。雲台相機畫面和 IMU 方塊預設不顯示，需要時在 Displays 勾選。rviz 也可以在車子跑的時候自己開關：`./run.sh rviz2 -d /ws/install/car_bringup/share/car_bringup/rviz/car.rviz`。12/11 量測（車子停著）：舊設定 rviz 吃一個核心的 37%、新設定 33%、drive 19%。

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

### 光達（LSLIDAR N10，原廠確認；用附的 USB 轉接板）
```bash
./run.sh ros2 launch car_bringup lidar.launch.py               # 只看掃描（rviz 固定座標 laser，格子 10 cm）
./run.sh ros2 launch car_bringup lidar.launch.py slam:=true    # slam_toolbox 建圖，沒有里程計：拿著慢慢移動
```
- 驅動：預設用**鐳神官方的 ROS 2 驅動**（`driver:=official`；car.launch 是 `lidar_driver:=official`），`own` 是我們自己的
  car_bringup/lidar_node（備用）。共用的部分在 car_bringup/lidar_launch.py。
- 官方驅動不在 git 裡（ws/src/lslidar_ros2 被 .gitignore），新的機器要自己抓、套用我們的修正、再編譯：
  ```bash
  cd ws/src && git clone -b LS-S1_V1.0 https://github.com/Lslidar/Lslidar_ROS2_driver.git lslidar_ros2
  cd lslidar_ros2 && git checkout e23139673c34c51d07053837910020aaa81736fa && git apply ../../../patches/lslidar_driver_port_lost.patch
  cd ../../.. && ./run.sh 'cd /ws && colcon build --symlink-install --packages-select lslidar_msgs lslidar_driver'
  ```
  修正（patches/lslidar_driver_port_lost.patch）：原版拔掉 USB 後不報錯、吃滿一顆 CPU（100%）、永遠不會恢復；修正後會印
  「serial port ... lost (unplugged?) - exiting」並結束，launch 的 respawn 每 2 秒重開一次，插回去約 3 秒後 /scan 恢復（實測）。
- port 用 `/dev/serial/by-id/usb-1a86_USB_Single_Serial_5CF0021745-if00`（預設）：拔插後轉接板可能變成 ttyACM1，by-id 的名字不會變。
- 車身過濾：laser_filters 的 LaserScanBoxFilter（box 在 base_link 上＝car_nav.json 的車身＋1.5 cm），驅動出 /lidar/scan_raw，
  過濾後是 /scan。lidar.launch（光達不在車上）沒有過濾，驅動直接出 /scan。
- 馬達：光達通電就轉；停轉是 `./run.sh ros2 topic pub --once /lidar/motor_control std_msgs/msg/Int8 "{data: 0}"`（1＝轉）。
  launch 開始 2 秒後會送一次 1，以防光達之前被停掉。剛啟動的前幾圈是錯的（光達先送約 0.12 s 假資料、轉速約 1.5 s 才穩），
  所以 slam_toolbox 晚 4 秒才開（lidar_launch.py 的 SLAM_DELAY）。
- 通訊：230400 bps、58 bytes 一包（N10 通訊協定 V1.1.1）；官方資料在專案最上層的「镭神智能_N10_串口版_V1.0_客户服务资料包」。
  說明書寫的停轉指令 01 00 沒用，要用 03 00（官方驅動和 lidar_node 都是 03 00）。
- 光達的角度從上往下看是順時針、0 度在頂上的三角形；/scan 已轉成 ROS 的逆時針，laser 座標的 x 就是三角形方向。
- IMU 是 /dev/ttyUSB0，port 不要填它。
- 裝在車上：`car.launch.py lidar:=scan`（只出 /scan）或 `lidar:=slam`（slam_toolbox 用光達＋車子的里程計建圖；這時標籤定位和
  arena_map 不開，map 座標的原點是車子起步的位置）。`lidar_pose:="x,y,z,yaw_deg"`：光達中心在 base_link 上的位置（公尺；x 向前、
  y 向左、z 是掃描面離地高度＝光達底座高度＋0.028；yaw 0＝三角形朝車頭），`lidar_range_min`：車身被掃到時調大。
- slam_toolbox 在 Jazzy 是 lifecycle 節點，要 configure＋activate 才會收掃描（car_bringup/slam_params.py 的 slam_nodes 會做）。
- 存地圖：`./run.sh ros2 service call /slam_toolbox/save_map slam_toolbox/srv/SaveMap "{name: {data: /ws/log/lidar_map1}}"`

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
| tag_localizer | 牆上標籤 / aruco_localizer.py（雲台、車頭、車尾相機；雲台靜止時的畫面；每支每秒最多 2 張；影像用 reliable 接收，只留最新一張——12/11 桌上 30 秒：best effort 車頭 57–77 張、車尾 9–26 張，reliable 123–150 張，CPU 52% → 85% 一核；擬合允許車子稍微傾斜、高度稍有不同（`fit_tilt`，12/14：離標籤 18 cm 時平貼地面的擬合差 3–5 cm、6°，改後 1.5 cm 內）；車子和雲台都沒動、看到同一組標籤時，同一支相機 `repeat_window_s`（5 秒）內第 k 筆的 σ 乘上 √(k(k−1))，加起來最多算兩筆，濾波器才不會被同一個偏差的位置越平均越有自信） | `/tag_pose`、`/tag_pose/<相機>`（map 座標，附誤差）；濾波器跟丟時 `/set_pose` | `/camera/<gimbal|front|rear>/image_raw`、`/joint_states`、`/imu/data`、`/odometry/filtered`、TF |
| ekf_filter_node | robot_localization 卡爾曼濾波器（參數在 car_bringup/ekf_params.py） | TF map→odom、`/odometry/filtered` | `/odom` 速度、`/imu/data` 轉速、各相機的 `/tag_pose/<相機>` |
| motion_node | 原地轉指定角度、直走／平移指定距離（action `/turn`、`/drive`，型別在 car_interfaces）；超音波太近、碰到坡道、側傾、IMU 沒資料就停；轉向學到的滑行時間存在 `ws/state/motion_node.json`，下次開機沿用 | `/cmd_vel`、`/gimbal/pan_deg` | `/imu/data`、`/odom`、`/ultrasonic`、`/joint_states` |
| lap_node | 繞坡道（action `/lap`）：tools/ramp_lap.py 的流程和路線規劃原封不動（存好的地圖 route_follow_debug/lap_map、body_plan 依車身外形找路、一段一段開、每段停下重新定位），開車用 `/turn`、`/drive`，位置用卡爾曼濾波器（不夠確定時照原本用牆的回音，再不行就雲台轉一圈找標籤），坡道腳用車頭相機；地圖這階段不更新；繞回去的路線在對齊、爬坡時就在背景先算好（從預計落地的位置），之後每圈沿用上一圈（或 dry run）的路線；偏離路線時先在 30 cm 內找原路線上的點接回（0.3 秒），接不回才整條重算（12/14 下坡後每次重算 10–16 秒） | `/turn`、`/drive`（action client）、`/gimbal/pan_deg`、`/lap/plan`、`/lap/trail`、`/lap/goal`、`/lap/ramp`（手動給定的坡道：黃色虛線框；dry run 時加上越過坡道的黃線；不是感知到的） | `/odometry/filtered`、`/ultrasonic`、`/camera/front/image_raw`（只在找坡道腳時）、`/battery` |
| arena_map | arena_map.json + 建圖工具存的 map.yaml/map.pgm | `/map`、`/arena_markers`（牆、標籤、起點） | |
| robot_state_publisher | 車子模型：由 car_nav.json 的安裝位置產生（car_bringup/urdf.py） | `/tf`、`/robot_description` | `/joint_states` |

座標：x 朝前、y 朝左、z 朝上；`base_footprint` 在車子中心正下方的地面。
`map` = 場地：原點在左下角兩面牆的內側交點（arena_map.json），x 沿下方藍牆、y 沿左邊灰牆。launch 參數 `localize:=false` 關掉標籤定位，`map:=<map.yaml>` 換地圖（預設最新一張建圖，`map:=""` 只畫牆）。
12/10 實車：車停場地中央，雲台 7 個角度的 `/tag_pose` 和主機原本程式差 0–1.5 cm；角度之間差 6–10 cm（誤差模型 1 sigma 約 5 cm）。
里程計在坡道上照 tools/ramp_track.py 的模型算（上坡 ×0.84、下坡 ×1.19、水平分量、高度放在 /odom 的 z，imu_node 用它抬高 base_link）。

試動作（要 `armed:=true`）：`ros2 action send_goal /turn car_interfaces/action/Turn "{angle_deg: 90}" --feedback`、`ros2 action send_goal /drive car_interfaces/action/Drive "{way: forward, distance_m: 0.3, sonic_gap_m: 0.04}" --feedback`。
`/drive` 的 `aim_deg`：行進時對準「起點航向 + aim_deg」；`until_level`：從平地出發要先上坡再下坡、回到平地才停（開過坡道），從坡上出發則一平就停，此時 `distance_m` 只是上限，超音波在 `sonic_gap_m` 就停。

繞坡道（車先放在坡道前面，要 `armed:=true`）：
```bash
./run.sh ros2 launch car_bringup car.launch.py armed:=true map:=/car/route_follow_debug/lap_map/map.yaml
./run.sh 'ros2 action send_goal /lap car_interfaces/action/Lap "{laps: 1, dry_run: true}"'   # 只規劃，不會動：rviz 畫出繞回坡道前的路線
./run.sh 'ros2 action send_goal /lap car_interfaces/action/Lap "{laps: 1}" --feedback'      # 真的開；Ctrl+C 會取消並停車
```
實測轉向和直行準不準（`armed:=true`、車子看得到標籤；一次一個動作）：
```bash
./run.sh ros2 run car_bringup motion_check turn 90         # 度，+ = 左轉
./run.sh ros2 run car_bringup motion_check forward 0.3     # 公尺；back、left、right 也可以
./run.sh ros2 run car_bringup motion_check summary         # 列出測過的全部和平均誤差
```
動作前後各停 2.5 秒，把三支相機的標籤定位合併（和里程計、陀螺儀無關），算出實際轉了幾度、走了幾公分；結果累積在 `ws/log/motion_check.csv`。

每次的紀錄在 `ws/log/lap/<時間>/`（console.log、trail.json）；真的開車的那幾次還有 `bag/`：里程計、濾波器、IMU、各相機的標籤定位、輪子指令、雲台、超音波、電池、TF、規劃路線和 /turn /drive 的回報（不錄影像，一圈約 10 MB；lap_node 參數 `record_bag:=false` 可關掉）。事後看：`./run.sh ros2 bag info /ws/log/lap/<時間>/bag`。rviz：黃色虛線框是坡道（lap_node 一啟動就畫）、黃線是 dry run 時越過坡道那段（真的繞圈時改由紫色路線顯示）、紫色是接下來要開的路線、橘色是走過的位置；車上只畫青色的濾波器位置（標籤定位「Tag pose」預設不顯示，要看時在 Displays 勾選）。坡道位置是**手動給定**的 lap_node 參數 `ramp_line_m`（1.27）、`ramp_feet_m`（[0.365, 1.11]），車子沒有自己找坡道（tools/ramp_find.py 還沒成功）。

map→odom 由卡爾曼濾波器發布：里程計的速度、陀螺儀轉速、各相機的標籤定位依各自的誤差合併；照片晚到也會插回拍照的時間點。和目前估計差超過 5 個標準差的標籤定位不採用；連續 3 張這樣的定位彼此一致（例如車被手搬走），tag_localizer 會用 `/set_pose` 讓濾波器從那裡重新開始。`ekf:=false` 改回 tag_localizer 直接套用每張誤差 ≤ 6 cm 的定位。rviz 的「Kalman filter」顯示濾波器目前的位置與誤差範圍，「Kalman track」是走過的軌跡（arena_map 發布的 `/track`，一條線）。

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
