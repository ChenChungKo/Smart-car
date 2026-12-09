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
| imu_node | GY-95T / imu.py | `/imu/data`、`/imu/mag`、`/imu/temperature`、`/imu/module_rpy`（模組自己算的角度，弧度） | |
| base_node | 4 個馬達 / motor.py + patrol/drive.py 的 Wheels | `/base/cmd_applied`、`/base/wheel_pwm` | `/cmd_vel` |
| odom_node | （計算）指令 × 電池對應車速 + IMU 航向 | `/odom`、TF odom→base_footprint | `/base/cmd_applied`、`/imu/data`、`/battery` |
| gimbal_node | 雲台伺服 / servo.py | `/joint_states`（雲台相機實際轉角＝指令 × gimbal_tags 左右比例；超音波轉角＝指令） | `/gimbal/pan_deg`（+ 左）、`/gimbal/tilt_deg`（+ 上） |
| ultrasonic_node | 超音波 / ultrasonic.py | `/ultrasonic` | |
| battery_node | 電池電壓 / adc.py | `/battery` | |
| usb_camera_node | USB 相機 / foot_cam.py（錯位畫格用 camera_panel.is_torn 濾掉） | `/camera/<gimbal|left|right>/image_raw`、`/camera/<…>/camera_info`（魚眼 equidistant，calibration_patterns 的 K、D） | |
| robot_state_publisher | 車子模型：由 car_nav.json 的安裝位置產生（car_bringup/urdf.py） | `/tf`、`/robot_description` | `/joint_states` |

座標：x 朝前、y 朝左、z 朝上；`base_footprint` 在車子中心正下方的地面。

## 還沒做 / 要注意
- 光達：到貨後加 sllidar_ros2（`ws/src/sllidar_ros2` 已編譯好，C1 用 `serial_port:=/dev/ttyAMA0`）。
- CSI 相機（車頭、車尾）：容器裡沒有 Pi 的 libcamera，之後再處理。
- `/odom` 沒有輪子編碼器，是推算的，會累積誤差（沒有算起步損失；共變異數隨距離加大：1 cm + 5 %）；之後由標籤或光達修正。
- 雲台 `tilt_deg` 的方向（tilt_sign）還沒在實車確認。
- 超音波的高度（urdf.py 的 SONIC_Z = 0.09 m）是估的，沒有量過。
- 例外（刻意保留）：`/gimbal/*_deg` 用「度」方便手動下指令；`/cmd_vel` 用 Twist（Jazzy 的 teleop 預設）；`/base/wheel_pwm` 用 Int32MultiArray。
- 修改 Dockerfile 後要 `./build.sh`；修改節點程式（Python）不用重新編譯；新增檔案或 launch 後在容器裡 `cd /ws && colcon build --symlink-install`。
