# 硬體測試

單獨檢查車上每個部件的方法。平常開車不需要做；換零件、重新接線，或覺得某個部件怪怪的時候再用。

所有指令都在這個資料夾執行，測試前先關掉 ROS 2 和其他用到車子的程式：

```bash
cd ~/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server
```

馬達、雲台、超音波、蜂鳴器要裝上電池才有電。相機、IMU、喇叭接在 Pi 上，不用電池。

## 一次測一項

| 部件 | 指令 | 會動嗎 |
|---|---|---|
| 電池電壓、光敏電阻 | `python3 full_car_test.py --test adc` | 不會 |
| 超音波 | `python3 check_ultrasonic.py` | 雲台轉正 |
| 雲台 | `python3 full_car_test.py --test servo` | 雲台左右、上下轉 |
| 蜂鳴器 | `python3 full_car_test.py --test buzzer` | 不會 |
| 喇叭、麥克風 | `python3 full_car_test.py --test audio` | 不會 |
| 相機 | `python3 full_car_test.py --test cameras` | 不會 |
| 馬達前後左右 | `python3 full_car_test.py --test basic-drive` | **車子會動**，先把車架高 |
| 麥克納姆輪橫移 | `python3 full_car_test.py --test mecanum` | **車子會動**，先把車架高 |
| IMU | `python3 tools/open_car_imu.py` | 不會 |

全部依序測一遍（**車子會動**）：

```bash
python3 full_car_test.py --test system
```

這支程式寫得比較早，和現在的車有三個地方對不上，看到時不用緊張：

- 循跡感測器和 6 個紅外線避障感測器已經沒有使用，那兩步的讀數沒有意義。
- 相機測試的最後一支 `rear` 會失敗：它以為車尾是 USB 相機，現在車尾是 CSI（前面的 `Picamera 0`）。雲台相機它也不會測，
  要看雲台畫面請用「車上 IMU」視窗。
- 轉彎測試是固定轉幾秒，角度只是大概。現在開車時的轉向由陀螺儀控制，車速存在 [car_nav.json](../Code/Server/car_nav.json)。

## 超音波

程式會先把雲台轉到正前方。用尺從**探頭的金屬面**量到前方平面，和螢幕上的 `median=` 比較，建議量 15、20、30、50 cm：

```bash
python3 check_ultrasonic.py --expect 20     # 20 = 尺量的距離（公分）
```

讀數比尺量短約 1.1 cm 是已知的（2026-12-11 量過，程式還沒修正）。

## 雲台

裝電池後雲台會自動回正（[systemd 服務](../Code/Server/systemd)）。要重新設定正前方：

```bash
python3 setup_gimbal_servo.py
```

程式一啟動雲台就會轉到正前方並出力維持。用方向鍵微調，按 `Enter` 存進 `gimbal_home.json`，`q` 離開。
差很多時，趁伺服出力時把雲台的齒盤對準車頭再鎖緊。齒輪本身有約 1 度的間隙。

沒電時雲台會因為重力歪掉，這是正常的。

## 相機

`--test cameras` 的照片存在 `camera_test_images/`。每支相機接在哪個 USB 孔，寫在
[camera_hardware.json](../Code/Server/camera_hardware.json) 的 `usb_bus`。

`/dev/videoX` 的編號每次開機都可能不同，程式會依照 USB 孔去找，所以**相機不要換孔**。要確認時：

```bash
v4l2-ctl --list-devices
```

3 支 USB 相機不要同時全開：雲台一轉，整組 USB 會斷線。

## 喇叭和麥克風

程式預設用音效卡 2（`plughw:2,0`）。沒有聲音，或聲音從螢幕出來時，先看 USB 音效卡現在是幾號：

```bash
aplay -l
arecord -l
```

找 `USB PnP Audio Device` 那一行。例如變成 `card 3`：

```bash
python3 full_car_test.py --test audio --speaker-device plughw:3,0 --mic-device plughw:3,0
```

## LED

車上的 LED 沒有在用，測試時預設跳過。要測的話加 `--include-led`；不亮時先查 LED 的 `DIN` 有沒有接到 GPIO10（SPI0 MOSI）、
有沒有供電和共地。

## 續航測試

```bash
python3 endurance_test.py                                                      # 只開感測器
python3 endurance_test.py --enable-motor-load --yes --max-minutes 10           # 加上馬達，先跑 10 分鐘；車子要架高
```

連續 3 次電壓低於 6.8 V 就停止，可以用 `--cutoff-voltage 7.5` 改。紀錄存在 `endurance_logs/`。

電量百分比是用電壓估的。馬達出力時電壓會下降，要看車子停著時的讀數。

## 重開機之後

大部分情況直接用就好。有問題時先看這兩個，它們的編號可能改變：

- 相機：`v4l2-ctl --list-devices`，應該有 3 個 USB Camera
- 音效卡：`aplay -l`
