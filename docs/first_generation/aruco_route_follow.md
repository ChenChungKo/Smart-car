# 早期做法：看標籤定位，停停走走（2026-09 ~ 10）

> **開車的部分是早期的紀錄**，現在用 [ROS 2](../../Code/Server/ros2/README.md) 的 `/turn`、`/drive`、`/lap`。
> **標籤和定位程式還在用**：ROS 2 的定位節點就是呼叫這裡的
> [aruco_localizer.py](../../Code/Server/aruco_localizer.py)，換場地、重印標籤時仍照下面的步驟。

## 標籤和場地（現在仍有效）

- 標籤是 `DICT_4X4_50`，黑色方塊邊長 10 cm，共 8 張（id 0–7）。
- 位置寫在 [arena_map.json](../../Code/Server/arena_map.json)：原點是場地左下角兩面牆內側的交點，x 往右、y 往上，單位公尺。
- `facing_deg` 是標籤正面朝向場地內的方向；標籤上下貼反時加 `"rotation_deg": 180`。
- 四個角要用膠帶貼平，紙翹起來會反光，讀不到編號。

重印標籤：

```bash
cd ~/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server
python3 aruco_print.py --ids 0-7 --size-mm 100     # 存在 aruco_print/
```

印完量一下黑色方塊是不是 10 cm，不是的話改 `arena_map.json` 的 `tag_size_m`。

## 只看定位，車子不動（現在仍有效）

```bash
python3 aruco_localizer.py             # 畫面左邊是前後相機，右邊是場地圖；s 存圖，q 離開
python3 aruco_localizer.py --range     # 只量相機到標籤的距離，不需要地圖
```

終端機會印出 `x=0.68 y=0.68 yaw=+0deg [f2,f3,r7,r6] rms 2.5px`。中括號裡是看到的標籤（f 是車頭、r 是車尾），
`rms` 越小越準。執行前要先關掉 ROS 2 和「車上 IMU」視窗，它們會佔用相機。

不要用 `--calibrate-pitch`：它只調俯角，會蓋掉已經校正好的安裝位置。

定位的步驟：

1. 在魚眼原圖和拉直後的圖上各找一次標籤，合併結果。
2. 把標籤四個角換算成方向，多張標籤一起算出車子的位置和車頭方向。
3. 離畫面中心太遠、看起來太斜的標籤不用；只看到一張而且超過 0.8 m 時也不用。
4. 留下彼此最吻合的那一組標籤。

## 停停走走的路線跟隨（早期）

[route_follow.py](../../Code/Server/route_follow.py)：停下來，等畫面穩定，看標籤定位，原地轉向，直走最多 35 cm，再停下來。
路線是 `arena_map.json` 裡 `routes` 的航點。

```bash
python3 route_follow.py --route loop --no-ir           # 只定位、印出計畫，輪子不動
python3 route_follow.py --route loop --no-ir --arm     # 實際開一圈
```

之後加上了沿牆走、繞過障礙物、回到起點停車。最大的問題是慢：每段都要停下來看，繞一圈要好幾分鐘。後來改成邊開邊用
陀螺儀和里程計推算位置，停下來時才用標籤修正。
