# 早期做法：相機＋超音波＋紅外線避障巡航（2026-09）

> **這是早期的紀錄，現在不用這個方法開車。** 紅外線感測器已經拆掉。現在的避障繞圈請看
> [tools/straight_avoid.py](../../Code/Server/tools/straight_avoid.py)，或 [ROS 2 版本](../../Code/Server/ros2/README.md)。
> [safe_surround_cruise.py](../../Code/Server/safe_surround_cruise.py) 還留著，因為讀電池電壓等功能仍有其他程式在用。

車子沒有地圖，也不知道自己在哪裡，只看四周哪邊有東西就往另一邊轉。

## 感測器的分工

| 感測器 | 用途 |
|---|---|
| 車頭 CSI 相機 | 主要判斷：前方左、中、右三塊各有多擠 |
| 左、右 USB 相機 | 避免側面撞到 |
| 車尾 CSI 相機 | 確認能不能倒車 |
| 超音波 | 正前方的距離。開車時雲台固定朝前，否則側面的空隙會被當成前方暢通 |
| 紅外線（已拆） | 很近的東西 |

## 怎麼決定動作

- 超音波小於 32 cm 開始慢行，小於 18 cm 開始轉彎，小於 12 cm 優先原地轉開。
- 選定左轉或右轉後至少維持 0.8 秒，直到超音波大於 30 cm 才解除，避免左右來回切換。
- 左右都擋住、後方看起來清楚時才倒車；四面都不安全就停住。
- 必要的相機畫面過期、控制迴圈超時、按 `Ctrl+C`，四個輪子都會停。
- 馬達的 PWM 低於約 900 推不動車子，所以「慢行」是走走停停，而不是送較小的 PWM。

## 執行

```bash
cd ~/Freenove_4WD_Smart_Car_Kit_for_Raspberry_Pi/Code/Server
python3 safe_surround_cruise.py --no-ir --max-frames 100          # 只看它會怎麼決定，輪子不動
python3 safe_surround_cruise.py --no-ir --max-frames 100 --arm    # 輪子會動，先把車架高
```

## 為什麼不再用

它只有當下的感覺，沒有位置和地圖，所以沒辦法照指定的路線走，也回不到起點。牆面、透明的東西、很矮的障礙物和逆光
都可能讓影像判斷錯誤。之後改成先用牆上的標籤定位（見 [aruco_route_follow.md](aruco_route_follow.md)）。
