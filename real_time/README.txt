WiFi即時傳送並分類 (1~6步驟與先前相同，Arduino code也一樣)

此版本用CNN判斷為一人之後才會用UNet移除背景並將結果送入CNN LSTM做跌倒偵測，另外新增背景蒐集的功能，程式執行後會先
蒐集三秒的背景資料，並在之後的測試中減去該背景資料得出乾淨的人物圖像

1. 在Arduino ide的library manager搜尋ESP Async WebServer並安裝library

2. 將test_new/new_wifi_send/new_wifi_send.ino的wifi名稱跟密碼改成現場的wifi

3. 確定Baud rate與COM正確

4. 連線後在Arduino serial monitor會顯示esp32 ip

5. 將real_time_fall_u_clean.py的uri改成:"ws://{esp32ip}/ws", ex:"ws://192.168.0.163/ws"

6. 執行real_time_fall_u_clean.py啟動client端

7. 等待model載入完成後(約5秒)，會開始蒐集背景資料三秒鐘，此時偵測範圍內盡量不要有人物，或是人物需固定不動

8. 等待背景蒐集完成後會自動執行inference，不須像之前一樣輸入start來開始

9. 預測人數結果顯示在圖形上，若預測為1人會顯示該人物位置及面積並以紅框標示該人物範圍，0人或多人則以文字顯示

10. 跌倒預測結果則是會直接print在terminal，0代表正常，1則是預測有跌倒，最後用temporal filter得出最終預測結果

11.跌倒預測每個frame加入sequence(1/8秒)會做一次，每個sequence長度為5個frame

12.輸入exit來退出，也會發送指令使ESP32停止傳送


## 感測器使用mlx90640廣角版(75*110)，放置高度為2.8m朝正下方，測試溫度約為25~29度

python 3.11.5
pytorch版本: 2.2.1
Cuda版本:  cuda11.8
opencv版本: 4.10.0