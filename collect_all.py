import asyncio
import websockets
import numpy as np
import cv2
import struct
import queue
import threading
import csv
import os

command_queue = queue.Queue()
frame_queue = queue.Queue()

BUFFER_SIZE = 100  # Adjust batch size for CSV writing 280 for saving only normal
frame_buffer = []  # Stores frames before writing to CSV
save_dir = "train_dataset"
seq_name = "tim5_12"

exit_flag = False
is_receiving = False

def user_input_handler():
    global exit_flag, is_receiving
    while not exit_flag:
        user_input = input("Enter command (s/stop/e): ").strip().lower()
        if user_input in {"s", "stop", "e"}:
            command_queue.put(user_input)
        else:
            print("Invalid command. Please enter 's', 'stop', or 'e'.")


def process_frames():
    global frame_buffer

    while not exit_flag:
        if not frame_queue.empty():
            data = frame_queue.get()
            processed_frame = process_thermal_data(data)

            if processed_frame is not None:
                frame_buffer.append(processed_frame.tolist())  # Store frame data

            # Save buffer to CSV when full
            if len(frame_buffer) >= BUFFER_SIZE:
                command_queue.put("e")
                

def process_thermal_data(data):
    try:
        data = np.array(struct.unpack('h' * 768, data)) / 100.0
        thermal_frame = data.reshape((24, 32))

        # Normalize to 0-255
        frame_norm = cv2.normalize(thermal_frame, None, 0, 255, cv2.NORM_MINMAX)

        # Resize and colorize
        frame_norm = cv2.resize(frame_norm, (frame_norm.shape[1] * 20, frame_norm.shape[0] * 20), interpolation=cv2.INTER_NEAREST)
        frame_norm = cv2.applyColorMap(frame_norm.astype(np.uint8), cv2.COLORMAP_JET)

        # Display frame
        text = f"Max temp: {thermal_frame.max():.1f}"
        cv2.putText(frame_norm, text, (120, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("Real-Time Frame Display", frame_norm)

        # Exit display on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Exiting display...")
            cv2.destroyAllWindows()
            return None

        return data  # Return frame for buffering

    except ValueError as e:
        print(f"Error processing data: {e}")
        return None

  
async def recieve_thermal_frame(uri):
    global is_receiving, exit_flag
    async with websockets.connect(uri, max_size=2**20) as websocket:
        while not exit_flag:
            while not command_queue.empty():
                command = command_queue.get()
                if command == "s":
                    is_receiving = True
                    try:
                        await websocket.send("start")
                        print("Sent 'start' command to the server.")
                    except Exception as e:
                        print(f"Error sending 'start' command: {e}")
                elif command == "stop":
                    is_receiving = False
                    try:
                        await websocket.send("stop")
                        print("Sent 'stop' command to the server.")
                    except Exception as e:
                        print(f"Error sending 'stop' command: {e}")
                elif command == "e":
                    exit_flag = True
                    try:
                        await websocket.send("stop")  # Ensure the server stops sending data
                        print("Sent 'stop' command to the server before exiting.")
                    except Exception as e:
                        print(f"Error sending 'stop' command: {e}")
                    break
            if  is_receiving:
                try:
                    # Receive and process data from ESP32
                    data = await websocket.recv()
                    frame_queue.put(data)
                    
                except websockets.exceptions.ConnectionClosedError:
                    print("Connection closed by the server")
                    break

# 用前後箭頭選擇frame, 按s及e代表跌倒的起始與結束，沒按則當作normal，按q退出並儲存，若不存則按n
def inspect_and_annotate(frame_buffer, save_dir="train_dataset", seq_name="seq"):
    os.makedirs(os.path.join(save_dir, "fall"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, "normal"), exist_ok=True)

    current_index = 0
    total_frames = len(frame_buffer)
    start_idx, end_idx = None, None

    while True:
        frame = np.array(frame_buffer[current_index]).reshape((24, 32))
        vis = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX)
        vis = cv2.resize(vis, (vis.shape[1]*20, vis.shape[0]*20), interpolation=cv2.INTER_NEAREST)
        vis = cv2.applyColorMap(vis.astype(np.uint8), cv2.COLORMAP_JET)

        text = f"Frame: {current_index}/{total_frames-1}"
        cv2.putText(vis, text, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        if start_idx is not None:
            cv2.putText(vis, f"Start: {start_idx}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if end_idx is not None:
            cv2.putText(vis, f"End: {end_idx}", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        cv2.imshow("Inspect Frames", vis)
        key = cv2.waitKeyEx(0)

        if key == 2424832 and current_index > 0:  # left
            current_index -= 1
        elif key == 2555904 and current_index < total_frames - 1:  # right
            current_index += 1
        elif key == ord('s'):  # mark start
            start_idx = current_index
            print(f"Start marked at frame {start_idx}")
        elif key == ord('e'):  # mark end
            if start_idx is not None and current_index > start_idx:
                end_idx = current_index
                print(f"End marked at frame {end_idx}")
        elif key == ord('q'):  # quit and save
            if start_idx is not None and end_idx is not None:
                fall_seq = frame_buffer[start_idx:end_idx+1]
                if len(fall_seq) >= 5:
                    with open(os.path.join(save_dir, "fall", f"{seq_name}_fall.csv"), mode="a", newline="") as csv_file:
                        writer = csv.writer(csv_file)
                        writer.writerows(fall_seq)
                    print(f"Saved FALL sequence ({len(fall_seq)} frames)")

                    # Save normal frames before and after fall
                    normal_before = frame_buffer[start_idx - 20:start_idx]
                    normal_after = frame_buffer[end_idx+1:end_idx + 21]
                    if len(normal_before) > 5:
                        with open(os.path.join(save_dir, "normal", f"{seq_name}_normal_before.csv"), mode="a", newline="") as csv_file:
                            writer = csv.writer(csv_file)
                            writer.writerows(normal_before)
                        print(f"Saved NORMAL before ({len(normal_before)} frames)")
                    if len(normal_after) > 0:
                        with open(os.path.join(save_dir, "normal", f"{seq_name}_normal_after.csv"), mode="a", newline="") as csv_file:
                            writer = csv.writer(csv_file)
                            writer.writerows(normal_after)
                        print(f"Saved NORMAL after ({len(normal_after)} frames)")
                else:
                    print("Fall sequence too short (<5). Not saved.")
            else:
                # Save whole sequence as normal if no fall is annotated
                with open(os.path.join(save_dir, "normal", f"{seq_name}_normal.csv"), mode="a", newline="") as csv_file:
                    writer = csv.writer(csv_file)
                    writer.writerows(frame_buffer[10:-10])
                print(f"No fall marked. Saved whole sequence as NORMAL ({total_frames} frames)")
            break
        elif key == ord('n'):  # quit without saving
            print(f"No frames saved.")
            break

async def main():
    
    user_input_thread =threading.Thread(target=user_input_handler, daemon=True) 
    user_input_thread.start()

    processing_thread = threading.Thread(target=process_frames, daemon=True)
    processing_thread.start()

    # Auto start
    command_queue.put("start")

    uri = "ws://192.168.2.105/ws"  #"ws://192.168.0.163/ws"  # Replace <esp32_ip_address> with the ESP32's IP
    await recieve_thermal_frame(uri)  
    user_input_thread.join(timeout=1)    

    if len(frame_buffer) >= BUFFER_SIZE:
        print("Entering truncation/inspection mode...")
        inspect_and_annotate(frame_buffer,save_dir,seq_name)

asyncio.run(main())
