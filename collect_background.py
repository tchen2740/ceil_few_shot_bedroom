import asyncio
import websockets
import numpy as np
import cv2
import struct
import time
import queue
import threading
import csv

# 用check_data.py檢查

command_queue = queue.Queue()
frame_queue = queue.Queue()

BUFFER_SIZE = 30  # Adjust batch size for CSV writing
frame_buffer = []  # Stores frames before writing to CSV
file_name = "train_dataset/background/tim_9_23_11.csv"

exit_flag = False
is_receiving = False

def user_input_handler():
    global exit_flag, is_receiving
    while not exit_flag:
        user_input = input("Enter command (start/stop/exit): ").strip().lower()
        if user_input in {"start", "stop", "exit"}:
            command_queue.put(user_input)
        else:
            print("Invalid command. Please enter 'start', 'stop', or 'exit'.")


def process_frames():
    global frame_buffer
    start_time = time.time()
    frame_count = 0

    while not exit_flag:
        if not frame_queue.empty():
            data = frame_queue.get()
            processed_frame = process_thermal_data(data)

            if processed_frame is not None:
                frame_buffer.append(processed_frame.tolist())  # Store frame data

            frame_count += 1
            elapsed_time = time.time() - start_time

            if elapsed_time > 5:  # Update every 5 seconds
                frame_rate = frame_count / elapsed_time
                print(f"Frame Rate: {frame_rate:.2f} FPS")
                start_time = time.time()
                frame_count = 0

            # Save buffer to CSV when full
            if len(frame_buffer) == BUFFER_SIZE:
                save_frames_to_csv()
                print("Buffer saved to CSV")
                command_queue.put("exit")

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

def save_frames_to_csv():
    global frame_buffer
    frame_buffer_last = frame_buffer[6:]        # Remove the first 6 frames
    try:
        with open(file_name, mode="a", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerows(frame_buffer_last)
    except Exception as e:
        print(f"Error saving to CSV: {e}")
  
async def recieve_thermal_frame(uri):
    global is_receiving, exit_flag
    async with websockets.connect(uri, max_size=2**20) as websocket:
        while not exit_flag:
            while not command_queue.empty():
                command = command_queue.get()
                if command == "start":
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
                elif command == "exit":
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
async def main():
    user_input_thread =threading.Thread(target=user_input_handler, daemon=True) 
    user_input_thread.start()

    processing_thread = threading.Thread(target=process_frames, daemon=True)
    processing_thread.start()

    # Auto start
    command_queue.put("start")

    uri = "ws://192.168.2.105/ws"  # Replace <esp32_ip_address> with the ESP32's IP
    await recieve_thermal_frame(uri)  
    user_input_thread.join(timeout=1)    

asyncio.run(main())
