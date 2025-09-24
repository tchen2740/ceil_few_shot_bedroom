import asyncio
import websockets
import numpy as np
import cv2
import struct
import queue
import threading
import csv

command_queue = queue.Queue()
frame_queue = queue.Queue()

BUFFER_SIZE = 60  # Adjust batch size for CSV writing
frame_buffer = []  # Stores frames before writing to CSV
file_name = "fall_train/room2_tim_1.csv"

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

def inspect_and_truncate(frame_buffer):
    import msvcrt  # Windows only. Use `getch` or `tty`/`termios` on Unix
    current_index = 0
    total_frames = len(frame_buffer)
    
    while True:
        frame = np.array(frame_buffer[current_index]).reshape((24, 32))
        vis = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX)
        vis = cv2.resize(vis, (vis.shape[1]*20, vis.shape[0]*20), interpolation=cv2.INTER_NEAREST)
        vis = cv2.applyColorMap(vis.astype(np.uint8), cv2.COLORMAP_JET)
        text = f"Frame: {current_index}/{total_frames-1}"
        cv2.putText(vis, text, (30, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("Inspect Frames", vis)

        key = cv2.waitKeyEx(0) 
        
        if key == 2424832 and current_index > 0:  # left
            current_index -= 1
        elif key == 2555904 and current_index < total_frames - 1:  # right
            current_index += 1
        elif key == 2490368:  # Save this + next 9 frames (Press up arrow)
            end_index = current_index + 10
            if end_index <= total_frames:
                selected_frames = frame_buffer[current_index:end_index]
                with open(file_name, mode="a", newline="") as csv_file:
                    writer = csv.writer(csv_file)
                    writer.writerows(selected_frames)
                print(f"Saved {end_index - current_index} frames starting from {current_index}")
                break
            else:
                print("Cannot save more frames than available.")
            
        elif key == ord('q'):
            print("Quit without saving.")
            break
    cv2.destroyAllWindows()

async def main():
    user_input_thread =threading.Thread(target=user_input_handler, daemon=True) 
    user_input_thread.start()

    processing_thread = threading.Thread(target=process_frames, daemon=True)
    processing_thread.start()

    uri = "ws://192.168.0.163/ws"  # Replace <esp32_ip_address> with the ESP32's IP
    await recieve_thermal_frame(uri)  
    user_input_thread.join(timeout=1)    

    if len(frame_buffer) >= BUFFER_SIZE:
        print("Entering truncation/inspection mode...")
        inspect_and_truncate(frame_buffer)

asyncio.run(main())
