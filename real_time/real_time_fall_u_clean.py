import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import scipy.ndimage
import threading
import queue
import time
import asyncio
import websockets
import struct
from All_model import  CNN2, UNet, CNN_BiLSTMModel, CNN_BiLSTMModel_L
#import pytorch_lightning as pl
from collections import deque

# Queues for communication
command_queue = queue.Queue()
frame_queue = queue.Queue()
frame_count_queue = queue.Queue()

frame_buffer = []
LSTM_u = True   # If true, use large model and input is 48*64 masked frame, else use raw frame seq as input to ori LSTM


################################################################################

def find_contour(frame, umodel, device='cuda'):
    
    # Step 1: Suppress hot noise > 33°C
    median_val = np.median(frame)
    frame = np.where(frame > 36, median_val, frame)

    # Step 2: Normalize and convert to tensor
    input_frame = frame.astype(np.float32).reshape(1, 48*64)  
    input_frame = (input_frame - input_frame.mean()) / (input_frame.std() + 1e-6)
    input_tensor = torch.tensor(input_frame, dtype=torch.float32).to(device)

    # Step 3: Predict mask
    with torch.no_grad():
        output = umodel(input_tensor)
        mask = (output > 0.3).float().squeeze().cpu().numpy()  

    # Step 4: Postprocess mask & find contours
    mask_uint8 = (mask * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        outlined_frame = cv2.applyColorMap(
            cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        masked_frame = frame.reshape(-1)  # dummy fallback (no person detected)
        return outlined_frame, masked_frame, None, -1

    # Step 5: Pick largest contour as human
    largest_contour = max(contours, key=cv2.contourArea)
    human_area = cv2.contourArea(largest_contour)

    # Step 6: Compute centroid
    M = cv2.moments(largest_contour)
    if M['m00'] != 0:
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        centroid = (cx, cy)
    else:
        centroid = None

    # Step 7: Draw contour
    outlined_frame= cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    cv2.drawContours(outlined_frame, [largest_contour], -1, (255, 255, 255), thickness=1)

    masked_frame = np.where(mask, frame, median_val)
    masked_frame = np.round(masked_frame, 2)
    masked_frame = masked_frame.reshape(-1)  # (3072)

    return outlined_frame, masked_frame, centroid, human_area

async def collect_background_async(frame_queue, seconds=3, fps=8, timeout_sec=10):
    need = seconds * fps
    frames = []
    t0 = time.time()
    print(f"[INFO] Collecting background for {seconds}s (~{need} frames)...")

    while len(frames) < need and (time.time() - t0) < timeout_sec:
        try:
            frame = frame_queue.get_nowait()
            frames.append(frame)
        except queue.Empty:
            await asyncio.sleep(0.05)  # yield to event loop

    if len(frames) == 0:
        print("[WARN] No frames collected! Using zeros as background.")
        return np.zeros(24*32, dtype=np.float32)

    background = np.median(np.stack(frames, axis=0), axis=0)
    print(f"[INFO] Background collected: {len(frames)}/{need} frames.")
    return background



# Shared state to control the process
is_receiving = False
exit_flag = False

# User input handler function
def user_input_handler():
    global exit_flag, is_receiving
    while not exit_flag:
        user_input = input("Enter command (start/stop/exit): ").strip().lower()
        if user_input in {"start", "stop", "exit"}:
            command_queue.put(user_input)
        else:
            print("Invalid command. Please enter 'start', 'stop', or 'exit'.")


async def receive_and_process_frames():
    global is_receiving, exit_flag
    uri = "ws://192.168.2.105/ws" # Replace with the ESP32's IP address (ws://192.168.0.163/ws on 617 lab)

    async with websockets.connect(uri) as websocket:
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
                        print(f"Error sending 'stop' command during exit: {e}")
                    break
            if is_receiving:
                try:
                    data = await websocket.recv()
                    
                    frame = np.array(struct.unpack('h' * 768, data)) / 100.0  # 768 floats
                    frame_queue.put(frame)
        
                except websockets.exceptions.ConnectionClosedError:
                    print("Connection closed by the server.")
                    break
                except ValueError as e:
                    print(f"Error processing frame: {e}")
            else:
                await asyncio.sleep(1)  # Pause briefly to prevent high CPU usage

def cnn_inference_thread(model,device,rb,background):
    global exit_flag
    while not exit_flag:
        try:
            frame = frame_queue.get(timeout=5)  # Get frame

            if rb:
                diff = frame - background
                #diff = np.where(np.abs(diff) < 0.2, 0, diff)  # If difference is less than 0.2, set it to 0
                frame_clean = diff + np.median(frame)
            else:
                frame_clean = frame
            
            frame_tensor = torch.tensor(frame_clean,dtype=torch.float32).view(1, 1, 24, 32).to(device)  # Reshape for CNN
            # Z-score normalization
            mean = frame_tensor.mean()
            std = frame_tensor.std()
            frame_norm = (frame_tensor - mean) / (std + 1e-6)
            with torch.no_grad():
                output = model(frame_norm)
            prediction = torch.argmax(output, dim=1).item()
            frame_count_queue.put((frame_clean, prediction))  # Store both
        except queue.Empty:
            continue

def lstm_inference(sequence, model, device):
    flow_tensor = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        predictions = model(flow_tensor)
        predicted_class = torch.argmax(predictions, dim=1)
    return predicted_class.cpu().numpy()

def process_display(frame, resize_factor=10):
    frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX)
    frame = cv2.resize(frame, (frame.shape[1] * resize_factor, frame.shape[0] * resize_factor), interpolation=cv2.INTER_NEAREST)
    frame = cv2.applyColorMap(frame.astype(np.uint8), cv2.COLORMAP_JET)
    return frame

def display_thread():
    count_pred = None
    fall_pred = None
    global exit_flag

    # Initialize recent_predictions
    fall_threshold = 4
    recent_predictions = deque(maxlen=6)

    while not exit_flag:
        try:
            frame, count_pred = frame_count_queue.get(timeout=5)
            
            frame_ori = frame.copy()
            frame = frame.reshape(24, 32)
            frame = np.fliplr(frame)

            mean_temp = frame.mean()
            max_temp = frame.max()
            frame_l = scipy.ndimage.zoom(frame, (2, 2), order=2)

            if count_pred == 1:
                contour_frame, masked_frame, centroid, area = find_contour(frame_l, umodel, device)
                if area == -1:
                    count_pred = 0
                    print("UNet get empty contour")
                    display_frame = frame_l
                else:
                    display_frame = contour_frame
            else:
                display_frame = frame_l

            display_frame = process_display(display_frame, 10)

            # Z-score normalization per frame
            if LSTM_u:
                if count_pred == 1:
                    frame_norm = (masked_frame - masked_frame.mean()) / (masked_frame.std() + 1e-6)
                else:
                    frame_norm = ((frame_l - frame_l.mean()) / (frame_l.std() + 1e-6)).flatten()
            else:
                frame_norm = ((frame_ori - frame_ori.mean()) / (frame_ori.std() + 1e-6)).flatten() 
            frame_buffer.append(frame_norm)

            if len(frame_buffer) == 5:
                frame_sequence = np.stack(frame_buffer, axis=0)  # (5, 768) or (5, 768*4)
                if count_pred == 1:
                    fall_pred = lstm_inference(frame_sequence, model_LSTM, device)
                frame_buffer.pop(0)

            # Display classification text
            if fall_pred is not None:
                fall_pred = fall_pred
            else:
                fall_pred = 0

            if count_pred == 0:
                text = f"Empty {max_temp:.2f} "
            elif count_pred == 1:
                text = f"One Person {mean_temp:.2f} {area} "
                print(fall_pred)
                
                # Update recent_predictions
                recent_predictions.append(fall_pred)

                # Check if 'fall' (label 1) appears more than threshold in the buffer
                if recent_predictions.count(1) >= fall_threshold:
                    print("Fall!!!!!!!!")
            
            elif count_pred == 2:
                text = "More than one"
            else:
                text = "Unknown"

            cv2.putText(display_frame, text, (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
            cv2.imshow("Real-Time Frame Display", display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        except queue.Empty:
            print("No more frames to display. Waiting for new data...")
            continue

    cv2.destroyAllWindows()

############################################################################################

# Main
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device = torch.device("cuda")

model = CNN2(num_classes=3).to(device)
model.load_state_dict(torch.load("cnn_count_model_s7(fall_norm_hot).pth", map_location=device))
model.eval()

umodel = UNet().to(device)
umodel.load_state_dict(torch.load("unet_refined_model.pth", map_location=device))
umodel.eval()

# Instantiate the bilstm model
input_channels = 1
cnn_output_size = 128
hidden_size = 256
output_size = 2
num_layer = 1
if LSTM_u:
    #checkpoint = torch.load("../cnn_bilstm_finetuned_newroom_best.pth",map_location=device)
    checkpoint = torch.load("./cnn_bilstm_finetuned_bedroom.pth",map_location=device)
    model_LSTM = CNN_BiLSTMModel_L(input_channels, cnn_output_size, hidden_size, output_size, num_layer).to(device)
    model_LSTM.load_state_dict(checkpoint,strict=False)
    print("Using LSTM_Large")
else:
    checkpoint = torch.load("checkpoints_v18/best-checkpoint-v2.ckpt")
    model_LSTM = CNN_BiLSTMModel(input_channels, cnn_output_size, hidden_size, output_size, num_layer).to(device)
    model_LSTM.load_state_dict(checkpoint["state_dict"])
    print("Using LSTM_original")


model_LSTM.eval()
print("Model loaded")


async def main():
    # Start websocket receiver
    receiver_task = asyncio.create_task(receive_and_process_frames())

    # Auto-send "start" once so ESP32 begins streaming
    command_queue.put("start")

    # Wait until at least one frame arrives OR timeout gracefully
    print("[INFO] Waiting for first frame...")
    waited = 0.0
    while frame_queue.empty() and waited < 5.0:
        await asyncio.sleep(0.1)
        waited += 0.1
    if frame_queue.empty():
        print("[WARN] No frames after 5s; will still try collecting background with timeout.")

    # Collect background (robust to no frames via internal timeout)
    background = await collect_background_async(frame_queue, seconds=3, fps=8, timeout_sec=10)
    # Start inference & display threads
    rb = True  # Set to True to remove background in advance
    threads = [
        threading.Thread(target=user_input_handler, daemon=True),
        threading.Thread(target=cnn_inference_thread, args=(model, device, rb, background), daemon=True),
        threading.Thread(target=display_thread, daemon=True),
    ]
    for t in threads:
        t.start()

    # 7) Keep receiver alive
    await receiver_task

    # 8) Join threads on exit
    #user_input_thread.join(timeout=1)
    for t in threads:
        t.join(timeout=1)
    print("All threads finished")

# Run
asyncio.run(main())



 
