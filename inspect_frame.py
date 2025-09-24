import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
import scipy.ndimage
import os
from scipy.ndimage import distance_transform_edt

def distance_based_weight(binary_mask, decay_rate=0.05):
    """
    Create a soft mask based on distance from foreground.
    """
    inverse_mask = 1 - binary_mask  # background = 1
    dist_map = distance_transform_edt(inverse_mask)  # Distance to the body
    soft_mask = np.exp(-decay_rate * dist_map)  # Exponential decay
    return soft_mask


def detect_edges(frame):
    frame = scipy.ndimage.zoom(frame, (2,2), order=2)
    mask = (frame >= (np.nanmedian(frame) + 2*np.nanstd(frame)))  # Retain pixels above the threshold (3 std)
    thres = np.nanmedian(frame) + 1*np.nanstd(frame)
    th_frame = np.where(mask, frame, thres)

    border_size = 1  
    th_frame = cv2.copyMakeBorder(th_frame, border_size, border_size, border_size, border_size, cv2.BORDER_CONSTANT, value=thres)

    norm_frame = cv2.normalize(th_frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blurred = cv2.GaussianBlur(norm_frame, (3, 3), 0)

    edges = cv2.Canny(blurred, 70, 150)

    kernel = np.ones((3,3), np.uint8)
    #edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_contour = None
    best_score = -1  # Score based on area and temperature
    best_area = -1
    
    outlined_frame= cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    masked_frame = np.zeros_like(frame)

    for contour in contours:
        area = cv2.contourArea(contour)
        #print(area)
        if area < 30 or area > 180:
            continue
        
        # Compute bounding box
        x, y, w, h = cv2.boundingRect(contour)
        
        # Extract temperature values from the original frame
        max_temp = np.max(frame[y:y+h, x:x+w]) 

        # Only consider valid temperature ranges
        if 25 < max_temp < 34:
            score = area + max_temp*4  # Combined score of area and temperature
            if score > best_score:
                best_score = score
                best_contour = contour
                best_area = area

    centroid = None

    if best_contour is not None:
        best_contour = best_contour - np.array([[border_size, border_size]])   # To correct for border added
        cv2.drawContours(outlined_frame, [best_contour], -1, (255, 255, 255), thickness=1)

        # Compute centroid
        M = cv2.moments(best_contour)
        if M["m00"] != 0:
            cx = np.round((M["m10"] / M["m00"]), 2)
            cy =np.round((M["m01"] / M["m00"]), 2)
            centroid = (cx, cy)

        # Create mask from best contour
        contour_mask = np.zeros_like(frame, dtype=np.uint8)
        cv2.drawContours(contour_mask, [best_contour], -1, 1, thickness=cv2.FILLED)

        # Different 3 ways to remove background
        #masked_frame = frame * contour_mask
        #masked_frame = np.where(contour_mask, frame, 0)
        
        #soft_mask = distance_based_weight(contour_mask)
        #masked_frame = frame * contour_mask

        kernel = np.ones((3, 3), np.uint8)
        contour_mask = cv2.dilate(contour_mask, kernel, iterations=1)

        threshold_temp = frame[contour_mask == 1].mean() - frame[contour_mask == 1].std()  
        contour_mask = np.where((contour_mask == 1) & (frame > threshold_temp), 1, 0).astype(np.uint8)

        background_pixels = frame[contour_mask == 0]
        if len(background_pixels) > 0:
            background_mean = background_pixels.mean()
        else:
            background_mean = 0  # fallback if whole frame is masked

        # Subtract background mean from foreground pixels only
        masked_frame[contour_mask == 1] = frame[contour_mask == 1] - background_mean

        masked_frame = np.round(masked_frame, 2)
    return outlined_frame, edges, best_area, masked_frame

def detect_edges_s(frame):
    mask = (frame >= (np.nanmedian(frame) + 2.5*np.nanstd(frame)))  # Retain pixels above the threshold (3 std)
    thres = np.nanmedian(frame) + 1*np.nanstd(frame)
    th_frame = np.where(mask, frame, thres)

    border_size = 1  
    th_frame = cv2.copyMakeBorder(th_frame, border_size, border_size, border_size, border_size, cv2.BORDER_CONSTANT, value=thres)

    norm_frame = cv2.normalize(th_frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blurred = cv2.GaussianBlur(norm_frame, (3, 3), 0)

    edges = cv2.Canny(blurred, 120, 200)

    kernel = np.ones((3,3), np.uint8)
    #edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_contour = None
    best_score = -1  # Score based on area and temperature
    best_area = -1
    
    outlined_frame= cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    masked_frame = np.zeros_like(frame)

    for contour in contours:
        area = cv2.contourArea(contour)
        #print(area)
        if area < 8 or area > 40:
            continue
        
        # Compute bounding box
        x, y, w, h = cv2.boundingRect(contour)
        
        # Extract temperature values from the original frame
        max_temp = np.max(frame[y:y+h, x:x+w]) 

        # Only consider valid temperature ranges
        if 23 < max_temp < 34:
            score = area + max_temp*6  # Combined score of area and temperature
            if score > best_score:
                best_score = score
                best_contour = contour
                best_area = area

    centroid = None

    if best_contour is not None:
        best_contour = best_contour - np.array([[border_size, border_size]])   # To correct for border added
        cv2.drawContours(outlined_frame, [best_contour], -1, (255, 255, 255), thickness=1)

        # Compute centroid
        M = cv2.moments(best_contour)
        if M["m00"] != 0:
            cx = np.round((M["m10"] / M["m00"]), 2)
            cy =np.round((M["m01"] / M["m00"]), 2)
            centroid = (cx, cy)

        # Create mask from best contour
        contour_mask = np.zeros_like(frame, dtype=np.uint8)
        cv2.drawContours(contour_mask, [best_contour], -1, 1, thickness=cv2.FILLED)

        # Different 3 ways to remove background
        #masked_frame = frame * contour_mask
        #masked_frame = np.where(contour_mask, frame, 0)
        
        #soft_mask = distance_based_weight(contour_mask)
        #masked_frame = frame * contour_mask

        contour_mask = cv2.dilate(contour_mask, kernel, iterations=1)

        background_pixels = frame[contour_mask == 0]
        if len(background_pixels) > 0:
            background_mean = background_pixels.mean()
        else:
            background_mean = 0  # fallback if whole frame is masked

        # Subtract background mean from foreground pixels only
        masked_frame[contour_mask == 1] = frame[contour_mask == 1] - background_mean

        masked_frame = np.round(masked_frame, 2)
    return outlined_frame, edges, best_area, masked_frame

###########################################################################################

def update_frame():
    idx = frame_idx[0]
    frame = data[idx].reshape(H, W)
    frame = np.fliplr(frame)
    #inter = cover(frame)
    inter = scipy.ndimage.zoom(frame, (2,2), order=2)
    
    #outlined_frame, edges, best_area, masked_frame = detect_edges(frame)

    diff = frame - background_mean
    #diff2 = np.where(diff < (np.mean(diff) +  np.std(diff)), 0, diff)
    #clean = diff + np.median(frame)
    clean = diff + np.percentile(frame, 20)
    #clean = np.where(clean > np.mean(clean)+np.std(clean),clean,np.mean(clean)+np.std(clean))
    clean_inter = scipy.ndimage.zoom(clean, (2,2), order=2)

    im1.set_data(frame)
    im2.set_data(background_mean)
    im3.set_data(diff)
    im4.set_data(clean_inter)

    low_percentile = np.percentile(frame, 10)
   
    stats_text.set_text(f"Frame {idx+1}/{num_frames} | Med1: {np.median(frame):.2f}° | Med4: {np.median(clean):.2f}°\n | Max1: {frame.max():.2f} | Max4: {clean.max():.2f}°")
    
    fig.suptitle("Thermal Frame Viewer (← / → to navigate)", fontsize=14)
    fig.canvas.draw_idle()

def on_key(event):
    if event.key == 'right' and frame_idx[0] < num_frames - 1:
        frame_idx[0] += 1
        update_frame()
    elif event.key == 'left' and frame_idx[0] > 0:
        frame_idx[0] -= 1
        update_frame()

#############################################################################################################
#Main

merge_frames = False        # If true, merge fall and normal frames, 適用於有擷取跌倒前後的資料，若false則查看normal資料及background
folder_name = "train_dataset"
seq_name = "tim5_12"
if merge_frames == True:
    fall_csv_path = os.path.join(folder_name, "fall", f"{seq_name}_fall.csv")
    n_b_csv_path = os.path.join(folder_name, "normal", f"{seq_name}_normal_before.csv")
    n_a_csv_path = os.path.join(folder_name, "normal", f"{seq_name}_normal_after.csv")
    fall_data = pd.read_csv(fall_csv_path, header=None).values
    n_b_data = pd.read_csv(n_b_csv_path, header=None).values
    n_a_data = pd.read_csv(n_a_csv_path, header=None).values
    data = np.concatenate((n_b_data, fall_data, n_a_data), axis=0)
    print("Fall from ", len(n_b_data), " to ", len(n_b_data) + len(fall_data))
else:
    #data = pd.read_csv(os.path.join(folder_name, "background", f"tim_9_23_11.csv"), header=None).values
    data = pd.read_csv(os.path.join(folder_name, "normal", f"{seq_name}_normal.csv"), header=None).values

H, W = 24, 32
num_frames = data.shape[0]
frame_idx = [0]  # mutable index for inner scope

background = pd.read_csv("train_dataset/background/tim_9_23_11.csv", header=None).values
background_mean = np.mean(np.stack(background, axis=0), axis=0)
background_mean = np.fliplr(background_mean.reshape(H, W))

# Initialize the figure with two subplots: original and interpolated
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(10, 10))
plt.subplots_adjust(bottom=0.25)

# Initial frame
initial_frame = data[frame_idx[0]].reshape(H, W)
initial_frame = np.fliplr(initial_frame)
inter = scipy.ndimage.zoom(initial_frame, (2,2), order=2)
#outlined_frame, edges, best_area, masked_frame = detect_edges(initial_frame)

diff = initial_frame - background_mean
diff2 = np.where(diff < (np.mean(diff) +  np.std(diff)), 0, diff)
clean = diff2 + initial_frame.mean()
clean_inter = scipy.ndimage.zoom(clean, (2,2), order=2)
# Plot original and interpolated
im1 = ax1.imshow(initial_frame, cmap='jet', vmin=np.min(data), vmax=np.max(data))
im2 = ax2.imshow(background_mean, cmap='jet', vmin=np.min(data), vmax=np.max(data))
im3 = ax3.imshow(diff, cmap='jet', vmin=np.min(diff), vmax=np.max(diff))
im4 = ax4.imshow(clean_inter, cmap='jet', vmin=25, vmax=33)
ax1.set_title("Original")
ax2.set_title("Background")
ax3.set_title("Difference")
ax4.set_title("Output")

# Add colorbars to each subplot
cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
cbar1.set_label('Temperature (°C)', fontsize=10)

cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
cbar2.set_label('Temperature (°C)', fontsize=10)

cbar3 = fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)
cbar3.set_label('Temperature (°C)', fontsize=10)

cbar4 = fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)
cbar4.set_label('Temperature (°C)', fontsize=10)

# Add temperature stats as a text box inside the first subplot
stats_text = ax3.text(1.0, -1.6, "", transform=ax1.transAxes,
                      fontsize=12, color='white', bbox=dict(facecolor='black', alpha=0.5))


# Register keyboard interaction
fig.canvas.mpl_connect('key_press_event', on_key)

update_frame()
plt.show()
