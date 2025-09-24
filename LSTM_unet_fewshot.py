import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
import cv2
import scipy.ndimage
import random

import random
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from pytorch_lightning.callbacks import ModelCheckpoint
from torchvision import transforms
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

# Modified from LSTM_edge_br.py, that use UNet instead of edge detection
# ---------- Custom Dataset ----------

class ThermalSequenceDataset2(Dataset):
    def __init__(self, sequences, labels, aug=True):
        self.sequences = sequences  # (N, 5, 768*4)
        self.labels = labels
        self.aug = aug
        self.H, self.W = 48, 64  # reshape target

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        sequence = self.sequences[idx]  
        label = self.labels[idx]

        sequence = sequence.reshape(-1, self.H, self.W).astype(np.float32)

        if self.aug:
            # Apply synthetic temperature shift (ambient variation)
            temp_shift = np.random.uniform(-2.0, 2.0)
            sequence += temp_shift

            # Random flips
            if random.random() > 0.5:
                sequence = np.flip(sequence, axis=2).copy()  # Horizontal
            if random.random() > 0.5:
                sequence = np.flip(sequence, axis=1).copy()  # Vertical

        # Z-score normalization per frame
        for i in range(sequence.shape[0]):
            frame = sequence[i] 
            sequence[i] = (frame - np.mean(frame)) / (np.std(frame) + 1e-6 )

        # Normalize for whole sequence
        #sequence = sequence - np.mean(sequence) / (np.std(sequence)+1e-6)

        # Convert to tensor and flatten
        sequence = torch.tensor(sequence, dtype=torch.float32).view(-1, self.H * self.W)
        return sequence, torch.tensor(label, dtype=torch.long)


def remove_background(frame):
    frame = frame.reshape(24, 32)
    frame = scipy.ndimage.zoom(frame, (2,2), order=2)
    mask = (frame >= (np.nanmedian(frame) + 2.5*np.nanstd(frame)))  # Retain pixels above the threshold (3 std)
    thres = np.nanmedian(frame) + 1*np.nanstd(frame)
    th_frame = np.where(mask, frame, thres)

    border_size = 1  
    th_frame = cv2.copyMakeBorder(th_frame, border_size, border_size, border_size, border_size, cv2.BORDER_CONSTANT, value=thres)

    norm_frame = cv2.normalize(th_frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blurred = cv2.GaussianBlur(norm_frame, (3, 3), 0)

    edges = cv2.Canny(blurred, 100, 200)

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
        if area < 40 or area > 180:
            continue
        
        # Compute bounding box
        x, y, w, h = cv2.boundingRect(contour)
        
        # Extract temperature values from the original frame
        max_temp = np.max(frame[y:y+h, x:x+w]) 

        # Only consider valid temperature ranges
        if 23 < max_temp < 34:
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

        contour_mask = cv2.dilate(contour_mask, kernel, iterations=1)
        # Multiply interpolated frame by mask
        
        #contour_mask = distance_based_weight(contour_mask)
        #masked_frame = frame * contour_mask
        masked_frame = np.where(contour_mask, frame, np.nanmedian(frame))
        
        """
        background_pixels = frame[contour_mask == 0]
        if len(background_pixels) > 0:
            background_mean = background_pixels.mean()
        else:
            background_mean = 0  # fallback if whole frame is masked
        masked_frame[contour_mask == 1] = frame[contour_mask == 1] - background_mean"""
        
    masked_frame = np.round(masked_frame, 2)
    masked_frame = masked_frame.reshape(1, -1)
    return masked_frame

def subtract_background_batch(frames, contour_masks):
    """
    frames: shape (N, H, W)
    contour_masks: binary masks, shape (N, H, W), 1 for foreground(human), 0 for background
    Returns: background-subtracted frames, shape (N, H, W)
    """
    # Extract background pixels (mask == 0)
    background_pixels = np.where(contour_masks == 0, frames, np.nan)  # Use NaN to ignore foreground

    # Compute mean of background pixels per frame (ignoring NaNs)
    background_means = np.nanmean(background_pixels, axis=(1, 2), keepdims=True)  # Shape: (N, 1, 1)

    # Handle edge case where entire frame is masked (fallback to 0)
    background_means = np.where(np.isnan(background_means), 0, background_means)

    # Subtract background mean only on foreground regions (mask == 1)
    masked_frames = np.zeros_like(frames)
    masked_frames[contour_masks == 1] = (frames[contour_masks == 1] - background_means.repeat(frames.shape[1], axis=1).repeat(frames.shape[2], axis=2)[contour_masks == 1])

    return masked_frames

def remove_background_batch(frames, umodel, device='cuda',apply_mask=2):  #Three ways to apply mask(2 is best)
    # frames: shape (N, H, W)
    median_vals = np.median(frames, axis=(1, 2), keepdims=True)
    #frames = np.where(frames > 35, median_vals, frames)

    # Normalize
    frames_flat = frames.reshape(frames.shape[0], -1)
    means = frames_flat.mean(axis=1, keepdims=True)
    stds = frames_flat.std(axis=1, keepdims=True) + 1e-6
    frames_norm = (frames_flat - means) / stds

    # Convert to tensor
    input_tensor = torch.tensor(frames_norm, dtype=torch.float32).to(device)

    # UNet inference
    with torch.no_grad():
        outputs = umodel(input_tensor)
        masks = (outputs > 0.3).float().squeeze(1).cpu().numpy()  # Shape: (N, H, W) Can adjust threshold (0.2 is bad)

    # Apply mask to original frames
    if apply_mask == 1:
        masked_frames = frames * masks
    elif apply_mask == 2:
        masked_frames = np.where(masks, frames, median_vals)
    else:
        masked_frames = subtract_background_batch(frames, masks)
              
    masked_frames_flat = masked_frames.reshape(masked_frames.shape[0], -1)  # Reshape to (N, H*W)

    return masked_frames_flat
# ---------- Data Preparation ----------
def create_sample(folder_path, assign_label, unet_model, device, br=2):   # br=1 for Edge br, br=2 for UNet
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.csv')])

    block_size = 10
    sample_size = 5  # Sequence length (4)
    step_size = 1   # Shift by 1 frame within the block to create overlapping sequences 

    sequences = []
    labels = []

    for file in files:
        path = os.path.join(folder_path, file)
        data = pd.read_csv(path, header=None).values.astype(np.float32)
        
        # Process the data in blocks of 10 frames
        num_blocks = len(data) // block_size
        
        for block_idx in range(num_blocks):
            block_start = block_idx * block_size
            block_end = block_start + block_size
            block = np.array(data[block_start:block_end])

            if br==2:
                # Prepare batch for UNet (shape: block_size, H, W)
                block_reshaped = []
                for frame in block:
                    frame = frame.reshape(24, 32)
                    frame = scipy.ndimage.zoom(frame, (2,2), order=2)  # Now shape (48,64)
                    block_reshaped.append(frame)
                block_reshaped = np.array(block_reshaped)

                # Batch UNet inference
                masked_block = remove_background_batch(block_reshaped, unet_model, device)

                block = masked_block.reshape(block_size, 1, -1)  # shape: (block_size, 1, H*W)
            elif br==1:
                new_block = []
                for frame in block:
                    masked_frame = remove_background(frame)
                    new_block.append(masked_frame)
                block = np.array(new_block)  # Replace block with masked frames
            else:
                new_block = []
                for frame in block:
                    frame = frame.reshape(24, 32)
                    frame = scipy.ndimage.zoom(frame, (2,2), order=2)
                    frame = frame.reshape(1, -1)    
                    new_block.append(frame)
                block = np.array(new_block)  # Replace block with masked frames
                
            for start_idx in range(0, block_size - sample_size + 1, step_size):
                end_idx = start_idx + sample_size
                sequence = block[start_idx:end_idx]
                
                #if np.std(sequence) != 0:
                #sequence = (sequence - np.mean(sequence)) / (np.std(sequence) + 1e-6 ) # Z-score normalization
                #sequence = compute_optical_flow(sequence)
            
                sequences.append(sequence)
                if (assign_label== 1):
                    labels.append(1)
                else:
                    labels.append(0)
                
    return np.array(sequences), np.array(labels)    


# New version, create sample with length 5 but the fall seq is not fixed 10 frames
def create_sample_v(folder_path, assign_label, unet_model, device, br=2):   # br=1 for Edge br, br=2 for UNet
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.csv')])

    sample_size = 5  # Sequence length (4)
    step_size = 1   # Shift by 1 frame within the block to create overlapping sequences 

    sequences = []
    labels = []

    for file in files:
        path = os.path.join(folder_path, file)
        block = pd.read_csv(path, header=None).values.astype(np.float32)
        
        block_size = len(block)

        if br==2:
            # Prepare batch for UNet (shape: block_size, H, W)
            block_reshaped = []
            for frame in block:
                frame = frame.reshape(24, 32)
                frame = scipy.ndimage.zoom(frame, (2,2), order=2)  # Now shape (48,64)
                block_reshaped.append(frame)
            block_reshaped = np.array(block_reshaped)

            # Batch UNet inference
            masked_block = remove_background_batch(block_reshaped, unet_model, device)

            block = masked_block.reshape(block_size, 1, -1)  # shape: (block_size, 1, H*W)
        elif br==1:
            new_block = []
            for frame in block:
                masked_frame = remove_background(frame)
                new_block.append(masked_frame)
            block = np.array(new_block)  # Replace block with masked frames
        else:
            new_block = []
            for frame in block:
                frame = frame.reshape(24, 32)
                frame = scipy.ndimage.zoom(frame, (2,2), order=2)
                frame = frame.reshape(1, -1)    
                new_block.append(frame)
            block = np.array(new_block)  # Replace block with masked frames
            block = block.reshape(block_size, 1, -1)
            
        for start_idx in range(0, block_size - sample_size + 1, step_size):
            end_idx = start_idx + sample_size
            sequence = block[start_idx:end_idx]
            
            sequences.append(sequence)
            if (assign_label== 1):
                labels.append(1)
            else:
                labels.append(0)
                
    return np.array(sequences), np.array(labels)   

# Newer version, create sample with length 5 but the fall seq is not fixed 10 frames, also subtract the background
def create_sample_v2(folder_path, assign_label, unet_model, device, br=2):   # br=1 for Edge br, br=2 for UNet
    files = sorted([f for f in os.listdir(folder_path) if f.endswith('.csv')])

    sample_size = 5  # Sequence length (4)
    step_size = 1   # Shift by 1 frame within the block to create overlapping sequences 

    sequences = []
    labels = []

    for file in files:
        if file.startswith('tim1'): # and (file.endswith('fall.csv') or file.endswith('normal.csv')):
            background = pd.read_csv('train_dataset/background/tim_9_8_16.csv', header=None).values
            #print("tim1")
            #continue
        elif file.startswith('tim2'): #and (file.endswith('fall.csv') or file.endswith('normal.csv')):
            background = pd.read_csv('train_dataset/background/tim_9_9_21.csv', header=None).values 
            #print("tim2")
        elif file.startswith('tim3'): #and (file.endswith('fall.csv') or file.endswith('normal.csv')):
            background = pd.read_csv('test_dataset/background/tim_9_9_17.csv', header=None).values
            #print("tim3")   
        elif file.startswith('mm'): #and (file.endswith('fall.csv') or file.endswith('normal.csv')):
            background = pd.read_csv('train_dataset/background/mm_9_10_11.csv', header=None).values
            #print("mm")
        elif file.startswith('tim4'): #and (file.endswith('fall.csv') or file.endswith('normal.csv')):
            background = pd.read_csv('test_dataset/background/tim_9_12_13.csv', header=None).values
            #continue
        elif file.startswith('tim5'): #and (file.endswith('fall.csv') or file.endswith('normal.csv')):
            #background = pd.read_csv('train_dataset/background/tim_9_23_11.csv', header=None).values
            continue
        else:
            print("Not load the file: ", file)
            continue
        path = os.path.join(folder_path, file)
        block = pd.read_csv(path, header=None).values.astype(np.float32)
        
        block_size = len(block)

        background_mean = np.mean(np.stack(background, axis=0), axis=0)
        background_mean = background_mean.reshape(24, 32)

        if br==2:
            
            # Prepare batch for UNet (shape: block_size, H, W)
            block_reshaped = []
            for frame in block:
                frame = frame.reshape(24, 32)
                diff = frame - background_mean
                cleaned_frame = diff + np.median(frame)
                cleaned_frame = scipy.ndimage.zoom(cleaned_frame, (2,2), order=2)  # Now shape (48,64)
                block_reshaped.append(cleaned_frame)
            block_reshaped = np.array(block_reshaped)

            # Batch UNet inference
            masked_block = remove_background_batch(block_reshaped, unet_model, device)

            block = masked_block.reshape(block_size, 1, -1)  # shape: (block_size, 1, H*W)
        elif br==1:
            new_block = []
            for frame in block:
                masked_frame = remove_background(frame)
                new_block.append(masked_frame)
            block = np.array(new_block)  # Replace block with masked frames
        else:
            block_reshaped = []
            for frame in block:
                frame = frame.reshape(24, 32)
                diff = frame - background_mean
                cleaned_frame = diff + np.median(frame)
                cleaned_frame = scipy.ndimage.zoom(cleaned_frame, (2,2), order=2)  # Now shape (48,64)
                mean = np.mean(cleaned_frame)
                cleaned_frame = np.where(cleaned_frame >= (mean + np.std(cleaned_frame)),cleaned_frame, mean)
                cleaned_frame = cleaned_frame.reshape(1, -1)
                block_reshaped.append(cleaned_frame)
            block_reshaped = np.array(block_reshaped)
            block = block_reshaped.reshape(block_size, 1, -1)

            
        for start_idx in range(0, block_size - sample_size + 1, step_size):
            end_idx = start_idx + sample_size
            sequence = block[start_idx:end_idx]
            
            sequences.append(sequence)
            if (assign_label== 1):
                labels.append(1)
            else:
                labels.append(0)
                
    return np.array(sequences), np.array(labels) 


def prepare_datasets(fall_train_dir, normal_train_dir, fall_test_dir, normal_test_dir, test=True, ten_block=True, rb=False):
    # Load UNet
    device = torch.device("cuda")
    umodel = UNet().to(device)
    umodel.load_state_dict(torch.load("./unet_refined_model.pth", map_location=device))
    umodel.eval()
    print("UNet loaded")

    # Load raw frames
    # If ten_block is True, load 10 frames, if False, load varied length sequence then generate samples
    if ten_block:
        print("Ten block")
        fall_train_samples, fall_train_labels = create_sample(fall_train_dir,1, umodel, device)
        normal_train_samples, normal_train_labels = create_sample(normal_train_dir,0, umodel, device)
    else:
        print("Varied block size")
        if rb:
            fall_train_samples, fall_train_labels = create_sample_v2(fall_train_dir,1, umodel, device)
            normal_train_samples, normal_train_labels = create_sample_v2(normal_train_dir,0, umodel, device)
        else: 
            fall_train_samples, fall_train_labels = create_sample_v(fall_train_dir,1, umodel, device)
            normal_train_samples, normal_train_labels = create_sample_v(normal_train_dir,0, umodel, device)
        
    X_train = np.concatenate((fall_train_samples, normal_train_samples), axis=0)  
    y_train = np.concatenate((fall_train_labels, normal_train_labels), axis=0)  
    print("Train sample:",fall_train_samples.shape, normal_train_samples.shape)

    if test:
        if ten_block:
            fall_test_samples, fall_test_labels = create_sample(fall_test_dir,1, umodel, device)
            normal_test_samples, normal_test_labels = create_sample(normal_test_dir,0, umodel, device)
        else:
            if rb:
                fall_test_samples, fall_test_labels = create_sample_v2(fall_test_dir,1, umodel, device)
                normal_test_samples, normal_test_labels = create_sample_v2(normal_test_dir,0, umodel, device)
            else:
                fall_test_samples, fall_test_labels = create_sample_v(fall_test_dir,1, umodel, device)
                normal_test_samples, normal_test_labels = create_sample_v(normal_test_dir,0, umodel, device)

        X_test = np.concatenate((fall_test_samples, normal_test_samples), axis=0) 
        y_test = np.concatenate((fall_test_labels, normal_test_labels), axis=0) 
        print("Test sample:",fall_test_samples.shape, normal_test_samples.shape)
    else: 
        X_train, X_test, y_train, y_test = train_test_split(X_train, X_test, test_size=0.2, random_state=42)
     
    
    print(X_train.shape, y_train.shape)
    print(X_test.shape, y_test.shape)

    # Create Dataset and DataLoader
    train_dataset = ThermalSequenceDataset2(X_train, y_train, aug=True)
    test_dataset = ThermalSequenceDataset2(X_test, y_test, aug=False)

    return train_dataset, test_dataset

########################################################################################
class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, init_features=8):
        super(UNet, self).__init__()

        features = init_features
        self.encoder1 = UNet._block(in_channels, features, name="enc1")
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 48x64 → 24x32

        self.encoder2 = UNet._block(features, features * 2, name="enc2")
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 24x32 → 12x16

        self.encoder3 = UNet._block(features * 2, features * 4, name="enc3")
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 12x16 → 6x8

        self.encoder4 = UNet._block(features * 4, features * 8, name="enc4")
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)  # 6x8 → 3x4

        self.bottleneck = UNet._block(features * 8, features * 16, name="bottleneck")  # 3x4

        self.upsample4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.reduce4 = nn.Conv2d(features * 16, features * 8, kernel_size=1)
        self.decoder4 = UNet._block(features * 16, features * 8, name="dec4")

        self.upsample3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.reduce3 = nn.Conv2d(features * 8, features * 4, kernel_size=1)
        self.decoder3 = UNet._block(features * 8, features * 4, name="dec3")

        self.upsample2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.reduce2 = nn.Conv2d(features * 4, features * 2, kernel_size=1)
        self.decoder2 = UNet._block(features * 4, features * 2, name="dec2")

        self.upsample1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.reduce1 = nn.Conv2d(features * 2, features, kernel_size=1)
        self.decoder1 = UNet._block(features * 2, features, name="dec1")

        self.conv = nn.Conv2d(in_channels=features, out_channels=out_channels, kernel_size=1)

    def forward(self, x):
        batch_size, image_size = x.size()
        x = x.view(batch_size, 1, 48, 64)

        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upsample4(bottleneck)
        dec4 = self.reduce4(dec4)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)

        dec3 = self.upsample3(dec4)
        dec3 = self.reduce3(dec3)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)

        dec2 = self.upsample2(dec3)
        dec2 = self.reduce2(dec2)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)

        dec1 = self.upsample1(dec2)
        dec1 = self.reduce1(dec1)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return torch.sigmoid(self.conv(dec1))

    @staticmethod
    def _block(in_channels, features, name):
        return nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=features,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(num_features=features),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                in_channels=features,
                out_channels=features,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(num_features=features),
            nn.ReLU(inplace=True),
        )
############################################################################################
# Define attention module
class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attention_weights = nn.Linear(hidden_size * 2, 1, bias=False)  # Hidden size doubled for BiLSTM

    def forward(self, lstm_outputs):
        # lstm_outputs: (batch_size, seq_len, hidden_size * 2)
        lstm_outputs_tanh = torch.tanh(lstm_outputs)
        scores = self.attention_weights(lstm_outputs_tanh)  # (batch_size, seq_len, 1)
        scores = torch.softmax(scores, dim=1)  # Normalize scores over the sequence length
        
        # Weighted sum of LSTM outputs
        context_vector = torch.sum(scores * lstm_outputs, dim=1)  # (batch_size, hidden_size * 2)
        return context_vector, scores

# Define the LightningModule
class CNN_BiLSTMModel(pl.LightningModule):
    def __init__(self, input_channels, cnn_output_size, hidden_size, output_size, num_layer, lr=0.00005):
        super(CNN_BiLSTMModel, self).__init__()
        
        # CNN to process 48*64 image
        
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 3, cnn_output_size),  
            nn.ReLU()
        )
        self.dropout = nn.Dropout(p=0.1)
        # LSTM to process sequence of CNN outputs
        self.lstm = nn.LSTM(cnn_output_size, hidden_size, num_layer, batch_first=True, bidirectional=True)
        
        # Attention layer
        self.attention = Attention(hidden_size)
        
        # Final classification layer
        self.fc = nn.Linear(hidden_size*2, output_size)

        weights = torch.tensor([1.0, 2.0]).to(self.device)  # tune second value
        self.criterion = nn.CrossEntropyLoss(weight=weights)
        #self.criterion = nn.CrossEntropyLoss()
        self.lr = lr
    
        # Placeholder for validation predictions and labels
        self.val_predictions = []
        self.val_labels = []

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, 1, 24*2, 32*2)  # Reshape to (batch_size, seq_len, channels, height, width)

        # Process each image in the sequence through CNN
        x = x.view(-1, 1, 24*2, 32*2)  # Flatten the sequence dimension
        cnn_out = self.cnn(x)  # Pass through CNN
        cnn_out = cnn_out.view(batch_size, seq_len, -1)  # Reshape to (batch_size, seq_len, cnn_output_size)
        cnn_out = self.dropout(cnn_out)
        # Pass the CNN outputs through LSTM
        h_0 = torch.zeros(self.lstm.num_layers*2, batch_size, self.lstm.hidden_size).to(self.device)
        c_0 = torch.zeros(self.lstm.num_layers*2, batch_size, self.lstm.hidden_size).to(self.device)
        lstm_out, _ = self.lstm(cnn_out, (h_0, c_0))
        # Apply attention mechanism
        context_vector, _ = self.attention(lstm_out)
        
        # Final classification
        out = self.fc(context_vector)
        #out = self.fc(lstm_out[:, -1, :])
        
        return out

    def training_step(self, batch, batch_idx):
        sequences, labels = batch
        outputs = self(sequences)
        loss = self.criterion(outputs, labels)
        _, predicted = torch.max(outputs.data, 1)
        correct = (predicted == labels).sum().item()
        accuracy = correct / labels.size(0)
        self.log('train_loss', loss)
        self.log('train_acc', accuracy)
        return loss
    
    def validation_step(self, batch, batch_idx):
        sequences, labels = batch
        outputs = self(sequences)
        loss = self.criterion(outputs, labels)
        _, predicted = torch.max(outputs.data, 1)
        correct = (predicted == labels).sum().item()
        accuracy = correct / labels.size(0)

        # Collect predictions and labels for confusion matrix
        self.val_predictions.append(predicted.cpu())
        self.val_labels.append(labels.cpu())

        self.log('val_loss', loss)
        self.log('val_acc', accuracy)
        return {'val_loss': loss, 'val_acc': accuracy}

    def on_validation_epoch_end(self):
        # Concatenate predictions and labels
        predictions = torch.cat(self.val_predictions).to(self.device).cpu().numpy()
        labels = torch.cat(self.val_labels).to(self.device).cpu().numpy()

        precision = precision_score(labels, predictions, pos_label=1, average='binary')
        recall = recall_score(labels, predictions, pos_label=1, average='binary')

        self.log('val_precision', precision)
        self.log('val_recall', recall)

        # Compute the confusion matrix
        cm = confusion_matrix(labels, predictions)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel('Predicted Labels')
        ax.set_ylabel('True Labels')
        ax.set_title('Confusion Matrix')

        # Log the confusion matrix to TensorBoard
        if precision > 0.5 and recall > 0.5:
            self.logger.experiment.add_figure("Confusion Matrix", fig, self.current_epoch)
        
        plt.close(fig)  # Close the figure after logging

        # Reset for the next epoch
        self.val_predictions = []
        self.val_labels = []

    def configure_optimizers(self):
        #optimizer = optim.Adam(self.parameters(), lr=self.lr, weight_decay=5e-5)   #3e-5
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=self.lr, weight_decay=5e-5)
        return optimizer
# Main
# ---------- Create Sample ----------
"""old_fall_folder = '../ceil_fall/fall_train'
old_normal_folder = '../ceil_fall/normal_train'
old_fall_test_folder = '../ceil_fall/fall_test'
old_normal_test_folder = '../ceil_fall/normal_test'
old_train_dataset, old_test_dataset = prepare_datasets(old_fall_folder, old_normal_folder, old_fall_test_folder, old_normal_test_folder, test=True, ten_block=True)
"""
old_fall_folder = '../ceil_few_shot/train_dataset/fall'
old_normal_folder = '../ceil_few_shot/train_dataset/normal'
old_fall_test_folder = '../ceil_few_shot/test_dataset/fall'
old_normal_test_folder = '../ceil_few_shot/test_dataset/normal'
old_train_dataset, old_test_dataset = prepare_datasets(old_fall_folder, old_normal_folder, old_fall_test_folder, old_normal_test_folder, test=True, ten_block=False, rb=False)

new_fall_folder = './train_dataset/fall'
new_normal_folder = './train_dataset/normal'
new_fall_test_folder = './test_dataset/fall'
new_normal_test_folder = './test_dataset/normal'
new_train_dataset, new_test_dataset = prepare_datasets(new_fall_folder, new_normal_folder, new_fall_test_folder, new_normal_test_folder, test=True, ten_block=False, rb=True)

combined_train_dataset = torch.utils.data.ConcatDataset([new_train_dataset,torch.utils.data.Subset(old_train_dataset, range(len(new_train_dataset)//4))])

#subset_size = len(new_train_dataset) // 4  
#indices = random.sample(range(len(old_train_dataset)), subset_size)
#old_subset = torch.utils.data.Subset(old_train_dataset, indices)
#combined_train_dataset = torch.utils.data.ConcatDataset([new_train_dataset, old_subset])

# Create DataLoaders
bs = 8   # 原本是32
train_loader = DataLoader(combined_train_dataset, batch_size=bs, shuffle=True)
new_test_loader = DataLoader(new_test_dataset, batch_size=bs, shuffle=False)   
old_test_loader = DataLoader(old_test_dataset, batch_size=bs, shuffle=False) 

# Hyperparameters
input_channels = 1     #2 for optical flow  
cnn_output_size = 128   #128
hidden_size =  256   #256  
output_size = 2  # Number of classes
num_layer = 1
learning_rate = 0.00001   # original is 0.00005

# Instantiate the model
model = CNN_BiLSTMModel(input_channels, cnn_output_size, hidden_size, output_size, num_layer, lr=learning_rate)
checkpoint = torch.load("../ceil_br/lightning_logs_cnnbilstm_br_unet/fall_classification/version_21/checkpoints/best-checkpoint-v2.ckpt")
model.load_state_dict(checkpoint["state_dict"],strict=False)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#model.load_state_dict(torch.load("../ceil_few_shot/cnn_bilstm_finetuned_newroom_best.pth", map_location=device),strict=False)

model.to(device)


tune = True
if tune:
    # TensorBoard logger
    tb_logger_1 = TensorBoardLogger("lightning_logs_cnnbilstm_unet_fewshot_bedroom", name="stage_1")
    #tb_logger_2 = TensorBoardLogger("lightning_logs_cnnbilstm_unet_fewshot_bedroom", name="stage_2")
    tb_logger_3= TensorBoardLogger("lightning_logs_cnnbilstm_unet_fewshot_bedroom", name="stage_3")
    #tb_logger_4 = TensorBoardLogger("lightning_logs_cnnbilstm_unet_fewshot_bedroom", name="stage_4")

    # Define the checkpoint callback
    checkpoint_callback = ModelCheckpoint(
        monitor="val_acc",  # Metric to monitor
        mode="max",              # Save the model with the highest accuracy
        filename="best-checkpoint",  # File name for the saved model
        save_top_k=1,            # Save only the best model
        verbose=True             # Print info when saving
    )

    # === Stage 1: Fine-tune classifier only ===
    print("\n[Stage 1] Fine-tuning classifier only...\n")

    freeze = True
    # Freeze all parameters
    if freeze:
        for param in model.parameters():
            param.requires_grad = False

        # Unfreeze final classification layer
        for param in model.fc.parameters():
            param.requires_grad = True

    model.lr = 1e-5

    trainer = pl.Trainer(
        max_epochs=25,
        accelerator="auto",
        devices="auto",
        logger=tb_logger_1,
        callbacks=[checkpoint_callback]
    )
    trainer.fit(model, train_loader, new_test_loader)  # validate on new room test set
    
    # === Stage 2: Fine-tune early CNN layers + classifier ===
    """print("\n[Stage 2] Fine-tuning early attention layers + classifier...\n")

    # Freeze everything again
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze 
    for param in model.attention.attention_weights.parameters():
        param.requires_grad = True
    # Keep classifier unfrozen
    for param in model.fc.parameters():
        param.requires_grad = True

    model.lr = 1e-6

    trainer = pl.Trainer(
        max_epochs=5,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=tb_logger_2,
        callbacks=[checkpoint_callback]
    )
    trainer.fit(model, train_loader, new_test_loader)"""

    # === Stage 3: Fine-tune early CNN layers + classifier ===
    print("\n[Stage 3] Unfreeze CNN layers...\n")

    # Freeze everything again
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze CNN
    for param in model.cnn.parameters():
        param.requires_grad = True
    # Unfreeze attention
    """for param in model.attention.attention_weights.parameters():
        param.requires_grad = True"""
    # Keep classifier unfrozen
    for param in model.fc.parameters():
        param.requires_grad = True

    # Lower learning rate for stage 3
    model.lr = 5e-7

    trainer = pl.Trainer(
        max_epochs=30,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=tb_logger_3,
        callbacks=[checkpoint_callback]
    )
    trainer.fit(model, train_loader, new_test_loader)

    # === Stage 4: Fine-tune early CNN layers + classifier ===
    """print("\n[Stage 4] Fine-tuning whole model\n")

    # Freeze everything again
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze 
    for param in model.lstm.parameters():
        param.requires_grad = True
    # Unfreeze 
    for param in model.cnn.parameters():
        param.requires_grad = True
    # Unfreeze 
    for param in model.attention.attention_weights.parameters():
        param.requires_grad = True
    # Keep classifier unfrozen
    for param in model.fc.parameters():
        param.requires_grad = True

    # Lower learning rate for stage 4
    model.lr = 1e-7

    trainer = pl.Trainer(
        max_epochs=10,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=tb_logger_4,
        callbacks=[checkpoint_callback]
    )
    trainer.fit(model, train_loader, new_test_loader)"""

    # === Save final adapted model ===
    torch.save(model.state_dict(), "cnn_bilstm_finetuned_bedroom.pth")
    print("Two-stage fine-tuning complete. Model saved.")

    # To start tensorboard:   tensorboard --logdir lightning_logs_cnnbilstm_unet_fewshot_bedroom/

def test_model(model, test_loader, device, class_names=None):
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []
    all_inputs = []

    with torch.no_grad():
        for batch in test_loader:
            inputs, labels = batch
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_inputs.extend(inputs.cpu().numpy())  # Save raw input data

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_inputs = np.array(all_inputs)

    # Compute metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    conf_matrix = confusion_matrix(all_labels, all_preds)

    print("Test Results:")
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Precision: {precision:.6f}")
    print(f"Recall: {recall:.6f}")
    print(f"F1 Score: {f1:.6f}")
    print("\nConfusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, digits=4))

    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.show()

    # Identify false predictions
    false_mask = all_preds != all_labels
    false_inputs = all_inputs[false_mask]
    false_labels = all_labels[false_mask]
    false_preds = all_preds[false_mask]

    return  false_inputs, false_labels, false_preds
    

def visualize_false_predictions(false_inputs, false_labels, false_preds, class_names=None, max_samples=15):
    H, W = 48, 64
    num_samples = min(len(false_inputs), max_samples)
    print("Number of false predictions:", len(false_inputs))

    for i in range(num_samples):
        sequence = false_inputs[i]  # Shape: (T, 768*4)
        label = false_labels[i]
        pred = false_preds[i]

        fig, axes = plt.subplots(1, sequence.shape[0], figsize=(15, 3))
        fig.suptitle(f"True: {class_names[label] if class_names else label} | Predicted: {class_names[pred] if class_names else pred}",
                     fontsize=14, color="red")

        for t in range(sequence.shape[0]):
            frame = sequence[t].reshape(H, W)
            ax = axes[t]
            im = ax.imshow(frame, cmap='jet', vmin=frame.min(), vmax=frame.max())
            ax.axis('off')
            ax.set_title(f"Frame {t+1}")
            #cbar1 = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        plt.tight_layout()
        plt.show()


"""test_samples, test_labels = create_sample('../ceil_fall/fall_test',1)
print("Test sample:",test_samples.shape)
test_dataset = ThermalSequenceDataset2(test_samples, test_labels, aug=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)"""

#checkpoint = torch.load("../ceil_br/lightning_logs_cnnbilstm_br_unet/fall_classification/version_21/checkpoints/best-checkpoint-v2.ckpt")
#model.load_state_dict(checkpoint["state_dict"])

#model.load_state_dict(torch.load("cnn_bilstm_finetuned_newroom_best.pth", map_location=device),strict=False)

model.load_state_dict(torch.load("cnn_bilstm_finetuned_bedroom.pth", map_location=device))

model.eval()
print("Model loaded")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Test on new room")
false_inputs, false_labels, false_preds = test_model(model, new_test_loader, device, class_names=['normal', 'fall'])
visualize_false_predictions(false_inputs, false_labels, false_preds, class_names=["normal", "fall"], max_samples=5)

print("Test on old room")
false_inputs, false_labels, false_preds = test_model(model, old_test_loader, device, class_names=['normal', 'fall'])
visualize_false_predictions(false_inputs, false_labels, false_preds, class_names=["normal", "fall"], max_samples=5)