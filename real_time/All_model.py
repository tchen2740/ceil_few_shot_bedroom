import torch
import torch.nn as nn
import torch.nn.functional as F

class CNN1(nn.Module):
    def __init__(self, num_classes=3):
        super(CNN1, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(p=0.2)

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(p=0.2)
        
        self.conv5 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv6 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(p=0.2)

        self.conv7 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.conv8 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout4 = nn.Dropout(p=0.2)

        self.conv9 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 2 * 1, 64)  # Adjusted for final spatial size
        self.fc2 = nn.Linear(64, num_classes)
        
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.dropout1(self.pool1(x))
        
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.dropout2(self.pool2(x))
        
        x = F.relu(self.conv5(x))
        x = F.relu(self.conv6(x))
        x = self.dropout3(self.pool3(x))
        
        x = F.relu(self.conv7(x))
        x = F.relu(self.conv8(x))
        x = self.dropout4(self.pool4(x))
        
        x = F.relu(self.conv9(x))
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, use_1x1conv=True):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1) if use_1x1conv else nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)  # Skip connection
        x = F.relu(self.conv1(x))
        x = self.conv2(x)
        x += residual  # Add skip connection
        return F.relu(x)

class CNN2(nn.Module):
    def __init__(self, num_classes=3):
        super(CNN2, self).__init__()
        self.res1 = ResidualBlock(1, 16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout(p=0.2)

        self.res2 = ResidualBlock(16, 32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout(p=0.2)
        
        self.res3 =ResidualBlock(32, 64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout(p=0.2)
        
        self.conv = nn.Conv2d(64, 32, kernel_size=3, padding=1)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 4 * 3, 64)  
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):
        x =self.res1(x)
        x = self.dropout1(self.pool1(x))
        
        x = self.res2(x)
        x = self.dropout2(self.pool2(x))
        
        x = self.res3(x)
        x = self.dropout3(self.pool3(x))
        
        x = self.conv(x)
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x
   
###########################################################################   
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
class CNN_BiLSTMModel(nn.Module):
    def __init__(self, input_channels, cnn_output_size, hidden_size, output_size, num_layer):
        super(CNN_BiLSTMModel, self).__init__()
        
        # CNN to process 32x24 image
        
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(8, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Linear(128 * 4 * 3, cnn_output_size),  
            nn.ReLU()
        )
    
        # LSTM to process sequence of CNN outputs
        self.lstm = nn.LSTM(cnn_output_size, hidden_size, num_layer, batch_first=True, bidirectional=True)
        
        # Attention layer
        self.attention = Attention(hidden_size)
        # Final classification layer
        self.fc = nn.Linear(hidden_size*2, output_size)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, 1, 24, 32)  # Reshape to (batch_size, seq_len, channels, height, width)

        # Process each image in the sequence through CNN
        x = x.view(-1, 1, 24, 32)  # Flatten the sequence dimension
        cnn_out = self.cnn(x)  # Pass through CNN
        cnn_out = cnn_out.view(batch_size, seq_len, -1)  # Reshape to (batch_size, seq_len, cnn_output_size)
        # Pass the CNN outputs through LSTM
        h_0 = torch.zeros(self.lstm.num_layers*2, batch_size, self.lstm.hidden_size).to(x.device)
        c_0 = torch.zeros(self.lstm.num_layers*2, batch_size, self.lstm.hidden_size).to(x.device)
        lstm_out, _ = self.lstm(cnn_out, (h_0, c_0))
        # Apply attention mechanism
        context_vector, _ = self.attention(lstm_out)
        
        # Final classification
        out = self.fc(context_vector)
        #out = self.fc(lstm_out[:, -1, :])
        
        return out
    
class CNN_BiLSTMModel_L(nn.Module):
    def __init__(self, input_channels, cnn_output_size, hidden_size, output_size, num_layer):
        super(CNN_BiLSTMModel_L, self).__init__()
        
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
        
        # LSTM to process sequence of CNN outputs
        self.lstm = nn.LSTM(cnn_output_size, hidden_size, num_layer, batch_first=True, bidirectional=True)
        # Attention layer
        self.attention = Attention(hidden_size)
        # Final classification layer
        self.fc = nn.Linear(hidden_size*2, output_size)

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        x = x.view(batch_size, seq_len, 1, 24*2, 32*2)  # Reshape to (batch_size, seq_len, channels, height, width)

        # Process each image in the sequence through CNN
        x = x.view(-1, 1, 24*2, 32*2)  # Flatten the sequence dimension
        cnn_out = self.cnn(x)  # Pass through CNN
        cnn_out = cnn_out.view(batch_size, seq_len, -1)  # Reshape to (batch_size, seq_len, cnn_output_size)
        
        # Pass the CNN outputs through LSTM
        h_0 = torch.zeros(self.lstm.num_layers*2, batch_size, self.lstm.hidden_size).to(x.device)
        c_0 = torch.zeros(self.lstm.num_layers*2, batch_size, self.lstm.hidden_size).to(x.device)
        lstm_out, _ = self.lstm(cnn_out, (h_0, c_0))
        # Apply attention mechanism
        context_vector, _ = self.attention(lstm_out)
        
        # Final classification
        out = self.fc(context_vector)
        #out = self.fc(lstm_out[:, -1, :])
        
        return out
