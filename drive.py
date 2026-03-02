import socketio
import eventlet
import numpy as np
from flask import Flask
import torch
import base64
from io import BytesIO
from PIL import Image
import cv2
import torch
import torch.nn as nn
import os

sio = socketio.Server()
app = Flask(__name__)
speed_limit = 20

def img_preprocess(img):
    img = img[60:135,:,:]
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (200, 66))
    img = img / 255.0
    img = np.transpose(img, (2, 0, 1))   # HWC -> CHW
    return img

@sio.on('telemetry')
def telemetry(sid, data):
    speed = float(data['speed'])

    # Decode simulator image
    image = Image.open(BytesIO(base64.b64decode(data['image'])))
    image = np.asarray(image)
    image = img_preprocess(image)

    # Numpy -> Torch
    image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)  # shape (1,3,66,200)

    # Forward pass
    with torch.no_grad():
        steering_angle = float(model(image).item())

    # Control logic
    throttle = 1.0 - speed / speed_limit
    print(f"{steering_angle:.4f} {throttle:.4f} {speed:.2f}")
    send_control(steering_angle, throttle)

@sio.on('connect')
def connect(sid, environ):
    print("Connected")
    send_control(0, 0)

def send_control(steering_angle, throttle):
    sio.emit('steer', data={
        'steering_angle': str(steering_angle),
        'throttle': str(throttle)
    })

if __name__ == '__main__':
    class NvidiaModel(nn.Module):
        def __init__(self): 
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3,24 , kernel_size=5,stride=2),
                nn.ELU(),
                nn.Conv2d(24, 36 , kernel_size=5,stride=2),
                nn.ELU(),
                nn.Conv2d(36 , 48 , kernel_size=5,stride=2),
                nn.ELU(),
                nn.Conv2d(48, 64 , kernel_size=3),
                nn.ELU(),
                nn.Conv2d(64,64 , kernel_size=3),
                nn.ELU(),
            ) 

            self.fc = nn.Sequential(
                nn.Linear(64*1*18,100), 
                nn.ELU(),
                nn.Dropout(p=0.3),
                nn.Linear(100,50),
                nn.ELU(),
                nn.Dropout(p=0.3),
                nn.Linear(50,10),
                nn.ELU(),
                nn.Dropout(p=0.3),
                nn.Linear(10,1)
            )

        def forward(self,x):
            x = x * 2 - 1   # normalize to [-1,1]
            x = self.features(x)
            x = x.view(x.size(0), -1)
            return self.fc(x).squeeze(1)



    # Initialize + load weights
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model_first.pth")

    model = NvidiaModel()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    # Start server
    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)
