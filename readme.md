# End-to-End Self-Driving Car  
### Behavioral Cloning using NVIDIA’s Architecture

This project implements an end-to-end deep learning model that predicts steering angles directly from raw camera input.  
The model is based on NVIDIA’s 2016 paper:

> **[End to End Learning for Self-Driving Cars](https://arxiv.org/pdf/1604.07316v1)**

It is trained inside the Unreal Engine–based Udacity Self-Driving Car Simulator using manually collected driving data.

[Click to Watch Full Demo Video](https://youtu.be/7VmfrNojgwo)
<a href="https://youtu.be/7VmfrNojgwo" title="Self-Driving-Car Demo"><img src="https://github.com/user-attachments/assets/0ef87dad-9deb-4c8c-b2f3-bec2ab9d27c9" alt="Alternate Text" width="1044" height="4009" /></a>

## Objective

Learn a direct mapping:


Image → Steering Angle


Instead of explicitly detecting lanes or road geometry, the neural network learns visual features automatically and outputs a continuous steering value.

This approach is known as **behavioral cloning** — the model learns by imitating human driving behavior.

No lane detection.  
No rule-based logic.  
pixels → steering angle.


## 🕹 Simulator & Data Collection

Data was collected using the Udacity Self-Driving Car Simulator:

- https://github.com/udacity/self-driving-car-sim


##  Why Three Cameras?

Training only on center images makes the model fragile.  
If the car drifts slightly, it doesn’t know how to recover.

To solve this:

- Left image → steering + correction  
- Right image → steering − correction  

This teaches the model recovery behavior when it is offset from the lane center.

This small detail significantly improves driving stability.



##  Model Architecture (NVIDIA 2016)

The architecture follows NVIDIA’s original design:

### Structure

```
Input (66x200x3)
↓
Conv 24 filters, 5x5, stride 2
Conv 36 filters, 5x5, stride 2
Conv 48 filters, 5x5, stride 2
Conv 64 filters, 3x3
Conv 64 filters, 3x3
↓
Flatten
↓
FC 100
FC 50
FC 10
↓
Output (Steering Angle)
```

### Key Details

- 5 Convolutional layers for spatial feature extraction  
- 3 Fully Connected layers for policy learning  
- Final output: **1 neuron (regression)**  
- Loss function: Mean Squared Error  
- Optimizer: Adam
- Activation Function - ELU

## Preprocessing Pipeline
Raw images include unnecessary information such as sky and car hood.
Preprocessing steps:
- Crop top and bottom (remove sky + hood)
- Resize to match NVIDIA input dimensions
- Normalize pixel values
- Convert HWC -> CHW (Channel Height Width)

Why cropping matters:
The sky introduces variance but provides zero steering information.  
Removing it improves learning efficiency.



## Data Augmentation

Training on limited data leads to overfitting quickly.

To improve generalization:

- Random horizontal flip (invert steering angle)
- Random brightness adjustment
- Random shadow overlay
- Random horizontal translation

Flipping alone doubles the effective dataset size.
Augmentation forces the model to generalize rather than memorize.



## ⚙ Training Setup

- Epochs: 10  
- Loss: Mean Squared Error  
- Optimizer: Adam  
- Batch size: 100 (configure in `train.py`)  
- Learning rate: 0.001 or (1e-3) (configure in `train.py`)  

## Training observations:

- More data improves performance more than deeper networks.
- Augmentation significantly reduces overfitting.


## How to Run (recommended to use separate Python Virtual Environment  )

### 1️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 2️⃣ Collect-Data
###### Data Collection Process

1. Open the simulator  
2. Select **Training Mode**
3. Select Track
4. Press the **Red Record Button**
5. Drive as smoothly and consistently as possible
6. Stop recording

The simulator records:

- Center camera image  
- Left camera image  
- Right camera image  
- Steering angle  
- Throttle  
- Brake  
- Speed

All data is stored in:

```
data/
├── IMG/
└── driving_log.csv
```


### 3️⃣ Train the Model

```
python train.py
```

This will generate a trained model file (e.g., `best_model_first.pth`).

### 4️⃣ Run Autonomous Mode

```
python drive.py
```

Open the simulator → Select **Autonomous Mode** → Observe the car drive.


## 📁 Project Structure

```
self-driving-car/
│
├── data/
│ ├── IMG/
│ └── driving_log.csv
│
├── model.ipynb (Training NoteBook)
├── drive.py (Connects to simulator through Web-socket)
├── requirements.txt
└── README.md
```

##  Results

The trained model:

- Successfully completes the simulator track autonomously  
- Handles moderate curves smoothly
- Demonstrates recovery behavior when slightly offset
- Shows minor instability in extreme lighting conditions


## Key Learnings

- Data quality matters more than model complexity.
- Recovery training using left/right cameras is essential.
- Augmentation is required to prevent overfitting.
- Research paper implementation
- Deep learning model design  
- Data engineering pipeline  
- Simulator integration  
- Closed-loop autonomous control