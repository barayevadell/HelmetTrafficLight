# HelmetTrafficLight 🚦

## Project Overview 🏍️
**HelmetTrafficLight** is a deep learning project that simulates a **smart traffic light system** for intersections.  
The system is designed to **detect motorcycles** and **check if the rider is wearing a helmet**.  
If a motorcyclist is detected without a helmet, the traffic light will remain **red** and display a warning message.  
The light will only switch to **green** once the rider is wearing a helmet.

This project demonstrates the integration of **computer vision, deep learning models, and traffic control logic** to improve road safety.

---

## Features ⚡
- **Traffic Light Simulation**  
  A graphical traffic light (red, red+yellow, green, yellow) implemented with OpenCV.  

- **Motorcycle Detection**  
  A custom deep learning model (CNN) detects motorcycles approaching the intersection.  

- **Helmet Detection**  
  Another deep learning model classifies the detected rider as **helmet** or **no helmet**.  

- **Smart Control Logic**  
  - If no violation is detected → the traffic light cycles normally.  
  - If a motorcyclist without helmet is detected → the FSM blocks the transition to green and shows a warning.  

- **Image/Video Input**  
  The system can run on static images or on video streams simulating a real traffic camera.  

---

## Project Structure 📂

| Path                  | Description                              |
|-----------------------|------------------------------------------|
| `src/main.py`         | Entry point – runs the full simulation   |
| `src/traffic_light.py`| Traffic light FSM + OpenCV drawing       |
| `src/video_stream.py` | Loading images/videos for testing        |
| `src/detector.py`     | Motorcycle detection model               |
| `src/helmet_classifier.py` | Helmet vs. no-helmet classifier    |
| `data/`               | Sample input images/videos               |
| `models/`             | Trained model weights                    |
| `requirements.txt`    | Python dependencies                      |
| `README.md`           | Documentation file                       |

---

## How to Run ▶️

Open a terminal in the project root (`HelmetTrafficLight`) and run:

```bash
pip install -r requirements.txt
python src/main.py
```

A window named Traffic Light Demo will appear.
The light cycles between red → red+yellow → green → yellow → red.
If a helmetless rider is detected, the light stays red and a warning is shown.

**Exit options:**

- Press ESC

- Press q

- Or close the window by clicking the X button