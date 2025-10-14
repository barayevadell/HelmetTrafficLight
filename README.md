# HelmetTrafficLight 🚦🪖

## Project Overview 🏍️  
**HelmetTrafficLight** is an intelligent traffic control simulation that integrates **computer vision, deep learning**, and **real‑time decision logic**.

The system detects **motorcycles** and checks whether **riders wear helmets**.  
If any rider without a helmet is detected, the traffic light remains **red** and displays a warning message.  
Once all riders wear helmets — or no motorcycles are present — the light returns to normal operation.

This project demonstrates **inter‑process communication** between a detection system and a traffic light FSM, using JSON as a shared bridge file.

---

## Features ⚡

- 🟢 **Real‑time Traffic Light Simulation**  
  Animated traffic light (RED → RED+YELLOW → GREEN → YELLOW) built with **OpenCV** and a custom finite state machine (`traffic_light.py`).

- 🧠 **Dual Deep Learning Models (YOLOv8)**  
  - **Motorcycle detection** via pretrained **COCO** weights (`yolov8n.pt`).  
  - **Helmet detection** via a secondary model (`best.pt`) downloaded from Hugging Face.

- 🧩 **Interactive GUI (Tkinter)**  
  - Select an image from the `/src/data` folder.  
  - See the original + analyzed image side‑by‑side with bounding boxes and detection labels.  
  - The system automatically writes a decision file to `/runtime/decision.json`.

- 🔄 **Bridge Communication**  
  The detection GUI (`detect_gui_from_data.py`) and the traffic light (`main.py`) run as **separate processes**, connected via the `decision.json` file.  
  Every update instantly affects the traffic light in real time.

- 🧰 **Fail‑Safe Logic**  
  - If no decision file exists → traffic light runs normally (green cycle).  
  - If a decision file exists with `"allow_green": false` → the red light is held and displays a “Helmet required” message.

---

## Project Structure 📂

| Path                           | Description                                                             |
|--------------------------------|-------------------------------------------------------------------------|
| `src/main.py`                  | Main entry point. Runs the traffic light and launches the GUI process. |
| `src/detect_gui_from_data.py` | Tkinter interface for analyzing motorcycle images and writing `decision.json`. |
| `src/traffic_light.py`        | Finite State Machine controlling light phases (OpenCV visualization).  |
| `runtime/decision.json`        | Bridge file that stores the latest decision (`allow_green`, counts, etc.). |
| `src/data/`                    | Folder containing sample test images.                                   |
| `requirements.txt`             | Python dependencies list.                                               |
| `README.md`                    | Project documentation (this file).                                      |

---

## Installation 🧩

Make sure you have **Python 3.10+** installed. Then install the required packages:

```bash
pip install -r requirements.txt
```

---
## Running the Project ▶️ 

Run both the detection GUI and traffic light logic together:

```bash
python src/main1.py
```

A GUI window will open where you can select an image from /src/data.
The detection system will process the image, then write a decision to runtime/decision.json, which updates the traffic light accordingly.

---

## decision.json Format 📄

After every image is processed, the following structure is written to runtime/decision.json:

```json
{
  "riders_total": 1,
  "riders_with_helmet": 0,
  "required_ratio": 1.0,
  "allow_green": false,
  "updated_at": 1699999999.0
}
```


