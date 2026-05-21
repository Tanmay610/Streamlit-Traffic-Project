# 🚦 AI-Based Smart Traffic Prediction System

An intelligent traffic analysis and prediction system that uses machine learning and computer vision to estimate congestion and provide actionable insights for better traffic management.

---

## ✨ Features
- 🚗 Traffic congestion prediction using a trained ML model
- 📊 Interactive web UI built with Streamlit
- 🧠 Computer vision with YOLOv8 for vehicle detection from images
- ⚡ Fast predictions with a simple, user-friendly interface

---

## 🧱 Project Structure

```
traffic-project/
│
├── backend/                # Models and core logic
│   ├── test_yolo.py        # YOLO testing script
│   ├── traffic_model.pkl   # Trained ML model (not included in repo)
│   ├── yolov8n.pt          # YOLO model (not included in repo)
│   └── TrafficTwoMonth.csv # Dataset (not included in repo)
│
├── frontend/               # Streamlit UI
│   └── app.py
│
├── screenshots/            # App screenshots (add images here)
├── requirements.txt        # Dependencies
└── README.md
```

---

## ⚙️ Installation & Setup

```bash
# Clone the repository
git clone https://github.com/Tanmay610/Streamlit-Traffic-Project.git
cd Streamlit-Traffic-Project

# Create virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate   # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Run the app locally
streamlit run streamlit_app.py
# or: streamlit run frontend/app.py
```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repo to [Streamlit-Traffic-Project](https://github.com/Tanmay610/Streamlit-Traffic-Project).
2. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
3. Select repository `Tanmay610/Streamlit-Traffic-Project`, branch `main`, and main file `streamlit_app.py`.
4. Click **Deploy**. The app installs dependencies from `requirements.txt` and system packages from `packages.txt`.

---

## 🚀 Future Improvements
- Real-time traffic data integration
- Mobile-friendly interface
- Improved model accuracy
- An AI virtual Chatbot

---

## 🛠️ Tech Stack
- Python
- Streamlit
- Scikit-learn
- YOLOv8
- Pandas, NumPy

---

## 👨‍💻 Author
Tanmay Khosla
Roll No. 2410998606
CSE AIFT 4D

---