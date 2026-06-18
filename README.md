# Aditya-L1 Solar Flare Observatory

An automated, end-to-end algorithmic pipeline and real-time dashboard for the **nowcasting** (real-time detection & classification) and **forecasting** (predictive alerting) of solar flares. This system utilizes combined soft and hard X-ray data representing the **SoLEXS** and **HEL1OS** payloads on ISRO's Aditya-L1 spacecraft.

Designed to be a **hackathon-winning solution**, this project incorporates real space physics concepts (the Neupert Effect), robust mathematical change-point detection (CUSUM), real-time machine learning inference, and a highly polished cyber observatory cockpit layout.

---

## 🌟 Hackathon-Winning Features & "X-Factors"

1. **Neupert Effect Correlation Engine**: Solar physics shows that non-thermal hard X-ray emission (HEL1OS) corresponds to particle acceleration, which peaks during the steepest rise of thermal soft X-ray emission (SoLEXS). Our engine automatically correlates these peaks in the catalogue, validating physics.
2. **CUSUM Real-time Nowcasting**: Uses the Cumulative Sum (CUSUM) statistical quality control algorithm to identify subtle onset changes in the X-ray light curve mean, alerting operators *before* a flare reaches peak classification.
3. **Engineered Precursor ML Model**: Extracts rolling statistical features (e.g. slopes, standard deviations, maximums, and spectral hardness ratios `HEL1OS / SoLEXS`) over a sliding time-series window. It applies a pre-trained **Random Forest** classifier to output the probability of a flare occurring in the next 15 minutes.
4. **Interactive Cyber-Observatory Cockpit**: Built with Vite, React, and Chart.js, featuring:
   - Live scrollable dual-axis telemetry graphs.
   - Dynamic flash alerts & synthesized audio alarms (Web Audio API) for M- and X-class events.
   - Forecast probability gauges.
   - Drag-and-drop ingestion of actual ISRO FITS level-1 files.
   - Searchable catalogue database with CSV exporting.

---

## 📁 System Architecture & Directory Structure

```
solar-flare/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI server & WebSocket manager
│   │   ├── data_pipeline.py     # FITS parser & interpolation
│   │   ├── nowcast.py           # CUSUM & peak-finding algorithms
│   │   ├── forecast.py          # Feature extraction & Random Forest ML
│   │   └── simulator.py         # Space physics telemetry simulator
│   ├── requirements.txt         # Backend Python dependencies
│   └── run.py                   # Backend entrypoint launcher
├── frontend/
│   ├── src/
│   │   ├── App.jsx              # Main Dashboard Component
│   │   ├── index.css            # Sci-Fi space cockpit custom CSS
│   │   └── main.jsx             # React DOM loader
│   ├── index.html               # Main HTML wrapper (SEO Optimized)
│   ├── package.json             # Frontend JavaScript dependencies
│   └── vite.config.js           # Vite build config
├── README.md                    # System documentation
└── walkthrough.md               # Implementation walkthrough
```

---

## 🚀 Setup & Execution Guide

### Prerequisite Checklist
- **Python**: version 3.9+
- **Node.js**: version 18+ and `npm`

### 1. Launch the Backend Server
First, navigate to the `backend` directory, install Python dependencies, and run the FastAPI server:

```bash
# Go to backend directory
cd backend

# Install dependencies
pip install -r requirements.txt

# Start the uvicorn development server
python run.py
```
The backend starts on `http://127.0.0.1:8000`. On startup, it will automatically run the simulator to pre-generate training data, extract time-series features, and train the Random Forest forecasting model.

### 2. Launch the Frontend Dashboard
Open a new terminal window, navigate to the `frontend` directory, and run the development server:

```bash
# Go to frontend directory
cd frontend

# Install node dependencies
npm install

# Launch development web server
npm run dev
```
The dashboard will open on `http://localhost:5173`.

---

## 🛠️ Verification & Demo Walkthrough

Once both servers are running:
1. **Initial Historical Load**: The UI will immediately load 500 ticks of pre-generated quiet solar background.
2. **Start the Stream**: Click the **Live Stream** button in the top right. Telemetry data from SoLEXS (cyan) and HEL1OS (orange) will begin updating in real-time.
3. **Monitor Precursor Warning**: As time approaches a scheduled flare (e.g., tick 420 for an M-Class flare):
   - The **Forecast Gauge** will begin rising from 5% up to 80%+.
   - When it exceeds the optimal threshold (around 40-50%), a **flashing border warning** and dual-beep audio alarm will trigger, showing a precursor alert ~45-60 seconds before the flare onset.
4. **Witness Nowcast Alert**: When the flare starts rising rapidly, the **Nowcast Indicator** changes to "ACTIVE" and triggers a continuous warning. If it is an M- or X-class event, confetti explodes on screen.
5. **View Physics Correlation**: Inspect the curves. The orange line (Hard X-ray) peaks *before* the cyan line (Soft X-ray), verifying the Neupert Effect.
6. **Verify the Catalogue**: When the flare decays back to background level, a completed event is appended to the table at the bottom.
7. **Ingest FITS Files**: Click **Ingest FITS**, choose any Aditya-L1 Level-1 files, and run the pipeline. The dashboard will analyze and chart the actual historical telemetry on the spot.
