import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import json
import os
import shutil
import pandas as pd
from typing import List, Dict, Any

from backend.app.simulator import SolarFlareSimulator
from backend.app.nowcast import NowcastEngine
from backend.app.forecast import ForecastingEngine
from backend.app.data_pipeline import DataPipeline

app = FastAPI(title="Aditya-L1 Solar Flare Forecasting Dashboard API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Engines and Pre-training
data_pipeline = DataPipeline()
nowcast_engine = NowcastEngine()
forecast_engine = ForecastingEngine()

# Train ML model on startup in background
@app.on_event("startup")
async def startup_event():
    # Run the training in a separate thread so it doesn't block startup
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, forecast_engine.train_model)

# Active connections for live websocket stream
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: Dict[str, Any]):
        for connection in self.active_connections:
            try:
                await connection.send_text(json.dumps(message))
            except Exception:
                # Handle broken connections silently
                pass

manager = ConnectionManager()

# Global simulator state for streaming
class StreamState:
    def __init__(self):
        self.simulator = SolarFlareSimulator()
        self.is_running = False
        self.speed = 1.0  # delay in seconds between ticks
        self.loop_task = None
        self.historical_ticks = []
        
        # Populate initial pre-history so charts are populated immediately
        print("Pre-generating solar background history...")
        for _ in range(500):
            tick = self.simulator.get_next_tick()
            self.historical_ticks.append(tick)
            # Pre-populate nowcast engine to establish background
            nowcast_engine.process_point(tick)
            # Pre-populate forecast engine history buffer
            forecast_engine.predict(tick)

stream_state = StreamState()

async def simulator_loop():
    """Background simulator loop that streams points to all connected WebSockets"""
    try:
        while stream_state.is_running:
            tick_data = stream_state.simulator.get_next_tick()
            
            # 1. Run Nowcasting
            completed_flare, nowcast_alert, current_class = nowcast_engine.process_point(tick_data)
            
            # 2. Run Forecasting
            prob, forecast_warning = forecast_engine.predict(tick_data)
            
            # Add to memory
            stream_state.historical_ticks.append(tick_data)
            if len(stream_state.historical_ticks) > 1000:
                stream_state.historical_ticks.pop(0)
                
            # Compile packet
            packet = {
                "type": "telemetry",
                "data": {
                    "time": tick_data["time"],
                    "tick": tick_data["tick"],
                    "solexs": tick_data["solexs"],
                    "hel1os": tick_data["hel1os"],
                    "hardness_ratio": tick_data["hardness_ratio"],
                    "forecast_prob": prob,
                    "forecast_warning": forecast_warning,
                    "nowcast_active": nowcast_engine.active_flare,
                    "nowcast_class": current_class,
                }
            }
            await manager.broadcast(packet)
            
            # If a flare was completed, broadcast the catalog update
            if completed_flare:
                await manager.broadcast({
                    "type": "new_flare",
                    "data": completed_flare
                })
                
            await asyncio.sleep(stream_state.speed)
    except asyncio.CancelledError:
        pass
    except Exception as e:
        print(f"Error in simulator loop: {e}")
        stream_state.is_running = False

def sanitize_payload(obj):
    import math
    import numpy as np
    if isinstance(obj, dict):
        return {k: sanitize_payload(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [sanitize_payload(x) for x in obj]
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    elif isinstance(obj, (np.integer, int)):
        return int(obj)
    elif isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return val
    elif isinstance(obj, str):
        return obj
    return obj

# --- REST ENDPOINTS ---

@app.get("/api/status")
def get_status():
    return sanitize_payload({
        "model_trained": forecast_engine.is_trained,
        "metrics": forecast_engine.metrics,
        "simulator_running": stream_state.is_running,
        "simulator_speed": stream_state.speed,
    })

@app.get("/api/catalogue")
def get_catalogue():
    return sanitize_payload(nowcast_engine.catalogue)

@app.get("/api/history")
def get_history(limit: int = 500):
    # Return last 'limit' ticks from historical memory
    ticks = stream_state.historical_ticks[-limit:]
    processed_ticks = []
    
    # Process history through forecast/nowcast state to align keys
    # Create temporary engines to avoid altering running global engine state
    temp_nowcast = NowcastEngine()
    temp_forecast = ForecastingEngine()
    temp_forecast.model = forecast_engine.model
    temp_forecast.is_trained = forecast_engine.is_trained
    
    # Fast-forward temp states
    for pt in ticks:
        comp, alert, current_class = temp_nowcast.process_point(pt)
        prob, warning = temp_forecast.predict(pt)
        processed_ticks.append({
            "time": pt["time"],
            "tick": pt["tick"],
            "solexs": pt["solexs"],
            "hel1os": pt["hel1os"],
            "hardness_ratio": pt["hardness_ratio"],
            "forecast_prob": prob,
            "forecast_warning": warning,
            "nowcast_active": temp_nowcast.active_flare,
            "nowcast_class": current_class
        })
        
    return sanitize_payload(processed_ticks)

@app.post("/api/simulator/control")
async def control_simulator(action: str, speed: float = 1.0):
    if action == "start":
        if not stream_state.is_running:
            stream_state.is_running = True
            stream_state.speed = speed
            stream_state.loop_task = asyncio.create_task(simulator_loop())
    elif action == "stop":
        stream_state.is_running = False
        if stream_state.loop_task:
            stream_state.loop_task.cancel()
            stream_state.loop_task = None
    elif action == "speed":
        stream_state.speed = speed
        # Restart loop if running to pick up speed
        if stream_state.is_running:
            if stream_state.loop_task:
                stream_state.loop_task.cancel()
            stream_state.loop_task = asyncio.create_task(simulator_loop())
    elif action == "reset":
        stream_state.is_running = False
        if stream_state.loop_task:
            stream_state.loop_task.cancel()
            stream_state.loop_task = None
        stream_state.simulator.reset()
        nowcast_engine.catalogue = []
        stream_state.historical_ticks = []
        # Re-pre-populate
        for _ in range(500):
            tick = stream_state.simulator.get_next_tick()
            stream_state.historical_ticks.append(tick)
            nowcast_engine.process_point(tick)
            forecast_engine.predict(tick)
            
    return {
        "status": "success",
        "simulator_running": stream_state.is_running,
        "simulator_speed": stream_state.speed
    }

@app.post("/api/upload-fits")
async def upload_fits(
    solexs_file: UploadFile = File(...),
    hel1os_file: UploadFile = File(...)
):
    """
    Accepts uploaded SoLEXS and HEL1OS level-1 FITS files,
    aligns them, performs batch nowcasting, and returns results.
    """
    # Create temp directory inside workspace
    temp_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "temp")
    os.makedirs(temp_dir, exist_ok=True)
    
    solexs_path = os.path.join(temp_dir, solexs_file.filename)
    hel1os_path = os.path.join(temp_dir, hel1os_file.filename)
    
    try:
        # Save files
        with open(solexs_path, "wb") as buffer:
            shutil.copyfileobj(solexs_file.file, buffer)
        with open(hel1os_path, "wb") as buffer:
            shutil.copyfileobj(hel1os_file.file, buffer)
            
        # Parse and merge
        solexs_df = data_pipeline.load_solexs_fits(solexs_path)
        hel1os_df = data_pipeline.load_hel1os_fits(hel1os_path)
        merged_df = data_pipeline.align_and_merge(solexs_df, hel1os_df)
        
        # Run batch nowcasting
        batch_catalogue = nowcast_engine.process_batch(merged_df)
        
        # Format the time-series points to return (max 2000 points to avoid memory lag)
        if len(merged_df) > 2000:
            # Downsample to avoid choking the frontend
            step = len(merged_df) // 2000
            display_df = merged_df.iloc[::step]
        else:
            display_df = merged_df
            
        time_series_data = []
        
        # Temporary forecast engine for features
        temp_forecast = ForecastingEngine()
        temp_forecast.model = forecast_engine.model
        temp_forecast.is_trained = forecast_engine.is_trained
        
        hist = []
        for _, row in display_df.iterrows():
            pt = {
                "solexs": float(row["SOFT_XRAY"]),
                "hel1os": float(row["HARD_XRAY"]),
                "hardness_ratio": float(row["HARDNESS_RATIO"])
            }
            hist.append(pt)
            prob, warning = temp_forecast.predict(pt)
            
            time_series_data.append({
                "time": float(row["TIME"]),
                "solexs": float(row["SOFT_XRAY"]),
                "hel1os": float(row["HARD_XRAY"]),
                "hardness_ratio": float(row["HARDNESS_RATIO"]),
                "forecast_prob": float(prob),
                "forecast_warning": bool(warning)
            })
            
        response_payload = {
            "status": "success",
            "points_count": len(merged_df),
            "flares_detected_count": len(batch_catalogue),
            "catalogue": batch_catalogue,
            "time_series": time_series_data
        }
        
        return sanitize_payload(response_payload)
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        # Cleanup uploaded files
        if os.path.exists(solexs_path):
            os.remove(solexs_path)
        if os.path.exists(hel1os_path):
            os.remove(hel1os_path)

# --- WEBSOCKET ENDPOINT ---

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            # Maintain connection, read incoming messages if any
            data = await websocket.receive_text()
            # If frontend sends specific control instructions via ws
            msg = json.loads(data)
            if msg.get("action") == "ping":
                await websocket.send_text(json.dumps({"type": "pong"}))
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)
