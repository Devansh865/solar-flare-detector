import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

class NowcastEngine:
    """
    Algorithmic Nowcasting Engine. Detects solar flares in real-time
    using CUSUM (Cumulative Sum) and derivative-based thresholding on
    soft and hard X-ray light curves, and classifies them.
    """
    def __init__(self):
        # Parameters for Soft X-ray (SoLEXS) detector
        self.solexs_bg_mean = 100.0
        self.solexs_bg_std = 3.0
        self.solexs_cusum = 0.0
        self.solexs_cusum_threshold = 40.0
        self.solexs_cusum_k = 5.0 # drift parameter
        
        # Parameters for Hard X-ray (HEL1OS) detector
        self.hel1os_bg_mean = 10.0
        self.hel1os_bg_std = 1.0
        self.hel1os_threshold_sigma = 5.0
        
        # Active flare tracking state
        self.active_flare = False
        self.flare_start_time = None
        self.flare_start_tick = None
        self.flare_peak_solexs = 0.0
        self.flare_peak_solexs_time = None
        self.flare_peak_hel1os = 0.0
        self.flare_peak_hel1os_time = None
        self.flare_class = "None"
        
        # Historical flare catalogue
        self.catalogue: List[Dict] = []
        self.flare_counter = 0

    def classify_flare(self, peak_flux: float) -> str:
        """
        Classifies flares based on equivalent peak count rate.
        Matches simulated amplitudes:
        B: Peak < 150
        C: 150 <= Peak < 1000
        M: 1000 <= Peak < 5000
        X: Peak >= 5000
        """
        if peak_flux < 150.0:
            return "B"
        elif peak_flux < 1000.0:
            return "C"
        elif peak_flux < 5000.0:
            return "M"
        else:
            return "X"

    def process_point(self, tick_data: Dict) -> Tuple[Optional[Dict], bool, str]:
        """
        Processes a single real-time data point from Aditya-L1.
        Returns:
            Tuple[completed_flare_record, nowcast_triggered, active_flare_class]
        """
        t = tick_data["time"]
        tick = tick_data["tick"]
        s_flux = tick_data["solexs"]
        h_flux = tick_data["hel1os"]
        
        trigger_alert = False
        completed_flare = None
        
        # 1. Soft X-ray (SoLEXS) CUSUM detection
        # Update running background mean if not in an active flare (adaptation)
        if not self.active_flare:
            # Slow adaptation to solar baseline
            self.solexs_bg_mean = 0.99 * self.solexs_bg_mean + 0.01 * s_flux
            self.hel1os_bg_mean = 0.99 * self.hel1os_bg_mean + 0.01 * h_flux
            
            # CUSUM accumulation
            deviation = s_flux - self.solexs_bg_mean - self.solexs_cusum_k
            self.solexs_cusum = max(0.0, self.solexs_cusum + deviation)
            
            # Check for flare onset trigger
            if self.solexs_cusum > self.solexs_cusum_threshold:
                self.active_flare = True
                self.flare_start_time = t
                self.flare_start_tick = tick
                self.flare_peak_solexs = s_flux
                self.flare_peak_solexs_time = t
                self.flare_peak_hel1os = h_flux
                self.flare_peak_hel1os_time = t
                self.flare_class = self.classify_flare(s_flux)
                trigger_alert = True
        else:
            # We are in an active flare
            # Reset CUSUM during flare
            self.solexs_cusum = 0.0
            
            # Track peak values
            if s_flux > self.flare_peak_solexs:
                self.flare_peak_solexs = s_flux
                self.flare_peak_solexs_time = t
                self.flare_class = self.classify_flare(s_flux)
                
            if h_flux > self.flare_peak_hel1os:
                self.flare_peak_hel1os = h_flux
                self.flare_peak_hel1os_time = t
                
            # Check for flare decay / end condition
            # End condition: soft X-ray drops below background + 10% of (peak - background)
            decay_threshold = self.solexs_bg_mean + 0.15 * (self.flare_peak_solexs - self.solexs_bg_mean)
            
            # Safety timeout (max flare duration 500 ticks)
            timeout = (tick - self.flare_start_tick) > 500
            
            if s_flux < decay_threshold or timeout:
                self.flare_counter += 1
                flare_id = f"FLARE_{time_str(self.flare_start_time)}_{self.flare_counter:03d}"
                
                # Neupert correlation calculation: Hard X-ray peak should precede Soft X-ray peak
                neupert_corr = False
                if self.flare_peak_hel1os_time is not None and self.flare_peak_solexs_time is not None:
                    # Hard X-ray peak happens before or at soft X-ray peak
                    neupert_corr = self.flare_peak_hel1os_time <= self.flare_peak_solexs_time
                
                completed_flare = {
                    "flare_id": flare_id,
                    "start_time": self.flare_start_time,
                    "peak_time_soft": self.flare_peak_solexs_time,
                    "peak_time_hard": self.flare_peak_hel1os_time,
                    "end_time": t,
                    "duration_seconds": int(t - self.flare_start_time),
                    "class": self.flare_class,
                    "peak_flux_soft": round(self.flare_peak_solexs, 2),
                    "peak_flux_hard": round(self.flare_peak_hel1os, 2),
                    "neupert_correlated": neupert_corr
                }
                
                self.catalogue.append(completed_flare)
                
                # Reset tracking states
                self.active_flare = False
                self.flare_start_time = None
                self.flare_start_tick = None
                self.flare_peak_solexs = 0.0
                self.flare_peak_solexs_time = None
                self.flare_peak_hel1os = 0.0
                self.flare_peak_hel1os_time = None
                self.flare_class = "None"
                
        return completed_flare, trigger_alert, self.flare_class

    def process_batch(self, df: pd.DataFrame) -> List[Dict]:
        """
        Processes a full dataframe in batch mode to generate the Master Catalogue.
        """
        # Save current state, reset, process batch, restore state
        saved_state = (
            self.active_flare, self.flare_start_time, self.flare_start_tick,
            self.flare_peak_solexs, self.flare_peak_solexs_time,
            self.flare_peak_hel1os, self.flare_peak_hel1os_time,
            self.flare_class, self.solexs_bg_mean, self.hel1os_bg_mean
        )
        
        self.active_flare = False
        self.catalogue = []
        self.flare_counter = 0
        self.solexs_bg_mean = df['SOFT_XRAY'].iloc[0] if 'SOFT_XRAY' in df.columns else 100.0
        self.hel1os_bg_mean = df['HARD_XRAY'].iloc[0] if 'HARD_XRAY' in df.columns else 10.0
        
        for _, row in df.iterrows():
            tick_data = {
                "time": row["TIME"],
                "tick": int(row.name), # row index as tick
                "solexs": row["SOFT_XRAY"] if "SOFT_XRAY" in df.columns else row["SOFT"],
                "hel1os": row["HARD_XRAY"] if "HARD_XRAY" in df.columns else row["HARD"]
            }
            self.process_point(tick_data)
            
        catalog_out = list(self.catalogue)
        
        # Restore state
        (
            self.active_flare, self.flare_start_time, self.flare_start_tick,
            self.flare_peak_solexs, self.flare_peak_solexs_time,
            self.flare_peak_hel1os, self.flare_peak_hel1os_time,
            self.flare_class, self.solexs_bg_mean, self.hel1os_bg_mean
        ) = saved_state
        
        return catalog_out

def time_str(timestamp: float) -> str:
    """Converts a UNIX timestamp to custom string format YYYYMMDD_HHMMSS"""
    import datetime
    dt = datetime.datetime.fromtimestamp(timestamp)
    return dt.strftime("%Y%m%d_%H%M%S")
