import numpy as np
import time
import pandas as pd

class SolarFlareSimulator:
    """
    Simulates high-fidelity real-time Aditya-L1 SoLEXS (Soft X-ray) and
    HEL1OS (Hard X-ray) data. Models the physical Neupert Effect,
    precursor fluctuations, background solar noise, and flare classes.
    """
    def __init__(self, sample_rate_sec=1.0):
        self.sample_rate = sample_rate_sec
        self.reset()
        
    def reset(self):
        self.tick_count = 0
        self.current_time = time.time()
        
        # Base backgrounds (physical flux estimates in units e.g. counts/sec)
        self.solexs_bg = 100.0
        self.hel1os_bg = 10.0
        
        # Flare schedule: lists of (trigger_tick, duration_ticks, class_type)
        # B-class: small, C-class: moderate, M-class: strong, X-class: extreme
        # We will schedule flares every 600 ticks (approx 10 minutes) for demo purposes
        self.scheduled_flares = [
            {"trigger": 120, "duration": 150, "class": "C", "amp": 450.0},
            {"trigger": 420, "duration": 250, "class": "M", "amp": 2800.0},
            {"trigger": 900, "duration": 180, "class": "B", "amp": 80.0},
            {"trigger": 1300, "duration": 400, "class": "X", "amp": 15000.0}
        ]
        
    def get_next_tick(self):
        """
        Generates the next time step's data point.
        Returns:
            dict containing:
                time: UNIX timestamp
                tick: counter
                solexs: Soft X-ray counts/sec
                hel1os: Hard X-ray counts/sec
                hardness_ratio: hard/soft flux ratio
                active_flare: bool
                active_flare_class: str
                ground_truth_probability: float (forecasting target indicator)
        """
        self.tick_count += 1
        self.current_time += self.sample_rate
        t = self.tick_count
        
        # Start with solar background noise (Gaussian + random walk)
        solexs_noise = np.random.normal(0, 3.0) + 2.0 * np.sin(t / 20.0)
        hel1os_noise = np.random.normal(0, 0.8) + 0.3 * np.sin(t / 15.0)
        
        solexs_flux = self.solexs_bg + solexs_noise
        hel1os_flux = self.hel1os_bg + hel1os_noise
        
        active_flare = False
        flare_class = "None"
        forecast_prob = 0.05  # Base quiet sun probability
        
        # Calculate active flare influence
        for flare in self.scheduled_flares:
            trigger = flare["trigger"]
            dur = flare["duration"]
            amp = flare["amp"]
            f_class = flare["class"]
            
            # 1. Forecasting Phase (Precursors)
            # 120 ticks before the flare, precursor signs start appearing
            if trigger - 100 <= t < trigger:
                precursor_progress = (t - (trigger - 100)) / 100.0
                
                # Precursor probability ramp-up
                forecast_prob = 0.05 + 0.85 * (precursor_progress ** 2)
                
                # Small micro-flaring pre-heating bump in Soft X-ray
                if trigger - 30 <= t < trigger - 15:
                    bump_progress = (t - (trigger - 30)) / 15.0
                    bump_amp = amp * 0.03
                    solexs_flux += bump_amp * np.sin(bump_progress * np.pi)
                    
                # High-frequency fluctuations in Hard X-ray (electron heating)
                if trigger - 20 <= t < trigger:
                    hel1os_flux += np.random.normal(0, 2.0) + (amp * 0.005)
            
            # 2. Active Flare Phase
            elif trigger <= t < trigger + dur:
                active_flare = True
                flare_class = f_class
                forecast_prob = 0.99
                
                progress = t - trigger
                
                # Let's model the peak times based on solar physics
                # Soft X-rays have a gradual rise and fall.
                # Hard X-rays peak early (impulsive phase) during the steepest rise of soft X-rays.
                # Neupert effect: H(t) ~ dS/dt, or S(t) ~ integral(H)
                
                # We define the Hard X-ray impulsive burst shape:
                # Typically peaks at 20% of the flare duration.
                hard_peak_tick = dur * 0.20
                sigma_hard = dur * 0.08
                
                # Hard X-ray impulse: Gaussian profile
                hard_contrib = amp * 0.15 * np.exp(-((progress - hard_peak_tick) ** 2) / (2 * (sigma_hard ** 2)))
                hel1os_flux += hard_contrib
                
                # Soft X-ray gradual thermal profile:
                # Built from the integral of the hard X-ray + additional thermal heating.
                # Standard shape: fast rise, slow exponential decay.
                soft_peak_tick = dur * 0.35  # peaks after hard X-rays (Neupert Effect!)
                
                if progress < soft_peak_tick:
                    # Rising phase: quadratic-like transition
                    rise_frac = progress / soft_peak_tick
                    solexs_flux += amp * (1.2 * (rise_frac ** 2) - 0.2 * (rise_frac ** 3))
                else:
                    # Decaying phase: exponential decay
                    decay_progress = progress - soft_peak_tick
                    decay_tau = dur * 0.35
                    solexs_flux += amp * np.exp(-decay_progress / decay_tau)
            
            # 3. Post-flare decay phase forecasting probability normalization
            elif trigger + dur <= t < trigger + dur + 100:
                post_progress = (t - (trigger + dur)) / 100.0
                forecast_prob = 0.99 - 0.94 * post_progress
                
        # Ensure values don't go negative
        solexs_flux = max(10.0, solexs_flux)
        hel1os_flux = max(1.0, hel1os_flux)
        
        # Hardness Ratio
        hr = hel1os_flux / solexs_flux
        
        return {
            "time": self.current_time,
            "tick": self.tick_count,
            "solexs": round(solexs_flux, 2),
            "hel1os": round(hel1os_flux, 2),
            "hardness_ratio": round(hr, 4),
            "active_flare": active_flare,
            "active_flare_class": flare_class,
            "ground_truth_probability": round(forecast_prob, 3)
        }

    def generate_batch(self, size=2000):
        """
        Generates a batch of ticks for training / offline analysis.
        """
        self.reset()
        records = []
        for _ in range(size):
            records.append(self.get_next_tick())
        return pd.DataFrame(records)
