import numpy as np
import pandas as pd
import os
try:
    from astropy.io import fits
except ImportError:
    fits = None

class DataPipeline:
    """
    Handles reading and preprocessing of SoLEXS (Soft X-ray) and HEL1OS (Hard X-ray)
    Level-1 data from Aditya-L1.
    """
    def __init__(self):
        pass

    def load_solexs_fits(self, file_path: str) -> pd.DataFrame:
        """
        Loads SoLEXS Level-1 FITS file.
        Typically contains columns: TIME, COUNTS/RATE in energy bands (e.g., 1-22 keV).
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"SoLEXS file not found: {file_path}")
        
        if fits is None:
            raise ImportError("astropy is required to read FITS files. Run 'pip install astropy'")

        with fits.open(file_path) as hdul:
            # Typically data is in the first extension
            data = hdul[1].data
            df = pd.DataFrame(np.array(data))
            
            # Normalize column names to uppercase
            df.columns = [col.upper() for col in df.columns]
            
            # Ensure TIME is present and rename light curve columns
            if 'TIME' not in df.columns:
                # If time column is named differently, look for common patterns
                time_cols = [c for c in df.columns if 'TIME' in c]
                if time_cols:
                    df.rename(columns={time_cols[0]: 'TIME'}, inplace=True)
                else:
                    df['TIME'] = np.arange(len(df))

            # Identify count/flux columns (typically 'RATE' or 'COUNTS')
            rate_cols = [c for c in df.columns if 'RATE' in c or 'COUNT' in c or 'FLUX' in c]
            if rate_cols:
                # Create a unified 'SOFT_XRAY' column representing total soft X-ray flux
                df['SOFT_XRAY'] = df[rate_cols].sum(axis=1)
            else:
                # Fallback if no standard rate column is found
                non_time_cols = [c for c in df.columns if c != 'TIME']
                df['SOFT_XRAY'] = df[non_time_cols].sum(axis=1)
                
            return df[['TIME', 'SOFT_XRAY']].copy()

    def load_hel1os_fits(self, file_path: str) -> pd.DataFrame:
        """
        Loads HEL1OS Level-1 FITS file.
        Typically contains columns: TIME, RATE in energy bands (e.g., 10-20 keV, 20-40 keV, 40-150 keV).
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"HEL1OS file not found: {file_path}")
        
        if fits is None:
            raise ImportError("astropy is required to read FITS files. Run 'pip install astropy'")

        with fits.open(file_path) as hdul:
            data = hdul[1].data
            df = pd.DataFrame(np.array(data))
            df.columns = [col.upper() for col in df.columns]
            
            if 'TIME' not in df.columns:
                time_cols = [c for c in df.columns if 'TIME' in c]
                if time_cols:
                    df.rename(columns={time_cols[0]: 'TIME'}, inplace=True)
                else:
                    df['TIME'] = np.arange(len(df))

            # Look for HEL1OS specific bands or standard rate/count columns
            rate_cols = [c for c in df.columns if 'RATE' in c or 'COUNT' in c or 'FLUX' in c]
            if rate_cols:
                # Create a unified 'HARD_XRAY' column
                df['HARD_XRAY'] = df[rate_cols].sum(axis=1)
            else:
                non_time_cols = [c for c in df.columns if c != 'TIME']
                df['HARD_XRAY'] = df[non_time_cols].sum(axis=1)
                
            return df[['TIME', 'HARD_XRAY']].copy()

    def align_and_merge(self, solexs_df: pd.DataFrame, hel1os_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aligns SoLEXS (soft) and HEL1OS (hard) light curves temporally using linear interpolation.
        Outputs a merged dataframe with columns: TIME, SOFT_XRAY, HARD_XRAY, HARDNESS_RATIO.
        """
        # Determine common time range
        t_start = max(solexs_df['TIME'].min(), hel1os_df['TIME'].min())
        t_end = min(solexs_df['TIME'].max(), hel1os_df['TIME'].max())
        
        if t_start >= t_end:
            raise ValueError("Time ranges of SoLEXS and HEL1OS data do not overlap.")
            
        # Resample to 1-second interval or the median resolution of the two
        median_res = min(np.median(np.diff(solexs_df['TIME'])), np.median(np.diff(hel1os_df['TIME'])))
        if np.isnan(median_res) or median_res <= 0:
            median_res = 1.0  # default 1 second resolution
            
        common_time = np.arange(t_start, t_end, median_res)
        
        # Interpolate Soft X-ray
        soft_interp = np.interp(common_time, solexs_df['TIME'], solexs_df['SOFT_XRAY'])
        
        # Interpolate Hard X-ray
        hard_interp = np.interp(common_time, hel1os_df['TIME'], hel1os_df['HARD_XRAY'])
        
        merged_df = pd.DataFrame({
            'TIME': common_time,
            'SOFT_XRAY': soft_interp,
            'HARD_XRAY': hard_interp
        })
        
        # Calculate Hardness Ratio (Hard X-ray / Soft X-ray) with epsilon to avoid division by zero
        eps = 1e-5
        merged_df['HARDNESS_RATIO'] = merged_df['HARD_XRAY'] / (merged_df['SOFT_XRAY'] + eps)
        
        return merged_df
