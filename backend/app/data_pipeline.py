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
        Typically contains columns: TIME, COUNTS/RATE in extension BINTABLE named 'RATE'.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"SoLEXS file not found: {file_path}")
        
        if fits is None:
            raise ImportError("astropy is required to read FITS files. Run 'pip install astropy'")

        with fits.open(file_path) as hdul:
            # Find the first table extension, typically named 'RATE'
            ext_idx = 1
            for idx in range(len(hdul)):
                if hdul[idx].data is not None:
                    ext_idx = idx
                    if hdul[idx].name.upper() == 'RATE':
                        break
            
            data = hdul[ext_idx].data
            
            # Recreate DataFrame by casting columns to native types to prevent big-endian/endianness TypeErrors in pandas/numpy
            df = pd.DataFrame()
            for name in data.columns.names:
                col_data = np.array(data[name])
                if col_data.dtype.kind in ['f', 'i', 'u']:
                    df[name.upper()] = col_data.astype(np.float64)
                else:
                    df[name.upper()] = col_data.astype(str)
            
            # Ensure TIME is present
            if 'TIME' not in df.columns:
                time_cols = [c for c in df.columns if 'TIME' in c]
                if time_cols:
                    df.rename(columns={time_cols[0]: 'TIME'}, inplace=True)
                else:
                    df['TIME'] = np.arange(len(df))

            # Identify count/flux columns (typically 'RATE' or 'COUNTS')
            rate_cols = [c for c in df.columns if 'RATE' in c or 'COUNT' in c or 'FLUX' in c]
            if rate_cols:
                # Sum columns if multiple exist, making sure to ignore NaNs inside sum
                df['SOFT_XRAY'] = df[rate_cols].sum(axis=1, min_count=1)
            else:
                non_time_cols = [c for c in df.columns if c != 'TIME']
                df['SOFT_XRAY'] = df[non_time_cols].sum(axis=1, min_count=1)
            
            # Production-grade cleaning: Forward-fill and backward-fill any data dropouts/NaNs
            df['SOFT_XRAY'] = df['SOFT_XRAY'].ffill().bfill().fillna(100.0)
            df['TIME'] = df['TIME'].ffill().bfill()
                
            return df[['TIME', 'SOFT_XRAY']].copy()

    def load_hel1os_fits(self, file_path: str) -> pd.DataFrame:
        """
        Loads HEL1OS Level-1 FITS file.
        Typically contains multiple bands in separate extensions.
        Uses the broad band extension (e.g. 1.80KEV_TO_90.00KEV) and parses the 'ISOT' time column.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"HEL1OS file not found: {file_path}")
        
        if fits is None:
            raise ImportError("astropy is required to read FITS files. Run 'pip install astropy'")

        with fits.open(file_path) as hdul:
            # Find the best extension: look for broad band table
            ext_idx = 1
            for idx in range(len(hdul) - 1, 0, -1):
                if hdul[idx].data is not None:
                    cols = [c.upper() for c in hdul[idx].columns.names]
                    if 'CTR' in cols or 'RATE' in cols or 'COUNT' in cols:
                        ext_idx = idx
                        # Prioritize total broad band
                        if '1.80KEV' in hdul[idx].name.upper() or 'TOTAL' in hdul[idx].name.upper():
                            break
            
            data = hdul[ext_idx].data
            
            # Recreate DataFrame by casting columns to native types
            df = pd.DataFrame()
            for name in data.columns.names:
                col_data = np.array(data[name])
                if col_data.dtype.kind in ['f', 'i', 'u']:
                    df[name.upper()] = col_data.astype(np.float64)
                else:
                    df[name.upper()] = col_data.astype(str)
            
            # Standardize Time column from ISOT strings (or MJD fallback)
            if 'ISOT' in df.columns:
                try:
                    df['TIME'] = pd.to_datetime(df['ISOT']).astype(np.int64) // 10**9
                except Exception:
                    # Fallback to MJD conversion
                    if 'MJD' in df.columns:
                        df['TIME'] = (df['MJD'] - 40587.0) * 86400.0
                    else:
                        df['TIME'] = np.arange(len(df))
            elif 'MJD' in df.columns:
                df['TIME'] = (df['MJD'] - 40587.0) * 86400.0
            elif 'TIME' not in df.columns:
                time_cols = [c for c in df.columns if 'TIME' in c]
                if time_cols:
                    df.rename(columns={time_cols[0]: 'TIME'}, inplace=True)
                else:
                    df['TIME'] = np.arange(len(df))

            # Identify count/flux columns: check for 'CTR', 'RATE', 'COUNTS', 'FLUX'
            rate_cols = [c for c in df.columns if c in ['CTR', 'RATE', 'COUNTS', 'FLUX'] or 'RATE' in c or 'COUNT' in c or 'FLUX' in c]
            if rate_cols:
                df['HARD_XRAY'] = df[rate_cols].sum(axis=1, min_count=1)
            else:
                non_time_cols = [c for c in df.columns if c not in ['TIME', 'ISOT', 'MJD', 'STAT_ERR']]
                df['HARD_XRAY'] = df[non_time_cols].sum(axis=1, min_count=1)
            
            # Fill NaN gaps
            df['HARD_XRAY'] = df['HARD_XRAY'].ffill().bfill().fillna(10.0)
            df['TIME'] = df['TIME'].ffill().bfill()
                
            return df[['TIME', 'HARD_XRAY']].copy()

    def align_and_merge(self, solexs_df: pd.DataFrame, hel1os_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aligns SoLEXS (soft) and HEL1OS (hard) light curves temporally using linear interpolation.
        Outputs a merged dataframe with columns: TIME, SOFT_XRAY, HARD_XRAY, HARDNESS_RATIO.
        """
        # Determine common time range
        t_start = max(solexs_df['TIME'].min(), hel1os_df['TIME'].min())
        t_end = min(solexs_df['TIME'].max(), hel1os_df['TIME'].max())
        
        # Add safety overlap verification
        if t_start >= t_end:
            raise ValueError(
                f"Time ranges of SoLEXS and HEL1OS data do not overlap. "
                f"SoLEXS range: {pd.to_datetime(solexs_df['TIME'].min(), unit='s')} to {pd.to_datetime(solexs_df['TIME'].max(), unit='s')}. "
                f"HEL1OS range: {pd.to_datetime(hel1os_df['TIME'].min(), unit='s')} to {pd.to_datetime(hel1os_df['TIME'].max(), unit='s')}."
            )
            
        # Resample to 1-second interval (standard temporal resolution for both instruments)
        common_time = np.arange(t_start, t_end, 1.0)
        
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

