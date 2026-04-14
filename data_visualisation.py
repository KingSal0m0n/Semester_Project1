import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, welch

file_path = "recording_data_rec002.h5"   

with h5py.File(file_path, "r") as f:

    glove_data = f["GloveLeft/Unity.LeftHand/data"][:]
    glove_time = f["GloveLeft/Unity.LeftHand/timestamps"][:]

    emg_data = f["Myolink/Wireless_EMG/data_dev1"][:]
    emg_time = f["Myolink/Wireless_EMG/timestamps_dev1"][:]

#================================================
#     Filters
#================================================

def apply_notch(data, fs, f0=50.0, Q=30.0):
    b, a = iirnotch(w0=f0, Q=Q, fs=fs)
    return filtfilt(b, a, data, axis=0)

def apply_bandpass(data, fs, lowcut=15.0, highcut=500.0, order=4):
    nyq = fs / 2
    if highcut >= nyq:
        raise ValueError(
            f"highcut={highcut} Hz is invalid because Nyquist is {nyq:.2f} Hz. "
            "Reduce highcut or check fs."
        )
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    return filtfilt(b, a, data, axis=0)

# # notch 50 Hz
# emg_notched = apply_notch(emg_data[:20000,:], fs, f0=50.0, Q=30.0)
# #ici j'ai fait [:20000,:] pour que ce soit digeste

# # optional: notches sur harmoniques si besoin
# # for f0 in [100.0, 150.0]:
# #     emg_notched = apply_notch(emg_notched, fs, f0=f0, Q=30.0)

# # bandpass 15-500 Hz
# emg_filt = apply_bandpass(emg_notched, fs, lowcut=15.0, highcut=400.0, order=4)

#=================================================
#        Median Frequency
#=================================================

def median_frequency(signal_1d, fs, nperseg=1024): #voir si je devrais pas changé nperseg
    freqs, psd = welch(signal_1d, fs=fs, nperseg=min(nperseg, len(signal_1d)))
    cumulative_power = np.cumsum(psd)
    half_power = cumulative_power[-1] / 2
    idx = np.searchsorted(cumulative_power, half_power)
    return freqs[idx], freqs, psd


#===============================================
#   Plot for one channel : raw vs filtered
#===============================================





