#!/usr/bin/env python
# coding: utf-8

# In[1]:


import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, iirnotch, welch
#from data_visualisation import apply_notch, apply_bandpass,median_frequency


# In[3]:


file_path = "recording_data_rec002.h5"   

with h5py.File(file_path, "r") as f:

    glove_data = f["GloveLeft/Unity.LeftHand/data"][:]
    glove_time = f["GloveLeft/Unity.LeftHand/timestamps"][:]

    emg_data = f["Myolink/Wireless_EMG/data_dev1"][:]
    emg_time = f["Myolink/Wireless_EMG/timestamps_dev1"][:]

glove_time = glove_time - glove_time[0]
emg_time = emg_time - emg_time[0]    


# In[18]:


dt_emg = np.diff(emg_time)
fs = 1 / np.median(dt_emg)


# In[ ]:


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

def apply_lowpass(data, fs, cutoff=10.0, order=4):
    nyq = fs / 2
    if cutoff >= nyq:
        raise ValueError(
            f"cutoff={cutoff} Hz is invalid because Nyquist is {nyq:.2f} Hz. "
            "Reduce cutoff or check fs."
        )
    b, a = butter(order, cutoff / nyq, btype="low")
    return filtfilt(b, a, data, axis=0)

def rms(signal, fs):
    window_size = int(fs * 0.35) 
    return np.sqrt(np.convolve(signal**2,np.ones(window_size)/window_size,mode='same'))


def emg_filtering(emg_data,fs=fs):
    emg_notched = apply_notch(emg_data, fs, f0=50.0, Q=30.0)

    emg_band = apply_bandpass(emg_notched, fs, lowcut=10.0, highcut=350.0, order=6) #lowcut à 10 maybe

    #emg_rect = np.abs(emg_band) remplacer par rms
    emg_rms = np.zeros_like(emg_band)

    for ch in range(emg_band.shape[1]):
        emg_rms[:, ch] = rms(emg_band[:, ch], fs)

    emg_env = apply_lowpass(emg_rms, fs, cutoff=3.0, order=6)

    return emg_env