import noisereduce as nr
import numpy as np

def reduce_noise(audio_data, sr):
    return nr.reduce_noise(y=audio_data, sr=sr)