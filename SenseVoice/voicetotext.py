import sounddevice as sd
import wavio
from gradio_client import Client, handle_file
import threading
import numpy as np

# ======================
# 配置
# ======================
fs = 16000       # 采样率
wav_file = "test.wav"
server_url = "http://127.0.0.1:7860/"   # sensevoice-webui 地址
api_name = "/model_inference"

# ======================
# 按回车开始录音
# ======================
input("🎤 Press enter to record")
print("⏺⏺️ Recording, press enter to stop...")

# ======================
# 录音
# ======================
recorded_frames = []
stop_recording = False

def wait_for_enter():
    global stop_recording
    input()
    stop_recording = True

thread = threading.Thread(target=wait_for_enter)
thread.start()

def callback(indata, frames, time, status):
    recorded_frames.append(indata.copy())

with sd.InputStream(samplerate=fs, channels=1, callback=callback):
    while not stop_recording:
        sd.sleep(100)

thread.join()
print("✅ Recording stopped.")

# ======================
# 保存音频
# ======================
audio_data = np.concatenate(recorded_frames, axis=0)
wavio.write(wav_file, audio_data, fs, sampwidth=2)
print(f"🎵 已保存 {wav_file}")

# ======================
# 调用 SenseVoice API
# ======================
client = Client(server_url)

result = client.predict(
    input_wav=handle_file(wav_file),
    language="en",
    api_name=api_name
)

print("🎯 识别结果:", result)
