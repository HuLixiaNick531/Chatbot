import sounddevice as sd
import wavio
from gradio_client import Client, handle_file
import threading
import numpy as np
from gpt4all import GPT4All
import subprocess
import os

# ======================
# 配置
# ======================
fs = 16000
wav_file = "test.wav"
server_url = "http://127.0.0.1:7860/"
api_name = "/model_inference"
llm_model_path = "Meta-Llama-3-8B-Instruct.Q4_0.gguf"

# ChatTTS conda 环境的 python 路径
chattts_python = "/opt/anaconda3/envs/chattts/bin/python"
chattts_script = "examples/cmd/run.py"
chattts_root = "/Users/fox/Documents/sg/EE5112/Voice_Chatbot/ChatTTS"
tts_output_file = os.path.join(chattts_root, "output_audio_0.mp3")  # ChatTTS 默认输出文件

# ======================
# 录音
# ======================
input("🎤 Press enter to record")
print("⏺ Recording, press enter to stop...")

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

audio_data = np.concatenate(recorded_frames, axis=0)
wavio.write(wav_file, audio_data, fs, sampwidth=2)
print(f"🎵 Saved {wav_file}")

# ======================
# SenseVoice ASR
# ======================
client = Client(server_url)
asr_result = client.predict(
    input_wav=handle_file(wav_file),
    language="en",
    api_name=api_name
)
print("🎯 ASR Result:", asr_result)

# ======================
# GPT4All 生成回复
# ======================
model = GPT4All(llm_model_path)
with model.chat_session():
    gpt_reply = model.generate(asr_result)
    print("🤖 GPT Reply:", gpt_reply)

# ======================
# 调用 ChatTTS 生成音频
# ======================
subprocess.run([
    chattts_python,
    chattts_script, 
    gpt_reply
],  cwd=chattts_root)
print("🎵 ChatTTS audio generated.")

# 自动播放生成的语音 (Mac: afplay, Linux: mpg123/mpv, Windows: start)
if os.path.exists(tts_output_file):
    print("🔊 Playing audio...")
    if os.name == 'posix':  # Mac/Linux
        subprocess.run(["afplay", tts_output_file])
    elif os.name == 'nt':   # Windows
        os.startfile(tts_output_file)
else:
    print("❌ Audio file not found")  