import sounddevice as sd
import wavio
from gradio_client import Client, handle_file
import threading
import numpy as np
import subprocess
import os

# ======================
# 配置
# ======================
fs = 16000
wav_file = "test.wav"
server_url = "http://127.0.0.1:7860/"
api_name = "/model_inference"

# ChatTTS 配置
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
# MedGemma LLM 生成回复
# ======================
from transformers import AutoProcessor, AutoModelForImageTextToText

# 加载 HuggingFace 模型
processor = AutoProcessor.from_pretrained("google/medgemma-4b-it")
model = AutoModelForImageTextToText.from_pretrained("google/medgemma-4b-it")

# 构造输入消息
messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": asr_result}  # 将语音识别的结果传入
        ]
    },
]

# 转换成模型输入
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

# 推理
outputs = model.generate(**inputs, max_new_tokens=128)

# 解析输出
gpt_reply = processor.decode(
    outputs[0][inputs["input_ids"].shape[-1]:],
    skip_special_tokens=True
)
print("🤖 MedGemma Reply:", gpt_reply)

# ======================
# 调用 ChatTTS 生成音频
# ======================
subprocess.run([
    chattts_python,
    chattts_script,
    gpt_reply
], cwd=chattts_root)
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
