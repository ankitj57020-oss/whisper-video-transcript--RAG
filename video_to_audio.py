import os  
# get current working directory                             
print(os.getcwd())

import subprocess
# extract audio from video using FFmpeg
subprocess.run(["ffmpeg",                
    "-i", "video/inference_video.mp4",   # -i means the given input video flag
    "audio/audio.mp3"])    