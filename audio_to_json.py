# convert audio files into timestamped JSON transcript using whisper
import whisper 
import json
import os

audios=os.listdir("audio") 
model=whisper.load_model("large-v2",device="cuda")      

for audio in audios :
    print(audio)
    number=audio[:-4]
    
    result=model.transcribe(audio=f"audio/{audio}",
    
                            language="hi",
                            task="translate",
                            word_timestamps=False)
    chunks=[]
    for segment in result["segments"]:
        chunks.append({"number":number,"start":segment["start"], "end":segment["end"],"text":segment["text"]})  

    # for take whole text along with the chunks elements/specification
    chunks_with_metadata={"chunks":chunks,"text":result["text"]} 

    with open(f"jsons/{audio}.json","w") as f:  #save the output in jsons   
        json.dump(chunks_with_metadata,f)

