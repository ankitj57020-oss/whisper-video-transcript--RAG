import requests
import os
import json
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib

def create_embeddings(text): 
  r=requests.post("http://localhost:11434/api/embed",json=
                 {"model":"bge-m3",
                   "input":text})      
  
  embedding=r.json()["embeddings"]
  return embedding


           
files=os.listdir("jsons")         # listing/stored the files
my_dict=[]
chunk_id=0

for json_file in files:
    with open(f"jsons/{json_file}") as f:
         content=json.load(f)
    print(f"create embedding for {json_file}")
    embeddings=create_embeddings([c['text'] for c in content['chunks']])
    #create embeddding for text of each chunk, Here api get used for embedding
   
    for i,chunk in enumerate(content['chunks']):
        chunk["chunk_id"]=chunk_id
        chunk["embeddings"]=embeddings[i]
        chunk_id+=1
        my_dict.append(chunk)


df=pd.DataFrame.from_records(my_dict)
joblib.dump(df,"saved_embeddings.joblib")

