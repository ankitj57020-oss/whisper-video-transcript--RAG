import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity
import requests

df=joblib.load("saved_embeddings.joblib")
def create_embeddings(text): 
  r=requests.post("http://localhost:11434/api/embed",json=
                 {"model":"bge-m3",
                   "input":text,
                   })      
  
  embedding=r.json()["embeddings"]
  return embedding




incoming_query=input("Ask a question: ")            # create a input for user
question_embedding=create_embeddings(incoming_query)[0]


print(incoming_query)
most_relevent=cosine_similarity(np.vstack(df["embeddings"])
                                ,[question_embedding]).flatten()
top_result=5
top_k=most_relevent.argsort()[::-1][0:top_result]
print(top_k)
df_new=df.loc[top_k]


for index,item in df_new.iterrows():
    print(index,item['number'],item['chunk_id'],item['text'])

def inference(prompt): 
  r=requests.post("http://localhost:11434/api/generate",json=
                 {"model":"llama3.2",
                   "prompt":prompt,
                   "stream":False,
                  # "format":"json"}
                   }) 

  response=r.json()
  inner_text=response["response"]   # extract only response from LLM
  return inner_text

prompt=f''' 
     you are a video assistant.

     your task: 
     1. Answer the question using the given chunks
     2. you must include the timestamp from the chunk

      STRICT RULES:
      - the data i gave you is the only source you have
      - answer must include timestamp
      - do not skip timestamp
      - use the start and end values from the data
      - also tell video number for asked query
      - never tell that it is not mentioned in data i provide you
    
           
      output format:
      Answer : <your answer>

      timestamp : <start> to <end>
            Give a clear and short answer.

            Also mention the timestamp(start to end) 
            
            DATA:
              
         {df_new}
          
       ----------------------------------------------------------------------
        incoming query ={incoming_query}    '''
       
        


with open("prompt.txt", "w",encoding="utf-8") as f:       # save prompt in file
    f.write(prompt)

    
result=inference(prompt)          
# print(result)

with open("result.txt","w",encoding="utf-8",errors="ignore") as f:
    f.write(result)