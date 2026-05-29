# Video Transcript Retrieval System using Whisper and RAG

## Project Overview

This project converts lecture videos into searchable text transcripts and retrieves relevant transcript sections based on user queries.

The system uses:

* OpenAI Whisper (large-v2) for transcription
* BAAI BGE-M3 for embeddings
* Ollama with Llama 3.2 for query processing

For demonstration purposes, CA Intermediate revision lectures were used as the dataset for this project.

This project was built as part of my Data Science learning journey through guided learning and personal implementation.

---

## Workflow

Video Files
↓
Audio Extraction
↓
Whisper Transcription
↓
JSON Chunk Creation
↓
BGE-M3 Embeddings
↓
Embedding Storage (.joblib)
↓
User Query
↓
Similarity Search
↓
Relevant Transcript Retrieval

---

## Technologies Used

* Python
* OpenAI Whisper (large-v2)
* BGE-M3 Embedding Model
* Ollama
* Llama 3.2
* Pandas
* NumPy
* Joblib
* JSON
* OS Module

---

## Hardware Requirement

For best performance, this project is recommended to run on a CUDA-enabled GPU, especially while using:

* Whisper large-v2
* BGE-M3 embeddings
* Llama 3.2 through Ollama

The project can run on CPU, but transcription and embedding generation may be significantly slower.


## Project Structure

### video/

Contains the original lecture videos used in the project.
Note: This folder is not included in the Github repository 
      due to file size limitations.

### audio/

Contains audio files extracted from the videos.
Note : Only one sample audio file is included in this
       repository for demonstration purposes.

### video_to_audio.py

Extracts audio from video files.

### audio_to_json.py

* Converts audio into text using Whisper
* Generates timestamped transcript chunks
* Stores transcripts as JSON files


### jsons/

Stores transcript JSON files with metadata and timestamps.

### create_embeddings.py

* Creates embeddings using BGE-M3
* Stores embeddings in `saved_embeddings.joblib`

### saved_embeddings.joblib

Contains precomputed embeddings for faster retrieval and testing.
But due to repositry size constraints it get removed

### solution_of_incoming_query.py

* Accepts user queries
* Performs similarity search on transcript embeddings
* Retrieves the most relevant transcript chunks

### result/

Contains sample outputs and retrieved transcript examples.

---

## Features

* Automatic video transcription
* Timestamp-based transcript chunking
* Semantic search using embeddings
* Query-based transcript retrieval
* Precomputed embeddings for faster execution

---

## Sample Use Case

User Query:
"Where is TDS taught in this course?"

System Output:
Retrieves the most relevant transcript chunks and timestamps from the lecture videos where TDS is discussed.

---

## Learning Outcomes

Through this project I learned:

* File handling in Python
* Working with JSON data
* Audio transcription using Whisper
* Embedding generation using BGE-M3
* Similarity search concepts
* Working with Ollama and local LLMs
* Building a basic Retrieval-Augmented Generation (RAG) pipeline

 This project was tested on 11 videos.

 Due to Github repository size limitations , only one sample audio
 file is included in this repository. The original video files have 
 been excluded.

 The generated JSON files are provided so that inference results can
 be verified and cross-checked.


_ _ _ _ _ _
## Author

Ankit Jangra

