#Run for the first time in any new server
# from sentence_transformers import SentenceTransformer

# model = SentenceTransformer("all-MiniLM-L6-v2")
# model.save("models/all-MiniLM-L6-v2")

# print("Model saved locally at: models/all-MiniLM-L6-v2")

"""
#before running run these in powershell after executing the code below in terminal by command-"python model.py"-->
$env:TRANSFORMERS_OFFLINE="1"
"""

from sentence_transformers import SentenceTransformer
import os

model_name = "BAAI/bge-large-en-v1.5"
save_path = "models/bge-large-en-v1.5"

os.makedirs(save_path, exist_ok=True)

model = SentenceTransformer(model_name)
model.save(save_path)

print(f"Model saved locally at: {save_path}")