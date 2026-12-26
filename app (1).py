# Gradio app for hosting. Needs model.joblib (made by final_code.py).
# TensorFlow is not needed here, so it uses much less memory.
import os
import re
import joblib
import numpy as np
import gradio as gr

saved = joblib.load("model.joblib")
W1, b1, W2, b2, W3, b3 = saved["weights"]


def predict(review):
    text = re.sub(r"<br\s*/?>", " ", review.lower()).replace("\u2019", "'")
    x = saved["vectorizer"].transform([text])
    if x.nnz == 0:
        raise gr.Error("Please write a longer review in English.")
    h = np.maximum(0, x.toarray() @ W1 + b1)
    h = np.maximum(0, h @ W2 + b2)
    p = float(1 / (1 + np.exp(-(h @ W3 + b3)[0, 0])))
    return {"Positive": p, "Negative": 1 - p}


gr.Interface(
    fn=predict,
    inputs=gr.Textbox(lines=6, label="Movie review"),
    outputs=gr.Label(label="Sentiment"),
    title="CineSense: Movie Sentiment Analysis",
    examples=[["A wonderful film with brilliant acting. I loved it."],
              ["Boring plot and terrible acting. A waste of time."]],
    cache_examples=False,
).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
