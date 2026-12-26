import re
import joblib
import gradio as gr
from tensorflow import keras

# Load saved model
model = keras.models.load_model("sentiment_model.keras")

# Load saved vectorizer
vectorizer = joblib.load("tfidf_vectorizer.joblib")

def predict_sentiment(review):
    if not review or not review.strip():
        return {"Positive": 0.0, "Negative": 0.0}

    text = re.sub(r"<br\s*/?>", " ", review.lower())

    features = vectorizer.transform(
        [text]
    ).toarray().astype("float32")

    p = float(model.predict(features, verbose=0)[0][0])

    return {
        "Positive": p,
        "Negative": 1 - p
    }

demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(
        lines=5,
        label="Write a movie review"
    ),
    outputs=gr.Label(label="Sentiment"),
    title="Movie Review Sentiment Analyzer",
    examples=[
        "A wonderful film with brilliant acting.",
        "Boring plot and terrible acting."
    ]
)

if __name__ == "__main__":
    import os

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )