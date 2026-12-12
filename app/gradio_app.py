"""Web demo: python app/gradio_app.py  (also works as a Hugging Face Space)."""

import gradio as gr

from emotionnet import EmotionNet
from emotionnet.draw import annotate

net = EmotionNet.from_pretrained()


def recognise(image, detect_face: bool, tta: bool):
    if image is None:
        return {}, None, "Upload a photo or take one with the webcam."
    preds = net.predict_faces(image, tta=tta, detect_face=detect_face)
    main = preds[0]
    if any(p.face_detected for p in preds):
        note = f"{sum(p.face_detected for p in preds)} face(s) found; scores are for the largest face."
    else:
        note = "No face found, so the whole image was classified. Works best on a clear frontal face."
    return main.probabilities, annotate(image, preds), note


demo = gr.Interface(
    fn=recognise,
    inputs=[
        gr.Image(type="pil", sources=["upload", "webcam", "clipboard"], label="Face photo"),
        gr.Checkbox(value=True, label="Detect and crop the face first"),
        gr.Checkbox(value=True, label="Mirror test time augmentation"),
    ],
    outputs=[gr.Label(num_top_classes=5, label="Emotion"), gr.Image(type="pil", label="Detected faces"),
             gr.Markdown()],
    title="EmotionNet: facial emotion recognition",
    description="EfficientNet-B0 fine-tuned on FER-2013 and RAF-DB. Five classes: happiness, sadness, anger, "
                "surprise, neutral. 78.7% accuracy on a balanced test set of 2,500 faces. "
                "Images are processed in memory and not stored.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
