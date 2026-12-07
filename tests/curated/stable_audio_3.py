from curated import Curated

TEMPLATE = Curated(
    name="stable-audio-3",
    kind="audio",
    task="text2audio",
    label="balanced",
    models=(
        ("checkpoints", "stable_audio_3_medium.safetensors"),
        ("text_encoders", "t5gemma_b_b_ul2.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="tight",
)
