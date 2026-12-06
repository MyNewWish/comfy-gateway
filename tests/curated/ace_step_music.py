from curated import Curated

TEMPLATE = Curated(
    name="ace-step-music",
    kind="audio",
    task="text2audio",
    label="balanced",
    models=(("checkpoints", "ace_step_1.5_turbo_aio.safetensors"),),
    rating_16gb="ok",
)
