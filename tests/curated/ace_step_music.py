from curated import Curated

TEMPLATE = Curated(
    name="ace-step-music",
    kind="audio",
    task="text2audio",
    label="fast",
    models=(("checkpoints", "ace_step_1.5_turbo_aio.safetensors"),),
    rating_16gb="ok",
    rating_8gb="tight",
)
