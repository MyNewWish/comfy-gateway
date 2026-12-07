from curated import Curated

TEMPLATE = Curated(
    name="wan-i2v",
    kind="video",
    task="image2video",
    label="fast",
    models=(
        ("diffusion_models", "wan2.2_ti2v_5B_fp16.safetensors"),
        ("text_encoders", "umt5_xxl_fp8_e4m3fn_scaled.safetensors"),
        ("vae", "wan2.2_vae.safetensors"),
    ),
    rating_16gb="ok",
    rating_8gb="tight",
)
