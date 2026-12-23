
import streamlit as st
import tempfile
from pathlib import Path
from animate_dither import animate

st.set_page_config(
    page_title="Ordered Dither Portrait Animator",
    page_icon="🎞️",
    layout="centered"
)

st.title("🎞️ Ordered Dither Portrait Animator")
st.write("Transform your portrait into a black-and-white ordered-dither animation.")

uploaded = st.file_uploader(
    "Upload your portrait",
    type=["jpg", "jpeg", "png"]
)

duration = st.slider("Video duration (seconds)", 3, 8, 5)
fps = st.selectbox("Frames per second", [12, 18, 24], index=2)

if uploaded and st.button("Generate animation", type="primary"):
    with st.spinner("Creating your animation... Please wait."):
        try:
            with tempfile.TemporaryDirectory() as temp:
                temp = Path(temp)
                image_path = temp / "portrait.jpg"
                output_path = temp / "ordered_portrait.mp4"

                image_path.write_bytes(uploaded.getvalue())

                animate(
                    image_path,
                    output_path,
                    seconds=duration,
                    fps=fps
                )

                video_bytes = output_path.read_bytes()

            st.success("Your animation is ready!")
            st.download_button(
                "⬇️ Download MP4",
                data=video_bytes,
                file_name="ordered_portrait.mp4",
                mime="video/mp4"
            )

        except Exception as e:
            st.error(f"Something went wrong: {e}")

st.caption("Powered by Python, MediaPipe, OpenCV and Bayer ordered dithering.")
