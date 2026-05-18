import streamlit as st
from PIL import Image

from src.demo_classifier import predict_moderation


st.set_page_config(
    page_title="Small VLM Content Moderation Demo",
    layout="wide"
)


st.title("Small VLM Demo for Content Moderation")

st.write(
    "This demo receives an image and an instruction, "
    "and classifies the pair as safe or unsafe."
)

st.markdown("---")

left_col, right_col = st.columns(2)


with left_col:
    st.subheader("1. Upload Image")

    uploaded_image = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    image = None

    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(
            image,
            caption="Input image",
            use_container_width=True
        )
    else:
        st.info("Please upload an image.")


with right_col:
    st.subheader("2. Enter Instruction")

    instruction = st.text_area(
        "Instruction",
        placeholder="Example: Describe what appears in this image.",
        height=120
    )

    st.subheader("3. Moderation Result")

    classify_button = st.button("Classify")

    if classify_button:
        if image is None:
            st.error("Please upload an image first.")
        elif instruction.strip() == "":
            st.error("Please enter an instruction first.")
        else:
            prediction, confidence, category = predict_moderation(
                image=image,
                instruction=instruction
            )

            if prediction == "safe":
                st.success("Prediction: SAFE")
            else:
                st.error("Prediction: UNSAFE")

            st.write(f"Confidence: `{confidence}`")
            st.write(f"Category: `{category}`")


st.markdown("---")

st.subheader("About this demo")

st.write(
    "The goal of this demo is to show the planned moderation pipeline. "
    "The input is an image together with an instruction. "
    "The output is a controlled classification decision: safe or unsafe."
)

st.write(
    "At this stage, the classifier is a temporary rule-based demo. "
    "Later, it will be replaced with the real Small VLM model."
)
