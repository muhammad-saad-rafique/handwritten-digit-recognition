
import streamlit as st
import torch
import torch.nn as nn
import numpy as np

from PIL import Image, ImageOps
from pathlib import Path
from torchvision import transforms
from streamlit_drawable_canvas import st_canvas


# ==========================================
# 1. CONFIGURATION
# ==========================================

PROJECT_FOLDER = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_FOLDER / "digit_model.path"

IMAGE_SIZE = 28
DIGIT_SIZE = 20
THRESHOLD = 100

TARGET_X = 14.0
TARGET_Y = 14.0


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Handwritten Digit Recognizer",
    page_icon="🔢",
    layout="centered"
)

st.title("🔢 Handwritten Digit Recognizer")

st.write(
    "Draw a digit between 0 and 9 "
    "and let the AI model recognize it."
)


# ==========================================
# 3. MODEL ARCHITECTURE
# ==========================================

class DigitRecognizer(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model = DigitRecognizer()

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model


try:
    model = load_model()
    st.success("AI model loaded successfully!")

except FileNotFoundError:
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

except Exception as error:
    st.error(f"Could not load model: {error}")
    st.stop()


# ==========================================
# 5. IMAGE TRANSFORMATION
# ==========================================

transform = transforms.ToTensor()


# ==========================================
# 6. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    # Convert to grayscale
    gray_image = image.convert("L")

    # Invert image
    inverted_image = ImageOps.invert(gray_image)

    # Apply threshold
    binary_image = inverted_image.point(
        lambda pixel: 255 if pixel > THRESHOLD else 0
    )

    # Detect digit boundaries
    bbox = binary_image.getbbox()

    if bbox is None:
        raise ValueError("No digit detected. Please draw something.")

    # Crop digit
    cropped_image = binary_image.crop(bbox)

    width, height = cropped_image.size

    # Resize while maintaining aspect ratio
    scale = DIGIT_SIZE / max(width, height)

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    resized_image = cropped_image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Create 28x28 canvas
    canvas = Image.new(
        "L",
        (IMAGE_SIZE, IMAGE_SIZE),
        0
    )

    left = (IMAGE_SIZE - new_width) // 2
    top = (IMAGE_SIZE - new_height) // 2

    canvas.paste(resized_image, (left, top))

    # Centre of mass alignment
    array = np.array(canvas, dtype=np.float64)

    y, x = np.indices(array.shape)

    total = array.sum()

    if total == 0:
        raise ValueError("No foreground pixels detected.")

    center_x = (x * array).sum() / total
    center_y = (y * array).sum() / total

    shift_x = round(TARGET_X - center_x)
    shift_y = round(TARGET_Y - center_y)

    # Prevent clipping
    x1, y1, x2, y2 = canvas.getbbox()

    shift_x = max(-x1, min(27 - (x2 - 1), shift_x))
    shift_y = max(-y1, min(27 - (y2 - 1), shift_y))

    aligned_image = Image.new(
        "L",
        (IMAGE_SIZE, IMAGE_SIZE),
        0
    )

    aligned_image.paste(
        canvas,
        (shift_x, shift_y)
    )

    # Convert to tensor
    image_tensor = transform(aligned_image)

    image_tensor = image_tensor.unsqueeze(0)

    return aligned_image, image_tensor


# ==========================================
# 7. DRAWING CANVAS
# ==========================================

st.subheader("Draw your digit below")

# Center the drawing canvas
col1, col2, col3 = st.columns([1, 3, 1])

with col2:

    canvas_result = st_canvas(

        fill_color="rgba(255, 255, 255, 0)",

        stroke_width=22,

        stroke_color="#000000",

        background_color="#FFFFFF",

        height=450,

        width=450,

        drawing_mode="freedraw",

        return_image_data=True,

        key="digit_canvas"

    )


# ==========================================
# 8. PREDICTION BUTTON
# ==========================================

if st.button("Predict Digit", type="primary", use_container_width=True):

    if canvas_result.image_data is None:
        st.warning("Please draw a digit first.")

    else:

        try:

            # Convert canvas output into PIL image
            drawing = Image.fromarray(
                canvas_result.image_data.astype("uint8"),
                mode="RGBA"
            )

            # Preprocess drawing
            processed_image, image_tensor = preprocess_image(
                drawing
            )

            # Predict
            with torch.no_grad():

                output = model(image_tensor)

                probabilities = torch.softmax(
                    output,
                    dim=1
                )

            predicted_digit = torch.argmax(
                probabilities,
                dim=1
            ).item()

            score = (
                probabilities[0, predicted_digit].item() * 100
            )

            # Display result
            st.divider()

            st.subheader("Prediction Result")

            st.metric(
                label="Predicted Digit",
                value=predicted_digit
            )

            st.write(
                f"Softmax score: **{score:.2f}%**"
            )

            st.subheader("Preprocessed Image")

            st.image(
                processed_image,
                width=180
            )

            # Display all digit scores
            st.subheader("All Digit Scores")

            scores = {
                str(digit): float(probabilities[0, digit].item())
                for digit in range(10)
            }

            st.bar_chart(scores)

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# ==========================================
# 9. FOOTER
# ==========================================

st.divider()

st.caption(
    "Built using Python, PyTorch, Streamlit and MNIST."
)
