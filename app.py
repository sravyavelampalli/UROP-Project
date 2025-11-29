# Section 1 Library imports
import streamlit as st
from PIL import Image
import re
from utils import final_output_sentiment_score

## UI code - Session state
# Initializing session state for inputs
if "inputs" not in st.session_state:
    st.session_state.inputs = {
        "commentary": "",
    }

if "outputs" not in st.session_state:
    st.session_state.outputs = {
        "disp_msg_2": "",
        "sentiment_score": ""
    }

# Function to reset session state
def reset_state():
    st.session_state.inputs = {
        "commentary": "",
    }
    st.session_state.outputs = {
        "disp_msg_2": "",
        "sentiment_score": ""
    }
    st.rerun()

st.set_page_config(page_title="Sentiment Analysis Tool", layout="centered")
# st.image("assets/img.png", width=200)
# Use columns to center the image
_, col2, _ = st.columns([1, 2, 1])
with col2:
    st.image("assets/img.png", width=200)

st.markdown(
    """
    <div style='text-align: center; color: white;'>
        <h1>Sentiment Analysis Tool</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

## Section: Calculate sentiment score
st.markdown("### <span style='color:#389eee'>Step 1: Paste text into textbox below</span>", unsafe_allow_html=True)
st.caption("**Press Enter key after pasting the text or Paste the text in one go.**")
st.session_state.inputs["commentary"] = st.text_area(
    "Text (max 10,000 chars)", st.session_state.inputs["commentary"], height=200, max_chars=10000
)

# Validate inputs for Text
def validate_inputs2():
    try:
        # Check if Text is empty
        if not st.session_state.inputs["commentary"].strip():
            st.error("Please enter valid Text.")
            return False
        # Check if Text is numeric
        if st.session_state.inputs["commentary"].isnumeric():
            st.error("Text cannot be numeric.")
            return False
        # Check if Text contains at least one alphanumeric character
        if not re.search(r"[a-zA-Z0-9]", st.session_state.inputs["commentary"]):
            st.error("Text must contain at least one alphanumeric character.")
            return False
        
        # CE is valid
        return True

    except ValueError:
        st.error("Please enter valid Text.")
        return False

# Calculate button
if st.button("Compute Sentiment"):
    if validate_inputs2():
        with st.spinner("Computing Sentiment....."):
            # Calling the scoring function
            disp_msg_2, sentiment_score = final_output_sentiment_score(
                text=st.session_state.inputs["commentary"]
            )

            # Updating session state variables for outputs
            st.session_state.outputs["disp_msg_2"] = disp_msg_2
            st.session_state.outputs["sentiment_score"] = sentiment_score
    else:
        pass

if st.session_state.outputs["disp_msg_2"] and st.session_state.outputs["sentiment_score"]:
    # Displaying outputs
    st.markdown("#### <span style='color:#389eee'>Output: Sentiment Analysis</span>", unsafe_allow_html=True)
    output_message1 = st.session_state.outputs["disp_msg_2"]

    #output_message1 = output_message1.replace(
    #    "Fail", "<span style='color: red; font-weight: bold;'>Fail</span>"
    #).replace(
    #    "Well controlled", "<span style='color: darkgreen; font-weight: bold;'>Well controlled</span>"
    #).replace(
    #    "Improvement required", "<span style='color: yellow; font-weight: bold;'>Improvement required</span>"
    #).replace(
    #    "Acceptable", "<span style='color: green; font-weight: bold;'>Acceptable</span>"
    #)
    st.markdown(f"**Evaluation of Text shows:**<br>{output_message1}", unsafe_allow_html=True)
    st.markdown(
    f"""
    **Calculated score:**

    **Sentiment score:** {st.session_state.outputs["sentiment_score"]}
    """
    )

# Reset button
if st.button("Reset the tool"):
    reset_state()



