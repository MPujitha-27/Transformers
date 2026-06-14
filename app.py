import streamlit as st
import pandas as pd
from datetime import datetime

from models.model_loader import load_models
from utils.translator import translate_text


st.set_page_config(
    page_title="AI Translator",
    page_icon="🌍",
    layout="wide"
)


def load_css() -> None:
    with open("assets/styles.css", "r", encoding="utf-8") as styles:
        st.markdown(
            f"<style>{styles.read()}</style>",
            unsafe_allow_html=True
        )


load_css()

if "models" not in st.session_state:
    st.session_state.models = None

if "history" not in st.session_state:
    st.session_state.history = []


st.sidebar.title("⚙ Settings")

language = st.sidebar.selectbox(
    "Choose Language",
    [
        "French 🇫🇷",
        "Telugu 🇮🇳"
    ]
)

st.sidebar.markdown("---")

st.sidebar.success(
    """
🤖 Transformer

🧠 NLP

🌍 Translation

🚀 Streamlit
"""
)

st.markdown(
    """
    <div class='title'>
    🌍 AI Language Translator
    </div>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class='subtitle'>
    English ➜ French | English ➜ Telugu
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

c1, c2, c3 = st.columns(3)

c1.metric("🤖 Model", "Transformer")
c2.metric("🌐 Languages", "2")
c3.metric("⚡ Framework", "Streamlit")

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("📝 English Input")
    input_text = st.text_area(
        "",
        height=250,
        placeholder="Enter English sentence..."
    )

with right:
    st.subheader("🔄 Translation")
    output_placeholder = st.empty()

if st.button("🚀 Translate"):
    if not input_text.strip():
        st.warning("⚠ Please enter text.")
    else:
        if st.session_state.models is None:
            with st.spinner("⏳ Loading translation models..."):
                st.session_state.models = load_models()

        fr_tok, fr_model, te_tok, te_model = st.session_state.models

        with st.spinner("🤖 Translating..."):
            translated_text = translate_text(
                input_text,
                language,
                fr_tok,
                fr_model,
                te_tok,
                te_model
            )

        output_placeholder.markdown(
            f"""
            <div class='result-box'>
            {translated_text}
            </div>
            """,
            unsafe_allow_html=True
        )

        st.balloons()
        st.session_state.history.append({
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Language": language,
            "Input": input_text,
            "Output": translated_text
        })

st.divider()

st.subheader("💡 Sample Inputs")
st.code("Hello, how are you?")
st.code("Artificial intelligence is changing the world.")
st.code("I am studying AI and machine learning.")

st.divider()

st.subheader("📜 Translation History")
if st.session_state.history:
    df = pd.DataFrame(st.session_state.history)
    st.dataframe(df, use_container_width=True)
else:
    st.info("No translations yet.")

st.divider()

with st.expander("📖 About Project"):
    st.markdown(
        """
### Technologies Used

🤖 Hugging Face Transformers

🐍 Python

🌐 Streamlit

🧠 Deep Learning

📚 NLP

### Supported Languages

🇫🇷 English ➜ French

🇮🇳 English ➜ Telugu
"""
    )

st.markdown("---")

st.markdown(
    """
    <div class='footer'>
    Made with ❤️ using Transformers and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
