import streamlit as st
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

FR_MODEL_ID = "Helsinki-NLP/opus-mt-en-fr"
TE_MODEL_ID = "facebook/mbart-large-50-many-to-many-mmt"


@st.cache_resource
def load_models():
    """Load text-only translation models for English->French and English->Telugu."""

    fr_tokenizer = AutoTokenizer.from_pretrained(FR_MODEL_ID)
    fr_model = AutoModelForSeq2SeqLM.from_pretrained(FR_MODEL_ID)

    te_tokenizer = AutoTokenizer.from_pretrained(TE_MODEL_ID)
    te_model = AutoModelForSeq2SeqLM.from_pretrained(TE_MODEL_ID)

    return fr_tokenizer, fr_model, te_tokenizer, te_model
