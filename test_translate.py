from models.model_loader import load_models
from utils.translator import translate_text

print("Loading models...")
fr_tok, fr_model, te_tok, te_model = load_models()
print("Models loaded. Translating...")
text = "Good morning"
res = translate_text(text, "Telugu 🇮🇳", fr_tok, fr_model, te_tok, te_model)
print("Input:", text)
print("Telugu:", res)
