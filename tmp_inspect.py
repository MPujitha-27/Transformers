from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_id = 'Helsinki-NLP/opus-mt-en-mul'
print('MODEL', model_id)

try:
    tok = AutoTokenizer.from_pretrained(model_id)
    print('loaded tokenizer')
    for attr in ['lang_code_to_id', 'lang2id', 'language_codes_to_id']:
        if hasattr(tok, attr):
            print(attr, getattr(tok, attr))
    print('special tokens', tok.special_tokens_map)
except Exception as e:
    print('tokenizer error', type(e).__name__, e)

try:
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    print('loaded model')
    print('decoder_start_token_id', model.config.decoder_start_token_id)
    print('bos_token_id', model.config.bos_token_id)
    print('forced_bos_token_id', getattr(model.config, 'forced_bos_token_id', None))
    text = 'Good morning'
    inputs = tok(text, return_tensors='pt', truncation=True)
    lang_id = None
    if hasattr(tok, 'lang2id'):
        lang_id = tok.lang2id.get('te')
    print('lang_id', lang_id)
    if lang_id is not None:
        out = model.generate(**inputs, forced_bos_token_id=lang_id, num_beams=5, max_length=50)
        print('generated', tok.decode(out[0], skip_special_tokens=True))
except Exception as e:
    print('model error', type(e).__name__, e)
