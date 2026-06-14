import torch
from typing import Optional


def _resolve_language_id(tokenizer, language_code: str) -> Optional[int]:
    if not language_code:
        return None

    candidates = [
        language_code,
        language_code.lower(),
        language_code.upper(),
        language_code.replace("_", "-"),
    ]

    for attr in ("lang_code_to_id", "lang2id", "language_codes_to_id"):
        mapping = getattr(tokenizer, attr, None)
        if not isinstance(mapping, dict):
            continue

        for candidate in candidates:
            if candidate in mapping:
                return mapping[candidate]

            for key, value in mapping.items():
                if isinstance(key, str) and candidate in key:
                    return value

    return None


def generate_translation(
    text: str,
    tokenizer,
    model,
    source_lang: Optional[str] = None,
    target_lang: Optional[str] = None,
) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    if source_lang and hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = source_lang

    if target_lang and hasattr(tokenizer, "tgt_lang"):
        tokenizer.tgt_lang = target_lang

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="longest"
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    gen_kwargs = {
        "max_length": 256,
        "num_beams": 5,
        "early_stopping": True,
        "no_repeat_ngram_size": 3,
        "length_penalty": 1.0,
    }

    lang_id = _resolve_language_id(tokenizer, target_lang) if target_lang else None
    if lang_id is not None:
        gen_kwargs["forced_bos_token_id"] = lang_id
        gen_kwargs["decoder_start_token_id"] = lang_id

    outputs = model.generate(**inputs, **gen_kwargs)

    translated_text = tokenizer.batch_decode(
        outputs,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )[0].strip()

    return translated_text


def translate_text(
    text: str,
    language: str,
    fr_tokenizer,
    fr_model,
    te_tokenizer,
    te_model
) -> str:
    if language == "French 🇫🇷":
        return generate_translation(
            text,
            fr_tokenizer,
            fr_model
        )

    if language == "Telugu 🇮🇳":
        return generate_translation(
            text,
            te_tokenizer,
            te_model,
            source_lang="en_XX",
            target_lang="te_IN"
        )

    return "Language not supported"
