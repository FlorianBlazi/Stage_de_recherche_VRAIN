# Trained LoRA adapters

This folder contains the **final LoRA adapters** produced during the project. Only the
lightweight adapter weights (`adapter_model.safetensors`, a few MB each) and their
tokenizers are committed here — full checkpoints, optimizer states and training logs are
intentionally excluded to keep the repository small.

Each subfolder is a standard [PEFT](https://github.com/huggingface/peft) adapter and also
includes the auto-generated Hugging Face model card (`README.md`) with the full training
curves.

| Folder | Base model | Aspect | Hub model (`floflodebilbao/…`) |
| --- | --- | --- | --- |
| `lora_led_challenge/`     | `allenai/led-base-16384`        | Challenge | `Lora_LED_sum_challenge` |
| `lora_led_approach/`      | `allenai/led-base-16384`        | Approach  | `Lora_LED_sum_approach` |
| `lora_led_outcome/`       | `allenai/led-base-16384`        | Outcome   | `Lora_LED_sum_outcome` |
| `lora_longt5_challenge/`  | `google/long-t5-tglobal-base`   | Challenge | `Lora_long_T5_sum_challenge` |
| `lora_longt5_approach/`   | `google/long-t5-tglobal-base`   | Approach  | `Lora_long_T5_sum_approach` |
| `lora_longt5_outcome/`    | `google/long-t5-tglobal-base`   | Outcome   | `Lora_long_T5_sum_outcome` |
| `lora_led_all_aspects/`   | `allenai/led-base-16384`        | All (conditional) | `LoRA_LED_all_aspects` |

LoRA configuration: `r=8`, `lora_alpha=32`, `lora_dropout=0.1`, applied to the attention
projections (`q_proj`, `k_proj`, `v_proj`, `out_proj`).

## Loading an adapter locally

```python
from peft import AutoPeftModelForSeq2SeqLM
from transformers import AutoTokenizer

path = "models/lora_led_approach"
model = AutoPeftModelForSeq2SeqLM.from_pretrained(path)
tokenizer = AutoTokenizer.from_pretrained(path)

text = "summarize for approach: <your paper text here>"
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=4096)
summary_ids = model.generate(**inputs, max_new_tokens=32, num_beams=4)
print(tokenizer.decode(summary_ids[0], skip_special_tokens=True))
```

> For the **specific** models the prefix is `"summarize for <aspect>: "` and you pick the
> adapter matching the aspect. For the **conditional** model (`lora_led_all_aspects`) the
> same model handles every aspect via the prefix.
