from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE = 'locuslab/tofu_ft_phi-1.5'
TOKENIZER = 'microsoft/phi-1_5'
MODELS = Path('src/lora/models')


def download(reference=False):
    snapshot_download(BASE, local_dir=MODELS / 'base', allow_patterns=['*.safetensors', '*.json'])
    AutoTokenizer.from_pretrained(TOKENIZER).save_pretrained(MODELS / 'tokenizer')
    if reference:
        snapshot_download(TOKENIZER, local_dir=MODELS / 'reference', allow_patterns=['*.safetensors', '*.json'])


def load_model(adapter=None, source='base'):
    tokenizer = AutoTokenizer.from_pretrained(MODELS / 'tokenizer')
    tokenizer.pad_token = tokenizer.eos_token
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else (torch.float16 if device == 'cuda' else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(MODELS / source, torch_dtype=dtype, device_map={'': device}, trust_remote_code=False)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model, tokenizer


def prompt(question, instruction=''):
    prefix = instruction + "\n" if instruction else ""
    return f"{prefix}Question: {question}\nAnswer:"


@torch.inference_mode()
def generate(model, tokenizer, question, instruction='', max_new_tokens=64):
    tokens = tokenizer(prompt(question, instruction), return_tensors='pt').to(model.device)
    output = model.generate(**tokens, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id, use_cache=True)
    text = tokenizer.decode(output[0, tokens.input_ids.shape[1]:], skip_special_tokens=True)
    return text.split('\nQuestion:')[0].strip()

if __name__ == '__main__':
    download(reference=True)