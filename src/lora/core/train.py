from time import perf_counter
from random import Random

import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed

from .model import load_model


def train(size=1000, layers='all', method='gd', seed=42, epochs=1, batch_size=4, lr=1e-4, r=8, alpha=16):
    set_seed(seed)
    model, tokenizer = load_model()
    n = model.config.num_hidden_layers
    groups = {'early': list(range(n//3)), 'middle': list(range(n//3, 2*n//3)), 'late': list(range(2*n//3, n)), 'all': None}
    
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=r, lora_alpha=alpha, target_modules=['q_proj', 'v_proj'], layers_to_transform=groups[layers], layers_pattern='layers'))
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)

    metrics = {'loss': [], 'accuracy': []}

    start = perf_counter()
    # for epoch in range(epochs):
    #     # Train loop
    return model.eval(), tokenizer, metrics
