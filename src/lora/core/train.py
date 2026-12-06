from time import perf_counter

import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model
from transformers import set_seed

from .model import load_model
from .data import UnlearningDataset


def train(size=1000, layers='all', seed=42, epochs=1, batch_size=4, lr=1e-4, r=8, alpha=16):
    set_seed(seed)
    model, tokenizer = load_model()

    n = model.config.num_hidden_layers
    groups = {
        'early': list(range(n//3)),
        'middle': list(range(n//3, 2*n//3)),
        'late': list(range(2*n//3, n)),
        'all': None
    }
    
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=r, lora_alpha=alpha, target_modules=['q_proj', 'v_proj'], layers_to_transform=groups[layers], layers_pattern='layers'))
    model.train()

    dataset = UnlearningDataset(size=size, seed=seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=list)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)

    metrics = {'loss': []}

    start = perf_counter()
    for epoch in range(epochs):
        for batch in tqdm(loader, desc=f'Epoch {epoch+1}/{epochs}'):
            tensors = tokenizer.batch(batch, device=model.device)
            loss = model(**tensors).loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            metrics['loss'].append(loss.item())
            metrics['accuracy'].append((model.generate(**tensors) == tensors['labels']).float().mean().item())

    metrics['train_seconds'] = perf_counter() - start
    metrics['trainable_params'] = sum(p.numel() for p in params)

    print(f"Training completed in {metrics['train_seconds']:.2f} seconds. Trainable parameters: {metrics['trainable_params']}. Final loss: {metrics['loss'][-1]:.4f}. Final accuracy: {metrics['accuracy'][-1]:.4f}.")

    return model.eval(), tokenizer, metrics
