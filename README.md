# NLP-portfolio
Repository for NLP class Project

Group Members and contribution


|Group Member     |Contribution             |
|-----------------|-------------------------|
|Svetlana Gorovaia|
|Lorenz Pfeifer   |
|Peter Möhle      |
|Christopher Kohar|PII and Safety Guardrails|

## How to Develop
```bash
uv sync
uv run fastapi dev
```

# How to run training pipeline:
1. Put your environment files in a config.env 

## Dataset Link

Used for playground.ipynb: https://www.kaggle.com/datasets/abhinavwalia95/entity-annotated-corpus


## Extra Notes for PII:
1. For Named Entity Recognition, dataset is list of tokens/words, then outputs a list of token classifications
2. The classifications are from 0 to n, each dataset has their own classification
3. The classifications usually have things like PERSON, ORG, LOC, MISC, (PROBLEM, TREATMENT, TEST) for medical
4. They can also have BIOES identifiers, since an entity can span multiple tokens
    - B = Beginning
    - I = Inside
    - E = End
    - O = Outside/Not an Entity
    - S = Single Token entity

## Dataset used: 
