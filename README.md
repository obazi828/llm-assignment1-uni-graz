# Fundamentals of Large Language Models — Assignment 1

**University of Graz · Computational Social Systems**
**Student:** Isek George Obazi
**Project:** My comparison of SiLU and GELU activations in a decoder-only Transformer

## What I set out to do

For this assignment, I worked on a small autoregressive Transformer language model and compared two feed-forward activations: **SiLU (my baseline)** and **GELU (my modified model)**. I used the same dataset, tokenizer and final training budget for both runs, so that the activation was the main intended difference. I evaluated the models using **validation bits per byte (BPB)**, where lower is better.

I completed the implementation and testing workflow with technical guidance from ChatGPT, checked the results myself, and ran the final GPU experiments using the University of Graz GSC1 cluster. I describe that assistance openly below.

## How I prepared the data and tokenizer

I downloaded and prepared the course data, then used a deterministic document-level training/validation split (validation fraction **0.01**, seed **0**). This kept whole documents in one split and avoided fitting my tokenizer on validation documents.

I trained **one byte-level BPE tokenizer with 4,096 vocabulary entries**, using 11,074 selected training documents (33,554,075 bytes) for tokenizer fitting. I verified that text could be encoded into token IDs and decoded back into the original text, including UTF-8 characters. I reused this tokenizer for both model variants.

I prepared a small laptop dataset for development and a full encoded dataset for final training. The full prepared files contained **456,968,855 training tokens** and **4,507,188 validation tokens**. During model training, each run processed **500,006,912 sampled training tokens**, so the training budget should not be confused with the number of unique tokens stored in the dataset.

## Model and experiment setup

|Setting|What I used|
|-|-|
|Tokenizer|Byte-level BPE; vocabulary 4,096|
|Transformer layers|8|
|Model width|512|
|Attention heads|8|
|Context length|512|
|Batch size|32|
|Updates per final run|30,518|
|Sampled training tokens per run|500,006,912|
|Baseline parameters|27,795,968|
|Hardware|University of Graz GSC1, NVIDIA GeForce RTX 2080 Ti|
|Comparison|SiLU baseline vs. GELU variant|

I initially tested smaller models on my Windows laptop, then transferred my code and prepared data to GSC1. I used Slurm for GPU training rather than running long experiments on the login server.

## What I tested and verified

I completed the five assignment functions for attention, the Transformer block, model forward pass, next-token targets and a training step. I checked the one-position target shift, model logits and cross-entropy, and whether an AdamW step changed a model parameter.

I ran the assignment test suite on Windows and again on GSC1: **7 tests passed**. I also ran the packaged submission tests: **3 passed**. For my deliberate bug demonstration, I changed the causal attention mask from lower triangular (`tril`) to upper triangular (`triu`), recorded the failing future-token test, restored the source, and recorded the passing test. I kept those records in [`test-evidence/`](test-evidence/).

## What happened during training

My 500-update **laptop experiments** were development checks, not my final scored models. At their final checkpoints, the GELU laptop run had lower BPB (approximately **2.5894**) than the SiLU laptop run (approximately **2.6374**).

I then submitted two independent GSC1 Slurm jobs. Both completed the required training budget and exited successfully:

|Final GPU metric|My SiLU baseline|My GELU variant|
|-|-:|-:|
|Slurm job ID|`5859935`|`5859942`|
|Job outcome|COMPLETED (`0:0`)|COMPLETED (`0:0`)|
|Updates|30,518|30,518|
|Sampled tokens|500,006,912|500,006,912|
|**Best validation BPB**|**1.344643**|1.351137|
|Validation loss at best BPB|**3.253496**|3.269210|
|Best evaluation step|30,518|30,518|
|Slurm wall time|04:23:50|04:24:50|

My full-budget SiLU baseline achieved approximately **0.48% lower validation BPB** than my GELU variant. Both runs achieved their best logged BPB at step 30,518. This is a small result for these two runs; I do **not** claim it proves SiLU is always better than GELU. It also shows why I needed to compare the models at the required final budget rather than rely on the small laptop trial.

!\[My final GSC1 training and validation comparison](comparison.png)

## Where I published and verified the models

I packaged both final models and uploaded them to a **single public Hugging Face model repository**:

* **Repository:** https://huggingface.co/MayorOfGraz/llm-assignment1
* **Pinned revision:** `e75c120ef1b7acfcbba2f2273f7d04a22ec15af7`
* **Upload receipt:** [`a1-receipt.json`](a1-receipt.json)

I downloaded the recorded revision again and ran the course's remote package check. It returned `checked: true` and successfully loaded **both** the baseline and variant on CPU. I keep large `.pt` checkpoint files on Hugging Face rather than in this GitHub repository.

## How I can reproduce and explain my work

I kept the source and configurations in `assignment1/`, including the course's Slurm scripts. From the course `practicals/` directory, after preparing the Python dependencies, I can repeat the assignment tests using:

```bash
python -m pytest assignment1/tests -q
```

I submitted the completed final runs with separate output folders, for example:

```bash
sbatch assignment1/train.sbatch data/a1/final runs/a1-baseline
sbatch assignment1/train.sbatch data/a1/final runs/a1-variant --activation gelu
```

These commands require access to the university's Slurm/GPU environment and the prepared dataset. I did not upload the large dataset to GitHub. I can inspect the published models' metrics and configuration files on Hugging Face at the pinned revision above.

My project files are organised as follows:

* `assignment1/code/` — my completed assignment implementation and supporting code
* `assignment1/configs/` — the laptop and final experiment settings
* `assignment1/tests/` — the course and student tests
* `assignment1/\\\*.sbatch` — GSC1 batch scripts
* `test-evidence/` — my deliberate bug patch and before/after test evidence
* `comparison.png` — final GPU comparison graph
* `a1-receipt.json` — the exact Hugging Face upload receipt
* `report.pdf` — my two-page assignment report, to be added when finished

## How I used AI assistance

I used **ChatGPT (OpenAI)** as a supporting tool while completing this assignment. I used it to understand Transformer and tokenisation concepts, obtain and review code suggestions, plan tests and the bug demonstration, troubleshoot Windows PowerShell, PyTorch, VPN, SSH and GSC1 setup, interpret training logs, and organise my written explanations and documentation.

I ran and checked the commands, tests and experiments in my own environments, reviewed the final outputs, and am responsible for understanding and explaining the submitted implementation and results in my defence. This is a record of assisted work; I do not claim that I wrote every line independently without AI help.

## Submission notes

I keep passwords, access tokens, SSH keys, virtual environments, training datasets, GPU checkpoints and temporary training logs out of GitHub. My `.gitignore` and pre-upload file review help enforce this, but I still inspect the files I commit. The final course report and any required AI-use statement should follow the lecturer's submission instructions.
