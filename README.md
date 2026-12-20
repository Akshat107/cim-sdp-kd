[README.md](https://github.com/user-attachments/files/36613356/README.md)
# LingoQA Knowledge Distillation: Qwen3-VL-8B (teacher) to Qwen3-VL-2B (student)

Senior Design Project 2026-27, KLE Technological University, Department of Electronics and Communication Engineering (CIM Lab review).

Project title: Knowledge Distillation Recipes for Efficient Vision-Language Models
Team: Akshat Kumar, Pranav Nagenatti, Khushi Tavakari
Guides: Dr. Nalini C. Iyer and Prof. Preeti S. Pillai

## 1. What this code does

One script, `kd_v2.py`, runs every experiment through three modes:

| Mode | Purpose |
|---|---|
| `--mode sft` | Fine-tune on ground-truth LingoQA answers (teacher with LoRA, or the student baseline with full fine-tuning) |
| `--mode kd` | Fine-tune the student with `alpha * T^2 * KL(teacher || student) + (1 - alpha) * CE(ground truth)` |
| `--mode eval` | Generate answers for the validation questions with no training (zero-shot scores) |

Every mode writes `val_predictions.csv`. The official Lingo-Judge is run on that file separately; the script does not compute Lingo-Judge scores itself.

## 2. Experimental setup used for the reported results

| Item | Value |
|---|---|
| GPUs | 3 x NVIDIA RTX 6000 Ada Generation, 48 GB each |
| Launcher | Hugging Face Accelerate, 3-process data parallel (`--multi_gpu`) |
| Precision | bf16 autocast; fp32 master weights for the full fine-tune |
| Training data | LingoQA `scenery` + `action` train sets, combined and shuffled (68,000 samples) |
| Evaluation | LingoQA validation questions (500 in our evaluation), greedy decoding, 64 new tokens, official Lingo-Judge |
| Frames | resized to 512 x 288 (multiples of 32) |
| Seed | 42 |
| Effective batch | 24 in both stages (teacher 4 x 2 x 3 GPUs, student 1 x 8 x 3 GPUs) |

## 3. Software requirements

The code is Python only. There are no C/C++ header files to include; everything is imported as Python packages.

Imports used by `kd_v2.py`:

| Package | Used for |
|---|---|
| `torch` (PyTorch, CUDA build) | model, losses, bf16 autocast |
| `transformers` | `AutoProcessor`, `Qwen3VLForConditionalGeneration` (needs a release that includes Qwen3-VL) |
| `accelerate` | multi-GPU launch, gradient accumulation, mixed precision |
| `peft` | LoRA for the teacher |
| `bitsandbytes` | 8-bit AdamW for the student (optional; the script falls back to `torch.optim.AdamW` with a printed warning) |
| `pandas`, `pyarrow` | reading the `.parquet` annotation files |
| `pillow` | loading and resizing frames |
| `tqdm` | progress bars |

Python standard library: `argparse`, `json`, `math`, `os`, `pathlib`.

### Library versions

Fill the table from the machine that produced the results. Run this on the training machine and paste the output:

```bash
python - <<'PY'
import sys, torch, transformers, accelerate, peft, pandas, PIL
print("python", sys.version.split()[0])
for m in (torch, transformers, accelerate, peft, pandas, PIL):
    print(m.__name__, m.__version__)
try:
    import bitsandbytes; print("bitsandbytes", bitsandbytes.__version__)
except Exception as e:
    print("bitsandbytes not installed", e)
print("cuda", torch.version.cuda, "| gpus", torch.cuda.device_count())
PY
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
pip freeze > requirements_frozen.txt
```

| Component | Version used |
|---|---|
| Python | ______ |
| PyTorch / CUDA | ______ |
| transformers | ______ |
| accelerate | ______ |
| peft | ______ |
| bitsandbytes | ______ |
| pandas / pyarrow / pillow | ______ |
| NVIDIA driver | ______ |
| OS | ______ |

## 4. Installation

```bash
python -m venv kd_env && source kd_env/bin/activate
# install the PyTorch build that matches your CUDA driver (see pytorch.org), then:
pip install transformers accelerate peft bitsandbytes pandas pyarrow pillow tqdm
# or, to reproduce exactly:  pip install -r requirements_frozen.txt
accelerate config   # or pass --num_processes 3 --multi_gpu on the command line as below
```

The base models download from Hugging Face on first use: `Qwen/Qwen3-VL-8B-Instruct` and `Qwen/Qwen3-VL-2B-Instruct`. This needs internet access and enough disk space for both; or download them beforehand and pass the local folder to `--model`.

## 5. Dataset layout expected by the code

The dataset root is hard-coded in `kd_v2.py` (top of file):

```python
LINGOQA_DIR = Path("/home/drive3/LingoQA_Reproducibility")
```

Change it if the data lives elsewhere. Expected structure:

```
LingoQA_Reproducibility/
  training/
    scenery/train.parquet        + frame images (under training/scenery/...)
    action/train.parquet         + frame images (under training/action/...)
  val.parquet
  images/val/<segment_id>/<frame files>
```

## 6. Files produced

| Path | Contents |
|---|---|
| `<out>/` | final merged model (bf16) and processor |
| `<out>/val_predictions.csv` | columns `question_id, segment_id, question, references (JSON list), answer` |
| `<out>/epoch1..3/` | per-epoch bf16 checkpoints (full fine-tune only) |
| `<out>/adapter_step<N>/` | LoRA adapter every `--save_every` steps (LoRA only) |

## 7. Arguments

| Argument | Default | Meaning |
|---|---|---|
| `--mode` | required | `sft`, `kd` or `eval` |
| `--tune` | `lora` | `lora` (language model, teacher) or `full` (language-model layers; vision tower, token embeddings and tied output head frozen) |
| `--model` | required | model name or path |
| `--teacher` | none | path to the fine-tuned teacher (kd mode) |
| `--out` | required | output folder |
| `--epochs` | 3 | epochs |
| `--lr` | 1e-4 | learning rate (1e-4 LoRA, 1e-5 full) |
| `--bs` / `--accum` | 2 / 4 | per-GPU batch size / gradient accumulation steps |
| `--train_samples` | 0 | 0 = all 68,000 samples; set a small number for a quick test |
| `--alpha` | 0.5 | weight of the KD loss |
| `--temp` | 2.0 | distillation temperature T |
| `--lora_r` | 64 | LoRA rank (alpha = 2 x rank = 128, dropout 0.05) |
| `--img_w` / `--img_h` | 512 / 288 | frame size, multiples of 32 |
| `--max_new_tokens` | 64 | answer length limit at evaluation |
| `--eval_bs` | 8 | evaluation batch size per GPU |
| `--save_every` | 500 | LoRA adapter save interval |
| `--no_8bit_adam` | off | use torch AdamW instead of 8-bit AdamW in full mode |
| `--seed` | 42 | random seed |

## 8. How to run

See the separate Execution Document for the copy-and-paste commands. In short: (1) teacher SFT with LoRA, (2) student SFT baseline, (3) student KD, (4) score each `val_predictions.csv` with Lingo-Judge.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| CUDA out of memory | prefix the command with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`; use `--bs 1 --accum 8`; make sure bitsandbytes is installed |
| `bitsandbytes not found` message | `pip install bitsandbytes` (training still runs without it but uses more memory) |
| `FileNotFoundError: scenery: ...` | dataset path or layout does not match section 5 |
| Qwen3-VL class not found | upgrade `transformers` to a release that supports Qwen3-VL |
| Teacher not found in kd mode | run the teacher stage first so `runs/teacher_sft` exists, and pass it with `--teacher` |
