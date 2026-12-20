"""
LingoQA distillation v3: Qwen3-VL-8B (teacher) -> Qwen3-VL-2B (student)

Modes
  sft : fine-tune on ground-truth answers (teacher first, and student baseline)
  kd  : fine-tune the student with  alpha * KL(teacher logits) + (1-alpha) * CE(ground truth)
  eval: generate predictions on val

Tuning
  --tune lora : LoRA on the language model (use for the 8B teacher)
  --tune full : full fine-tune of the language model, vision tower + embeddings frozen (student)

Launch on 3 GPUs:
  # 1) teacher (LoRA)
  accelerate launch --num_processes 3 --multi_gpu kd_v2.py --mode sft --tune lora --model Qwen/Qwen3-VL-8B-Instruct --out runs/teacher_sft --epochs 3 --lr 1e-4 --train_samples 0 --bs 4 --accum 2

  # 2) student KD, full fine-tune
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch --num_processes 3 --multi_gpu kd_v2.py --mode kd --tune full --model Qwen/Qwen3-VL-2B-Instruct --teacher runs/teacher_sft --out runs/student_kd_full --epochs 3 --lr 1e-5 --alpha 0.5 --train_samples 0 --bs 2 --accum 4

  # optional student SFT baseline
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch --num_processes 3 --multi_gpu kd_v2.py --mode sft --tune full --model Qwen/Qwen3-VL-2B-Instruct --out runs/student_sft_full --epochs 3 --lr 1e-5 --train_samples 0 --bs 2 --accum 4
"""
import argparse, json, math, os
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed, gather_object, DistributedDataParallelKwargs
from peft import LoraConfig, get_peft_model
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

LINGOQA_DIR = Path("/home/drive3/LingoQA_Reproducibility")
TRAIN_SCENERY = LINGOQA_DIR / "training" / "scenery" / "train.parquet"
TRAIN_ACTION = LINGOQA_DIR / "training" / "action" / "train.parquet"
VAL_FILE = LINGOQA_DIR / "val.parquet"


# ------------------------------------------------------------------ args
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sft", "kd", "eval"], required=True)
    p.add_argument("--tune", choices=["lora", "full"], default="lora")
    p.add_argument("--model", required=True)
    p.add_argument("--teacher", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4, help="1e-4 for lora, ~1e-5 for full")
    p.add_argument("--bs", type=int, default=2, help="per-GPU batch size")
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--train_samples", type=int, default=0, help="0 = all")
    p.add_argument("--alpha", type=float, default=0.5, help="weight of KD loss")
    p.add_argument("--temp", type=float, default=2.0)
    p.add_argument("--lora_r", type=int, default=64)
    p.add_argument("--img_w", type=int, default=512)  # multiples of 32
    p.add_argument("--img_h", type=int, default=288)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--eval_bs", type=int, default=8)
    p.add_argument("--save_every", type=int, default=500, help="adapter save interval (lora only)")
    p.add_argument("--no_8bit_adam", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# ------------------------------------------------------------------ data
def load_train(n, seed):
    sc = pd.read_parquet(TRAIN_SCENERY); sc["_dataset_type"] = "scenery"
    ac = pd.read_parquet(TRAIN_ACTION); ac["_dataset_type"] = "action"
    df = pd.concat([sc, ac], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df.iloc[:n].copy() if n else df


def load_val():
    val = pd.read_parquet(VAL_FILE)
    return val.groupby(["question_id", "segment_id", "question"], as_index=False).agg(
        {"answer": list, "images": "first"})


def as_list(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return [x]
    return list(x)


def train_paths(row):
    t = row["_dataset_type"]
    out = []
    for name in as_list(row["images"]):
        c = LINGOQA_DIR / "training" / t / str(name)
        if not c.exists():
            parts = Path(str(name)).parts
            c = LINGOQA_DIR / "training" / t / "images" / "train" / parts[-2] / parts[-1]
        if not c.exists():
            raise FileNotFoundError(f"{t}: {name}")
        out.append(str(c))
    return out


def val_paths(row):
    seg = str(row["segment_id"])
    out = []
    for name in as_list(row["images"]):
        c = LINGOQA_DIR / "images" / "val" / seg / Path(str(name)).name
        if not c.exists():
            c = LINGOQA_DIR / str(name)
        if not c.exists():
            raise FileNotFoundError(f"val {seg}: {name}")
        out.append(str(c))
    return out


class QADataset(Dataset):
    def __init__(self, df, train, size):
        self.df, self.train, self.size = df.reset_index(drop=True), train, size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        paths = train_paths(row) if self.train else val_paths(row)
        imgs = [Image.open(p).convert("RGB").resize(self.size, Image.BICUBIC) for p in paths]
        return {
            "images": imgs,
            "question": str(row["question"]),
            "answer": str(row["answer"]) if self.train else "",
            "meta": {"question_id": str(row["question_id"]), "segment_id": str(row["segment_id"]),
                     "question": str(row["question"]),
                     "references": list(row["answer"]) if not self.train else []},
        }


def rfind(seq, sub):
    n = len(sub)
    for i in range(len(seq) - n, -1, -1):
        if seq[i:i + n] == sub:
            return i
    return -1


class Collator:
    def __init__(self, processor, train):
        self.p, self.train = processor, train
        self.marker = processor.tokenizer("<|im_start|>assistant\n", add_special_tokens=False).input_ids

    def __call__(self, batch):
        self.p.tokenizer.padding_side = "right" if self.train else "left"
        texts, imgs = [], []
        for ex in batch:
            content = [{"type": "image"} for _ in ex["images"]] + [{"type": "text", "text": ex["question"]}]
            msgs = [{"role": "user", "content": content}]
            if self.train:
                msgs.append({"role": "assistant", "content": [{"type": "text", "text": ex["answer"]}]})
            t = self.p.apply_chat_template(msgs, tokenize=False, add_generation_prompt=not self.train)
            texts.append(t.rstrip("\n") if self.train else t)
            imgs.extend(ex["images"])
        enc = self.p(text=texts, images=imgs, padding=True, return_tensors="pt")
        if not self.train:
            return enc, [ex["meta"] for ex in batch]
        labels = enc["input_ids"].clone()
        for i in range(labels.size(0)):
            ids = enc["input_ids"][i].tolist()
            k = rfind(ids, self.marker)
            labels[i, : k + len(self.marker)] = -100  # only answer tokens are trained
        labels[enc["attention_mask"] == 0] = -100
        enc["labels"] = labels
        return enc


# ------------------------------------------------------------------ eval
@torch.no_grad()
def evaluate(model, processor, val, acc, out_csv, args):
    model.eval()
    model.config.use_cache = True
    shard = val.iloc[acc.process_index::acc.num_processes]
    dl = DataLoader(QADataset(shard, False, (args.img_w, args.img_h)), batch_size=args.eval_bs,
                    num_workers=4, collate_fn=Collator(processor, False))
    recs = []
    for enc, metas in tqdm(dl, disable=not acc.is_main_process, desc="eval"):
        enc = enc.to(acc.device)
        gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
        gen = gen[:, enc["input_ids"].shape[1]:]
        outs = processor.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        for m, o in zip(metas, outs):
            recs.append({**m, "answer": o.strip(), "references": json.dumps(m["references"])})
    recs = gather_object(recs)
    if acc.is_main_process:
        pd.DataFrame(recs).to_csv(out_csv, index=False)
        print("saved predictions ->", out_csv, "| n =", len(recs))
        print("Score this CSV with the official Lingo-Judge (all references per question).")
    acc.wait_for_everyone()


# ------------------------------------------------------------------ helpers
class AnswerLogits(nn.Module):
    """Run the backbone, then apply lm_head ONLY at answer positions (saves ~10+ GB)."""
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, mask, **batch):
        h = self.m.model(**batch).last_hidden_state[:, :-1][mask]
        return self.m.lm_head(h)


def build_optimizer(params, args):
    if args.tune == "full" and not args.no_8bit_adam:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
        except ImportError:
            print("bitsandbytes not found -> falling back to torch AdamW (more memory). pip install bitsandbytes")
    return torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))


# ------------------------------------------------------------------ main
def main():
    args = get_args()
    acc = Accelerator(
        mixed_precision="bf16", gradient_accumulation_steps=args.accum,
        kwargs_handlers=[DistributedDataParallelKwargs(gradient_as_bucket_view=True)])
    set_seed(args.seed)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(args.model)
    val = load_val()

    train_full = args.mode != "eval" and args.tune == "full"
    # full fine-tune: fp32 master weights (autocast does bf16 compute)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.float32 if train_full else torch.bfloat16)

    if args.mode == "eval":
        model.to(acc.device)
        evaluate(model, processor, val, acc, out / "val_predictions.csv", args)
        return

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.tune == "lora":
        cfg = LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)",
        )
        model = get_peft_model(model, cfg)
        if acc.is_main_process:
            model.print_trainable_parameters()
    else:
        # train the language-model transformer layers only: vision tower, embeddings and (tied) lm_head frozen
        for n, p in model.named_parameters():
            p.requires_grad = ("visual" not in n) and ("embed_tokens" not in n) and ("lm_head" not in n)
        if acc.is_main_process:
            tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            tot = sum(p.numel() for p in model.parameters())
            print(f"full fine-tune: trainable {tr/1e9:.2f}B / {tot/1e9:.2f}B")
        model = AnswerLogits(model)

    teacher = None
    if args.mode == "kd":
        teacher = Qwen3VLForConditionalGeneration.from_pretrained(args.teacher, torch_dtype=torch.bfloat16)
        teacher.to(acc.device).eval().requires_grad_(False)

    train = load_train(args.train_samples, args.seed)
    if acc.is_main_process:
        print("training samples:", len(train))
    dl = DataLoader(QADataset(train, True, (args.img_w, args.img_h)), batch_size=args.bs, shuffle=True,
                    num_workers=6, collate_fn=Collator(processor, True), drop_last=True, persistent_workers=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = build_optimizer(params, args)
    model, opt, dl = acc.prepare(model, opt, dl)

    total = args.epochs * math.ceil(len(dl) / args.accum)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    step = 0
    for epoch in range(args.epochs):
        model.train()
        bar = tqdm(dl, disable=not acc.is_main_process, desc=f"epoch {epoch + 1}/{args.epochs}")
        for batch in bar:
            with acc.accumulate(model):
                labels = batch.pop("labels")
                tgt = labels[:, 1:]
                mask = tgt != -100
                if args.tune == "full":
                    s = model(mask=mask, **batch).float()                      # [N, V] answer positions only
                else:
                    s = model(**batch).logits[:, :-1][mask].float()
                ce = F.cross_entropy(s, tgt[mask])
                loss, kd = ce, torch.zeros((), device=s.device)
                if teacher is not None:
                    with torch.no_grad():
                        h = teacher.model(**batch).last_hidden_state[:, :-1][mask]
                        t = teacher.lm_head(h).float()
                    V = min(s.size(-1), t.size(-1))
                    T = args.temp
                    kd = F.kl_div(F.log_softmax(s[:, :V] / T, -1), F.softmax(t[:, :V] / T, -1),
                                  reduction="batchmean") * T * T
                    loss = args.alpha * kd + (1 - args.alpha) * ce
                acc.backward(loss)
                if acc.sync_gradients:
                    acc.clip_grad_norm_(params, 1.0)
                opt.step()
                if acc.sync_gradients:
                    sched.step(); step += 1
                opt.zero_grad(set_to_none=True)
            bar.set_postfix(ce=f"{ce.item():.3f}", kd=f"{kd.item():.3f}", lr=f"{sched.get_last_lr()[0]:.1e}")
            if args.tune == "lora" and acc.sync_gradients and step % args.save_every == 0 and acc.is_main_process:
                acc.unwrap_model(model).save_pretrained(out / f"adapter_step{step}")

        # full fine-tune: per-epoch safety checkpoint (bf16 copy of weights; training model stays fp32)
        if args.tune == "full" and acc.is_main_process:
            ck = out / f"epoch{epoch + 1}"
            ck.mkdir(exist_ok=True)
            inner = acc.unwrap_model(model).m
            sd = {k: v.to(torch.bfloat16) for k, v in inner.state_dict().items()}
            inner.save_pretrained(ck, state_dict=sd, safe_serialization=True)
            processor.save_pretrained(ck)

    acc.wait_for_everyone()
    final = acc.unwrap_model(model)
    if args.tune == "lora":
        final = final.merge_and_unload()
    else:
        final = final.m.to(torch.bfloat16)
    final.gradient_checkpointing_disable()
    if acc.is_main_process:
        final.save_pretrained(out, safe_serialization=True)
        processor.save_pretrained(out)
        print("saved final model ->", out)
    acc.wait_for_everyone()
    evaluate(final, processor, val, acc, out / "val_predictions.csv", args)


if __name__ == "__main__":
    main()
