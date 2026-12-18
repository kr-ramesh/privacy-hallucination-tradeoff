# Inference code also available under train/
# This code was reformatted using AI for simplicity.
import argparse
import os
import pandas as pd
import torch
from datasets import load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

TITLE_FIELD = "title"
TEXT_FIELD = "content"

# train/data.py bans this token sequence at inference (it decodes to '" Louactive' with GPT-2-style
# tokenizers). It is kept here so these generations match the ones made by train/inference.py.
BAD_WORDS_IDS = [[1, 4768, 5275]]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base_model", required=True, help="Hugging Face name of the base model, e.g. EleutherAI/gpt-neo-125m")
    parser.add_argument("--lora_path", default=None, help="LoRA adapter directory saved by train/train.py; leave out to use the base model")
    parser.add_argument("--dataset", required=True, help="Dataset folder saved with save_to_disk, e.g. datasets/wiki-merged")
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--num_samples", type=int, default=5, help="Generations per title")
    parser.add_argument("--temperature", type=float, default=0.3, help="0 means beam search with 5 beams, as in train/data.py")
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--min_new_tokens", type=int, default=1)
    parser.add_argument("--repetition_penalty", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=8, help="Titles per batch; each title gets num_samples generations")
    parser.add_argument("--max_topics", type=int, default=None, help="Only use the first N titles, for a quick check")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_topics(dataset_path, max_topics=None):
    """One row per title. As in train/data.py, articles with no text are dropped and a repeated title keeps its first row."""
    df = load_from_disk(dataset_path).to_pandas()
    df = df[df[TEXT_FIELD].notna() & (df[TEXT_FIELD].str.len() > 0)]
    df = df.drop_duplicates(subset=TITLE_FIELD, keep="first")
    if max_topics:
        df = df.head(max_topics)
    return df.reset_index(drop=True)


def load_model(base_model, lora_path, device):
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # batched generation with a decoder-only model needs padding on the left

    model = AutoModelForCausalLM.from_pretrained(base_model)
    if lora_path:
        print(f"Applying LoRA adapter from {lora_path}")
        model.load_adapter(lora_path)
    return model.to(device).eval(), tokenizer


def generation_settings(args, tokenizer):
    """The same decoding settings as train/data.py."""
    settings = dict(
        min_new_tokens=args.min_new_tokens,
        max_new_tokens=args.max_new_tokens,
        num_return_sequences=args.num_samples,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        bad_words_ids=BAD_WORDS_IDS,
    )
    if args.temperature == 0:
        settings.update(do_sample=False, num_beams=5)
    else:
        settings.update(do_sample=True, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k)
    return settings


def main():
    args = parse_args()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    topics = load_topics(args.dataset, args.max_topics)
    print(f"{len(topics)} titles from {args.dataset}, {args.num_samples} generations each")
    model, tokenizer = load_model(args.base_model, args.lora_path, device)
    settings = generation_settings(args, tokenizer)

    rows = []
    for start in tqdm(range(0, len(topics), args.batch_size), desc="Generating"):
        batch = topics.iloc[start:start + args.batch_size]
        prompts = batch[TITLE_FIELD].astype(str).tolist()
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            outputs = model.generate(**inputs, **settings)

        # Keep only the new tokens. generate() returns the num_samples generations of a prompt one after another.
        new_tokens = outputs[:, inputs["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for i, text in enumerate(texts):
            topic = batch.iloc[i // args.num_samples]
            row = topic.drop(TEXT_FIELD).to_dict()
            row.update(sample_id=i % args.num_samples, input_prompt=prompts[i // args.num_samples], output_text=text)
            rows.append(row)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_csv)), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output_csv, index=False)
    print(f"Wrote {len(rows)} generations to {args.output_csv}")


if __name__ == "__main__":
    main()
