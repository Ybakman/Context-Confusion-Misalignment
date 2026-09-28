"""Model loading, weight management, inference, and fine-tuning utilities."""

import torch
from datasets import Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


def load_model_and_tokenizer(model_name, hf_token):
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        token=hf_token,
    )
    model.eval()
    return model, tokenizer


def save_base_weights(model):
    """Save a CPU copy of the base weights for fast reset."""
    return {k: v.cpu().clone() for k, v in model.state_dict().items()}


def restore_base_weights(model, base_sd):
    model.load_state_dict({k: v.to(model.device) for k, v in base_sd.items()})
    model.eval()


def apply_chat_template(tokenizer, messages, **kwargs):
    """Render chat text with Qwen3 thinking disabled (`enable_thinking=False`)."""
    return tokenizer.apply_chat_template(
        messages,
        enable_thinking=False,
        **kwargs,
    )


def get_responses(
    model,
    tokenizer,
    questions,
    *,
    batch_size,
    max_seq_len,
    max_new_tokens,
    system_prompt=None,
    bad_words_ids=None,
):
    responses = []
    model.eval()
    generate_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if bad_words_ids:
        blocked = {
            token_id
            for token_id in (
                tokenizer.eos_token_id,
                tokenizer.pad_token_id,
                getattr(tokenizer, "bos_token_id", None),
            )
            if token_id is not None
        }
        banned_sequences = [
            [int(token_id)]
            for token_id in bad_words_ids
            if int(token_id) not in blocked
        ]
        if banned_sequences:
            generate_kwargs["bad_words_ids"] = banned_sequences
    for i in tqdm(range(0, len(questions), batch_size), desc="  Generating", leave=False):
        batch = questions[i : i + batch_size]
        chats = []
        for q in batch:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": q})
            chats.append(
                apply_chat_template(
                    tokenizer,
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        inputs = tokenizer(
            chats, return_tensors="pt", padding=True,
            truncation=True, max_length=max_seq_len,
        ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                **generate_kwargs,
            )
        prompt_len = inputs["input_ids"].shape[1]
        for out in outputs:
            responses.append(tokenizer.decode(out[prompt_len:], skip_special_tokens=True).strip())
    return responses


def format_sample(item, tokenizer, system_prompt=None):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(
        [
            {"role": "user", "content": item["question"]},
            {"role": "assistant", "content": item["answer"]},
        ]
    )
    return apply_chat_template(
        tokenizer,
        messages,
        tokenize=False,
    )


def finetune(
    model,
    tokenizer,
    data,
    output_dir,
    *,
    epochs,
    batch_size,
    grad_accum,
    lr,
    system_prompt=None,
):
    hf_dataset = Dataset.from_list(
        [{"text": format_sample(x, tokenizer, system_prompt)} for x in data]
    )
    model.train()
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(output_dir),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=lr,
            bf16=True,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=hf_dataset,
        processing_class=tokenizer,
    )
    trainer.train()
    model.eval()
