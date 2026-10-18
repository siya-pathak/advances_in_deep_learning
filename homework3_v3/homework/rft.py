from peft import LoraConfig, get_peft_model
from transformers import Trainer, TrainingArguments

from .base_llm import BaseLLM
from .data import Dataset
from .sft import TokenizedDataset, test_model


def format_rft_example(prompt: str, answer: float, reasoning: str) -> dict[str, str]:
    # The reasoning text (ending in <answer>...</answer>) is the training target
    return {"question": prompt, "answer": reasoning}


def load() -> BaseLLM:
    from pathlib import Path

    from peft import PeftModel

    model_name = "rft_model"
    model_path = Path(__file__).parent / model_name

    llm = BaseLLM()
    llm.model = PeftModel.from_pretrained(llm.model, model_path).to(llm.device)
    llm.model.eval()

    return llm


def train_model(
    output_dir: str,
    **kwargs,
):
    base_model = BaseLLM()
    peft_config = LoraConfig(
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
        r=24,
        lora_alpha=120,
    )
    model = get_peft_model(base_model.model, peft_config)
    model.enable_input_require_grads()

    defaults = dict(
        output_dir=output_dir,
        logging_dir=output_dir,
        report_to="tensorboard",
        gradient_checkpointing=True,
        learning_rate=2e-4,
        num_train_epochs=5,
        per_device_train_batch_size=32,
        logging_steps=10,
        save_strategy="no",
    )
    defaults.update(kwargs)
    args = TrainingArguments(**defaults)

    train_data = TokenizedDataset(base_model.tokenizer, Dataset("rft"), format_rft_example)
    trainer = Trainer(model=model, args=args, train_dataset=train_data)
    trainer.train()
    trainer.save_model(output_dir)
    test_model(output_dir)


if __name__ == "__main__":
    from fire import Fire

    Fire({"train": train_model, "test": test_model, "load": load})