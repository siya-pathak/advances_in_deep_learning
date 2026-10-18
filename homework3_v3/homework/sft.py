from .base_llm import BaseLLM
from .data import Dataset, benchmark

def load() -> BaseLLM:
    from pathlib import Path

    from peft import PeftModel

    model_name = "sft_model"
    model_path = Path(__file__).parent / model_name

    llm = BaseLLM()
    llm.model = PeftModel.from_pretrained(llm.model, model_path).to(llm.device)
    llm.model.eval()

    return llm


def tokenize(tokenizer, question: str, answer: str):
    """
    Tokenize a data element.
    We first append the <EOS> token to the question / answer pair.
    Then we tokenize and construct the ground truth `labels`.
    `labels[i] == -100` for the question or masked out parts, since we only want to supervise
    the answer.
    """
    full_text = f"{question} {answer}{tokenizer.eos_token}"
    #Right padding means pad tokens go after the real text. 
    #That’s the standard choice for training causal LMs. (Left padding is usually for batched generation, 
    #where you want the real text to end right next to where the model starts generating.)
    tokenizer.padding_side = "right"
    tokenizer.pad_token = tokenizer.eos_token
    full = tokenizer(full_text, padding="max_length", truncation=True, max_length=128)
    #You also get an attention_mask: 1 for real tokens, 0 for padding.
    input_ids = full["input_ids"]
    question_len = len(tokenizer(question)["input_ids"])

    # Create labels: mask out the prompt part
    #we don't supervise on the questions_len
    labels = [-100] * question_len + input_ids[question_len:]

    # 6. Also mask the padding. attention_mask == 0 marks padding positions.
    #    The real EOS has mask 1, so its label survives and the model
    #    is trained to predict it.
    for i in range(len(labels)):
        if full["attention_mask"][i] == 0:
            labels[i] = -100
    #has input_ids, attention_mask, labels
    full["labels"] = labels
    return full


def format_example(prompt: str, answer: str) -> dict[str, str]:
    """
    Construct a question / answer pair. Consider rounding the answer to make it easier for the LLM.
    """
    messages = {"question": prompt, "answer": f"<answer>{round(float(answer), 3)}</answer>"}
    return messages
    


class TokenizedDataset:
    def __init__(self, tokenizer, data: Dataset, format_fn):
        """
        Use the
        - BaseLLM.tokenizer
        - Dataset
        - format_fn which converts a data element into a dict with entries
          - question: str
          - answer: str
        """
        self.format_fn = format_fn
        self.tokenizer = tokenizer
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        formated_data = self.format_fn(*self.data[idx])
        return tokenize(self.tokenizer, **formated_data)


def train_model(
    output_dir: str,
    **kwargs,
):  
    from peft import LoraConfig, get_peft_model
    from transformers import TrainingArguments
    from transformers import Trainer

    base_model = BaseLLM()
    peft_config = LoraConfig(
      target_modules="all-linear", 
      bias="none", #frozen layers have learned sufficient bias terms
      task_type="CAUSAL_LM",
      r=8,
      lora_alpha=40,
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
    train_data = TokenizedDataset(base_model.tokenizer, Dataset("train"), format_example)
    trainer = Trainer(model=model, args=args, train_dataset=train_data)
    trainer.train()
    trainer.save_model(output_dir)
    test_model(output_dir)


def test_model(ckpt_path: str):
    testset = Dataset("valid")
    llm = BaseLLM()

    # Load the model with LoRA adapters
    from peft import PeftModel

    llm.model = PeftModel.from_pretrained(llm.model, ckpt_path).to(llm.device)

    benchmark_result = benchmark(llm, testset, 100)
    print(f"{benchmark_result.accuracy=}  {benchmark_result.answer_rate=}")


if __name__ == "__main__":
    from fire import Fire

    Fire({"train": train_model, "test": test_model, "load": load})
