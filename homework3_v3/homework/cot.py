from .base_llm import BaseLLM


class CoTModel(BaseLLM):
    def format_prompt(self, question: str) -> str:
        """
        Take a question and convert it into a chat template. The LLM will likely answer much
        better if you provide a chat template. self.tokenizer.apply_chat_template can help here
        """

        messages = [
        {
            "role": "system",
            "content": (
                "You solve unit conversion problems. Think step by step briefly, "
                "then give the final numeric answer inside <answer></answer> tags."
            ),
        },
        {"role": "user", "content": "How many gram are there per 2 kg?"},
        {
            "role": "assistant",
            "content": "1 kg = 1000 g, so 2 kg = 2 * 1000 = 2000 g. <answer>2000</answer>",
        },
        {"role": "user", "content": "How many metres are there per 3 km?"},
        {
            "role": "assistant",
            "content": "1 km = 1000 m, so 3 kg = 2 * 1000 = 3000 m. <answer>3000</answer>",
        },
        
        {"role": "user", "content": question},
        ]


        inputs = self.tokenizer.apply_chat_template(
            messages, 
            add_generation_prompt=True, # Appends the '<|assistant|>' tag at the end
            tokenize=False
        )

        return inputs

def load() -> CoTModel:
    return CoTModel()


def test_model():
    from .data import Dataset, benchmark

    testset = Dataset("valid")
    model = CoTModel()
    benchmark_result = benchmark(model, testset, 100)
    print(f"{benchmark_result.accuracy=}  {benchmark_result.answer_rate=}")


if __name__ == "__main__":
    from fire import Fire

    Fire({"test": test_model, "load": load})
