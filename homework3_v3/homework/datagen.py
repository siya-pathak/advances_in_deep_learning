import json
from pathlib import Path

from .cot import CoTModel
from .data import Dataset, is_answer_valid


def generate_dataset(output_json: str, oversample: int = 10, temperature: float = 0.6):
    cot_model = CoTModel() 
    train_data = Dataset("train") 
    questions = [item[0] for item in train_data]
    prompts = [cot_model.format_prompt(q) for q in questions]
    generations = cot_model.batched_generate(
        prompts, num_return_sequences=oversample, temperature=temperature
    )

    results = []
    for item, candidates in zip(train_data, generations):
        question, correct_answer = item[0], item[1]
        for cand in candidates:
            answer = cot_model.parse_answer(cand)
            if is_answer_valid(answer, correct_answer):
                results.append([question, correct_answer, cand])
                break  # keep one correct sample per question; skip if none are correct, per assignment requirmeent

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w") as f:
        json.dump(results, f)

    print(f"Saved {len(results)}/{len(train_data)} examples to {output_json}")


if __name__ == "__main__":
    from fire import Fire

    Fire(generate_dataset)