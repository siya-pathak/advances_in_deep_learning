from pathlib import Path

import fire
from matplotlib import pyplot as plt

from .generate_qa import draw_detections, extract_frame_info, extract_kart_objects, extract_track_info


def generate_caption(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate caption for a specific view.
    """
    # 1. Ego car
    # {kart_name} is the ego car.

    # 2. Counting
    # There are {num_karts} karts in the scenario.

    # 3. Track name
    # The track is {track_name}.

    # 4. Relative position
    # {kart_name} is {position} of the ego car.

    captions = []
    karts = extract_kart_objects(info_path, view_index, img_width, img_height)
    track_name = extract_track_info(info_path)

    # Find the ego kart
    ego = None
    for kart in karts:
        if kart["is_center_kart"]:
            ego = kart
            break

    if ego is not None:
        ego_x, ego_y = ego["center"]

        # 1. Ego car
        captions.append(f"{ego['kart_name']} is the ego car.")

        # 4. Relative position of every other kart
        for kart in karts:
            if kart["is_center_kart"]:
                continue

            kart_x, kart_y = kart["center"]
            left_or_right = "right" if kart_x > ego_x else "left"
            front_or_behind = "front" if kart_y < ego_y else "back"

            position = f"{front_or_behind} and {left_or_right}"
            captions.append(f"{kart['kart_name']} is {position} of the ego car.")

    # 2. Counting
    captions.append(f"There are {len(karts)} karts in the scenario.")

    # 3. Track name
    captions.append(f"The track is {track_name}.")

    return captions
    


def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_captions.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""
def generate_dataset(dataset_dir: str):
    import json
    import os

    input_path = Path(dataset_dir)
    split = input_path.name

    names = set(os.listdir(input_path))
    info_files = sorted(n for n in names if n.endswith("_info.json"))
    print(f"Found {len(info_files)} info files in {dataset_dir}.", flush=True)

    all_caption_data = []
    for idx, info_name in enumerate(info_files):
        base_name = info_name.replace("_info.json", "")
        info_path = str(input_path / info_name)
        for view_index in range(10):
            img_name = f"{base_name}_{view_index:02d}_im.jpg"
            if img_name not in names:
                continue
            for caption in generate_caption(info_path, view_index):
                all_caption_data.append({
                    "image_file": f"{split}/{img_name}",
                    "caption": caption,
                })
        if idx % 250 == 0:
            print(f"{idx}/{len(info_files)}", flush=True)

    output_file = input_path / f"{split}_captions.json"
    with open(output_file, "w") as f:
        json.dump(all_caption_data, f)
    print(f"Saved {len(all_caption_data)} captions to {output_file}", flush=True)

def main():
    fire.Fire({"check": check_caption, "generate": generate_dataset})


if __name__ == "__main__":
    main()
