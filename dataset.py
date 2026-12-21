# dataset.py
from datasets import load_dataset


# Load TinyStories in streaming mode (no RAM overflow)
ds = load_dataset(
    "roneneldan/TinyStories",
    split="train",
    streaming=True
)

# Maximum number of stories to save
MAX_STORIES = 500_000   # change later if needed


with open("data.txt", "w", encoding="utf-8") as f:

    for i, ex in enumerate(ds):

        # Write story
        f.write(ex["text"].strip() + "\n")

        # Stop exactly at MAX_STORIES
        if i + 1 >= MAX_STORIES:
            break


print(f"Done. Saved {MAX_STORIES} stories to data.txt")
