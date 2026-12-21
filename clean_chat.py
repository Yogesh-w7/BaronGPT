from tqdm import tqdm

INPUT = "final_mix_chat.txt"
OUTPUT = "clean_chat.txt"


# Patterns we want to remove (bad instruction bias)
bad_patterns = [
    "write a short story about",
    "create a list",
    "classify",
    "explain in detail",
    "write an essay",
    "generate a story",
]


def bad(text):
    t = text.lower()
    return any(p in t for p in bad_patterns)


pairs = []

cur_user = None
cur_ass = None


print("Cleaning dataset...")

with open(INPUT, "r", encoding="utf-8") as f:

    for line in tqdm(f):

        line = line.strip()

        # Detect tags
        if line == "<|user|>":
            cur_user = ""
            cur_ass = None
            continue

        elif line == "<|assistant|>":
            cur_ass = ""
            continue


        # Collect user text
        if cur_user is not None and cur_ass is None:
            cur_user += line + " "

        # Collect assistant text
        elif cur_ass is not None:
            cur_ass += line + " "


        # If both collected → save pair
        if cur_user and cur_ass:

            user = cur_user.strip()
            ass = cur_ass.strip()

            # Filter bad patterns
            if not bad(user) and not bad(ass):

                pairs.append((user, ass))

            cur_user = None
            cur_ass = None


print("Clean pairs:", len(pairs))


# Save clean file
with open(OUTPUT, "w", encoding="utf-8") as out:

    for u, a in pairs:

        out.write(f"<|user|>\n{u}\n\n")
        out.write(f"<|assistant|>\n{a}\n\n")


print("Saved:", OUTPUT)
