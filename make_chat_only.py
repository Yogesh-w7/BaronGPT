from datasets import load_dataset
from tqdm import tqdm

print("Loading datasets...")

# Persona (chat)
persona = load_dataset(
    "google/Synthetic-Persona-Chat",
    split="train[:20000]"
)

# SmolTalk (chat)
smoltalk = load_dataset(
    "HuggingFaceTB/smoltalk",
    "all",
    split="train[:30000]"
)

print("Datasets loaded.")


OUT = "chat_only.txt"


bad_words = [
    "write a story",
    "create a list",
    "generate",
    "classify",
    "explain",
    "instruction",
    "task",
    "essay",
]


def bad(t):
    t = t.lower()
    return any(b in t for b in bad_words)


pairs = []


# =====================
# Persona Chat
# =====================
print("Processing Persona...")

for ex in tqdm(persona):

    if "messages" in ex:

        last_user = None

        for m in ex["messages"]:

            role = m["role"]
            text = m["content"].strip()

            if not text:
                continue

            if role == "user":
                last_user = text

            elif role == "assistant" and last_user:

                if not bad(last_user) and not bad(text):
                    pairs.append((last_user, text))

                last_user = None


# =====================
# SmolTalk
# =====================
print("Processing SmolTalk...")

for ex in tqdm(smoltalk):

    last_user = None

    for m in ex["messages"]:

        role = m["role"]
        text = m["content"].strip()

        if not text:
            continue

        if role == "user":
            last_user = text

        elif role == "assistant" and last_user:

            if not bad(last_user) and not bad(text):
                pairs.append((last_user, text))

            last_user = None


# =====================
# SAVE
# =====================
print("Saving...")

with open(OUT, "w", encoding="utf-8") as f:

    for u, a in pairs:

        f.write(f"<|user|>\n{u}\n\n")
        f.write(f"<|assistant|>\n{a}\n\n")


print("Total chat pairs:", len(pairs))
print("Saved to:", OUT)
