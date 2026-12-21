# train_tokenizer.py

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

from tokenizers import pre_tokenizers, decoders
from tokenizers.processors import TemplateProcessing


# ================================
# Special Tokens
# ================================

PAD = "[PAD]"
UNK = "[UNK]"
BOS = "[BOS]"
EOS = "[EOS]"


# ================================
# Create Tokenizer
# ================================

tokenizer = Tokenizer(
    BPE(unk_token=UNK)
)


# ================================
# Byte-Level (GPT style)  ✅ FIX
# ================================

tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
    add_prefix_space=True
)

tokenizer.decoder = decoders.ByteLevel()


# ================================
# BOS / EOS Processing
# ================================

tokenizer.post_processor = TemplateProcessing(
    single=f"{BOS} $A {EOS}",
    pair=f"{BOS} $A $B {EOS}",
    special_tokens=[
        (BOS, 2),
        (EOS, 3),
    ],
)


# ================================
# Trainer
# ================================

trainer = BpeTrainer(

    vocab_size=16000,

    min_frequency=2,

    special_tokens=[
        PAD,
        UNK,
        BOS,
        EOS,
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
    ],

    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)


# ================================
# Train
# ================================

tokenizer.train(
    files=["data.txt"],
    trainer=trainer
)


# ================================
# Save
# ================================

tokenizer.save("tokenizer.json")


print("✅ Tokenizer trained and saved successfully")
