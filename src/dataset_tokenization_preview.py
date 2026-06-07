# NOTE: Revise for better general code with "Auto" classes.
# https://huggingface.co/docs/transformers/model_doc/auto
from transformers import AutoTokenizer
from datasets import load_dataset, concatenate_datasets, DatasetDict


ASPECTS = ["challenge", "approach", "outcome"]
CHECKPOINT = "google/long-t5-tglobal-base"


tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)


def preprocess_function_with_aspect(examples, aspect):
    inputs = []
    text_target = []
    max_input_length = 4096

    # NOTE: To me, it seems quite ad-hoc for the purpose.
    # Consider incrementing the max_output_length
    max_output_length = 64

    for doc, text_target_aspect in zip(examples['document'], examples[aspect]):
        inputs_X = f"summarize for {aspect}: {doc}"
        inputs.append(inputs_X)
        text_target.append(text_target_aspect)

    model_inputs = tokenizer(
        inputs, padding="longest", truncation=True, max_length=max_input_length
    )
    labels = tokenizer(
        text_target, padding="longest", truncation=True,
        max_length=max_output_length
    )

    model_inputs["labels"] = labels["input_ids"]

    return model_inputs


ACLsum_abstractive = load_dataset("sobamchan/aclsum", "abstractive")
# We save the columns from the original dataset from train partition
# The columns are the same in each partition
columns = ACLsum_abstractive["train"].column_names

# We create the tokenized version
tokenized_ACLsum_abs = DatasetDict({
    k: concatenate_datasets([
        ds.map(
            preprocess_function_with_aspect, fn_kwargs={"aspect": asp},
            batched=True, remove_columns=columns
        )
        for asp in ASPECTS
    ]) for k, ds in ACLsum_abstractive.items()
})

# We shuffle the samples to ensure that the model does not see one aspect
# behind another 
tokenized_ACLsum_abs = tokenized_ACLsum_abs.shuffle(13).shuffle(3)

# This is a DatasetDict of datasets
print(tokenized_ACLsum_abs)
print()

# You can access to each partition with
print(tokenized_ACLsum_abs["train"])
print(tokenized_ACLsum_abs["validation"])
print(tokenized_ACLsum_abs["train"])
print()

# The first 20 decoded tokens of the first 10 inputs from train
# To check that everything was as expected
for i in range(10):
    print(i, "-", tokenizer.decode(tokenized_ACLsum_abs["train"][i]["input_ids"][:20]))

print(columns)