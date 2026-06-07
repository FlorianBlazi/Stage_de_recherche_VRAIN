"""from datasets import load_dataset, concatenate_datasets

def duplicate_for_each_aspect(dataset,aspects):
    datasets = []

    for aspect in aspects:
        dataset_with_aspect = dataset.add_column("aspect", [aspect] * len(dataset))
        datasets.append(dataset_with_aspect)
    
    duplicated_dataset = concatenate_datasets(datasets)
    
    return duplicated_dataset

aspects = ["challenge", "approach", "outcome"]

ACLsum_abstractive = load_dataset("sobamchan/aclsum", "abstractive", split="train")

ACLsum_abstractive = duplicate_for_each_aspect(ACLsum_abstractive,aspects)

ACLsum_abstractive = ACLsum_abstractive.train_test_split(test_size=0.2)

inputs_X = ["prefix : " + doc['document'] for doc in ACLsum_abstractive['train'] if doc['aspect'] == "challenge"]

print(inputs_X[0])"""


from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from datasets import load_dataset, concatenate_datasets


"""
documents :

train :
Longueur moyenne : 1167.01
Longueur maximale : 3290

validation :
Longueur moyenne : 1213.94
Longueur maximale : 2620

test :
Longueur moyenne : 1135.11
Longueur maximale : 2202
"""

"""train :
challenge :
Longueur moyenne : 29.51
Longueur maximale : 42

approach :
Longueur moyenne : 30.47
Longueur maximale : 45

outcome :
Longueur moyenne : 29.25
Longueur maximale : 44


validation :
challenge :
Longueur moyenne : 29.58
Longueur maximale : 40

approach :
Longueur moyenne : 30.7
Longueur maximale : 44

outcome :
Longueur moyenne : 30.14
Longueur maximale : 40


test :
challenge :
Longueur moyenne : 29.99
Longueur maximale : 41

approach :
Longueur moyenne : 30.41
Longueur maximale : 43

outcome :
Longueur moyenne : 29.45
Longueur maximale : 40

"""
ACLsum_abstractive_train = load_dataset("sobamchan/aclsum", "abstractive", split="test")
checkpoint = "allenai/led-base-16384"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
lengths = [len(tokenizer(doc)["input_ids"]) for doc in ACLsum_abstractive_train["outcome"]]
print(f"Longueur moyenne : {sum(lengths) / len(lengths)}")
print(f"Longueur maximale : {max(lengths)}")