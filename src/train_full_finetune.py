import os

import numpy as np
from huggingface_hub import login
from datasets import load_dataset, concatenate_datasets
#from transformers import BartForConditionalGeneration, BartTokenizer
from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers import DataCollatorForSeq2Seq
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
import evaluate


login(token=os.environ["HF_TOKEN"])

print("Connecté à Hugging Face")

def preprocess_function_separating_aspects(examples):
    inputs = []
    text_target = []
    aspects = ["challenge", "approach", "outcome"]

    for aspect in aspects:
        #change the prefix to be put in model_inputs to indicate the model what is wanted
        prefix = "summarize for " + aspect + ": "
        for doc, target_aspect, text_target_aspect in zip(examples['document'], examples['aspect'], examples[aspect]):
            #finds the corresponding summary then adds it in text_target
            if target_aspect == aspect:
                inputs_X = prefix + doc
                inputs.append(inputs_X)
                text_target.append(text_target_aspect)


    model_inputs = tokenizer(inputs, max_length=1024, truncation=True)

    labels = tokenizer(text_target=text_target, max_length=64, truncation=True)

    model_inputs["labels"] = labels["input_ids"]
    print(len(model_inputs["input_ids"]))


    return model_inputs


#adds a column to ACLsum dataset indicating the aspect (lenght of the dataset is multiplied by number of aspects)
#created so map function gets the expected number of arguments
def duplicate_for_each_aspect(dataset,aspects):
    datasets = []

    for aspect in aspects:
        dataset_with_aspect = dataset.add_column("aspect", [aspect] * len(dataset))
        datasets.append(dataset_with_aspect)
    
    duplicated_dataset = concatenate_datasets(datasets)
    
    return duplicated_dataset


#computes ROUGE, BLEU and BERTscore metrics of a model
#eval_pred is a tuple (results of the model, results expected)
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    rouge_score = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer = True)
    bleu_score = bleu.compute(predictions=decoded_preds, references=decoded_labels)
    BERT_score = bertscore.compute(predictions=decoded_preds, references=decoded_labels, lang = 'en')

    prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in predictions]
    rouge_score["gen_len"] = np.mean(prediction_lens)
    
    BERT_score['precision'] = round(np.mean(BERT_score['precision']),4)
    BERT_score['recall'] = round(np.mean(BERT_score['recall']),4)
    BERT_score['f1'] = round(np.mean(BERT_score['f1']),4)

    #results is a single dict with all the metrics and the values for the model measured
    results = {**{k: round(np.mean(v), 4) for k, v in rouge_score.items()}, 
               **{k: round(np.mean(v), 4) for k, v in bleu_score.items()},
               **BERT_score}

    return results


#checkpoint = "facebook/bart-large"
checkpoint = "t5-large"
#tokenizer = BartTokenizer.from_pretrained(checkpoint)
tokenizer = T5Tokenizer.from_pretrained(checkpoint)


##############################
#preparation of the dataset
##############################
aspects = ["challenge", "approach", "outcome"]


#loading of ACLsum dataset splits : train/test/validation
ACLsum_abstractive_train = load_dataset("sobamchan/aclsum", "abstractive", split="train")
ACLsum_abstractive_validation = load_dataset("sobamchan/aclsum", "abstractive", split="validation")
ACLsum_abstractive_test = load_dataset("sobamchan/aclsum", "abstractive", split="test")

#duplicating the datasets to fit our conditional model goal
ACLsum_abstractive_train = duplicate_for_each_aspect(ACLsum_abstractive_train,aspects)
ACLsum_abstractive_validation = duplicate_for_each_aspect(ACLsum_abstractive_validation,aspects)
ACLsum_abstractive_test = duplicate_for_each_aspect(ACLsum_abstractive_test,aspects)

#tokenization of the created datasets
tokenized_ACLsum_train = ACLsum_abstractive_train.map(preprocess_function_separating_aspects, batched=True)
tokenized_ACLsum_validation = ACLsum_abstractive_validation.map(preprocess_function_separating_aspects, batched=True)
tokenized_ACLsum_test = ACLsum_abstractive_test.map(preprocess_function_separating_aspects, batched=True)



#loading or ROUGE, BLEU and BERTscore metrics used during training and final evaluation
rouge = evaluate.load("rouge")
bleu = evaluate.load("bleu")
bertscore = evaluate.load("bertscore")



data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=checkpoint)



#model = BartForConditionalGeneration.from_pretrained(checkpoint)
model = T5ForConditionalGeneration.from_pretrained(checkpoint)



training_args = Seq2SeqTrainingArguments(
    #output_dir="BART_ACLsum_all_aspects",
    output_dir="T5_ACLsum_all_aspects",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=1,# =16 for BART, =1 for T5
    per_device_eval_batch_size=1,# =16 for BART, =1 for T5
    gradient_accumulation_steps=16,#only when training T5
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=4,
    predict_with_generate=True,
    fp16=True, #change to bf16=True for XPU
    push_to_hub=True,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ACLsum_train,
    eval_dataset=tokenized_ACLsum_test,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

##########
#evaluation in prediction mode
###########


#predictions from test split (never seen by the model) for the final evaluation
test_output = trainer.predict(tokenized_ACLsum_test)
eval_preds = (test_output.predictions, test_output.label_ids)


metrics_prediction_mode = compute_metrics(eval_preds)
print("final evaluation : \n")
print(metrics_prediction_mode)


trainer.push_to_hub()

"""
results :
BART_ACLsum_all_aspects :
final evaluation : 

{'rouge1': np.float64(0.2731), 'rouge2': np.float64(0.0924), 'rougeL': np.float64(0.2274), 'rougeLsum': np.float64(0.2276), 'gen_len': np.float64(21.0), 'bleu': np.float64(0.0474), 'precisions': np.float64(0.1196), 'brevity_penalty': np.float64(0.5357), 'length_ratio': np.float64(0.6157), 'translation_length': np.float64(4348.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8775), 'recall': np.float64(0.8664), 'f1': np.float64(0.8718), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

T5_ACLsum_all_aspects : 
final evaluation : 

{'rouge1': np.float64(0.1966), 'rouge2': np.float64(0.0527), 'rougeL': np.float64(0.1539), 'rougeLsum': np.float64(0.1544), 'gen_len': np.float64(20.0), 'bleu': np.float64(0.0225), 'precisions': np.float64(0.0794), 'brevity_penalty': np.float64(0.5477), 'length_ratio': np.float64(0.6242), 'translation_length': np.float64(4408.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8598), 'recall': np.float64(0.8528), 'f1': np.float64(0.8562), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

"""