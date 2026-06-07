import os

import numpy as np
from huggingface_hub import login
from datasets import load_dataset, concatenate_datasets, DatasetDict
#from transformers import BartForConditionalGeneration, BartTokenizer
#from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
#from transformers import LongT5ForConditionalGeneration, T5Tokenizer
from transformers import DataCollatorForSeq2Seq
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from peft import get_peft_model, LoraConfig, TaskType
import evaluate


login(token=os.environ["HF_TOKEN"])

print("Connecté à Hugging Face")

def preprocess_function_separating_aspects(examples):
    inputs = []
    text_target = []
    aspects = ["challenge", "approach", "outcome"]
    max_input_length = 4096
    max_output_length = 64

    for aspect in aspects:
        #change the prefix to be put in model_inputs to indicate the model what is wanted
        prefix = "summarize for " + aspect + ": "
        for doc, target_aspect, text_target_aspect in zip(examples['document'], examples['aspect'], examples[aspect]):
            #finds the corresponding summary then adds it in text_target
            if target_aspect == aspect:
                inputs_X = prefix + doc
                inputs.append(inputs_X)
                text_target.append(text_target_aspect)


    model_inputs = tokenizer(inputs, padding="longest", truncation=True, max_length=max_input_length)

    labels = tokenizer(text_target, padding="longest", truncation=True, max_length=max_output_length)
    #labels["input_ids"] = [[(label if label != tokenizer.pad_token_id else -100) for label in seq]for seq in labels["input_ids"]]
    
    model_inputs["labels"] = labels["input_ids"]


    return model_inputs


def preprocess_function_with_aspect(examples, aspect):
    inputs = []
    text_target = []
    max_input_length = 4096

    # note: To me, it seems quite ad-hoc for the purpose.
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
    predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)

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
#checkpoint = "t5-large"
checkpoint = "allenai/led-base-16384"
#checkpoint = "google/long-t5-tglobal-base"
#tokenizer = BartTokenizer.from_pretrained(checkpoint)
#tokenizer = T5Tokenizer.from_pretrained(checkpoint)
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
#tokenizer = LongT5Tokenizer.from_pretrained(checkpoint)


##############################
#preparation of the dataset
##############################
aspects = ["challenge", "approach", "outcome"]

ACLsum_abstractive = load_dataset("sobamchan/aclsum", "abstractive")
columns = ACLsum_abstractive["train"].column_names

#loading of ACLsum dataset splits : train/test/validation
ACLsum_abstractive_train = load_dataset("sobamchan/aclsum", "abstractive", split="train")
ACLsum_abstractive_validation = load_dataset("sobamchan/aclsum", "abstractive", split="validation")
ACLsum_abstractive_test = load_dataset("sobamchan/aclsum", "abstractive", split="test")

#duplicate the datasets to fit our conditional model goal
ACLsum_abstractive_train = duplicate_for_each_aspect(ACLsum_abstractive_train,aspects)
ACLsum_abstractive_validation = duplicate_for_each_aspect(ACLsum_abstractive_validation,aspects)
ACLsum_abstractive_test = duplicate_for_each_aspect(ACLsum_abstractive_test,aspects)

#tokenization of the created datasets
tokenized_ACLsum_abstractive = DatasetDict({
    k: concatenate_datasets([
        ds.map(
            preprocess_function_with_aspect, fn_kwargs={"aspect": asp},
            batched=True, remove_columns=columns
        )
        for asp in aspects
    ]) for k, ds in ACLsum_abstractive.items()
})

tokenized_ACLsum_train = ACLsum_abstractive_train.map(preprocess_function_separating_aspects, batched=True)
tokenized_ACLsum_validation = ACLsum_abstractive_validation.map(preprocess_function_separating_aspects, batched=True)
tokenized_ACLsum_test = ACLsum_abstractive_test.map(preprocess_function_separating_aspects, batched=True)



#loading or ROUGE, BLEU and BERTscore metrics used during training and final evaluation
rouge = evaluate.load("rouge")
bleu = evaluate.load("bleu")
bertscore = evaluate.load("bertscore")



data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=checkpoint)



#model = BartForConditionalGeneration.from_pretrained(checkpoint)
#model = T5ForConditionalGeneration.from_pretrained(checkpoint)
model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, gradient_checkpointing=True, use_cache=False)
#model = LongT5ForConditionalGeneration.from_pretrained(checkpoint)
#model.config.use_cache = False
#model.gradient_checkpointing_enable()


model.enable_input_require_grads()

#print(list(model.modules()))

#target_modules = ["q", "k", "v", "o"]
target_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]

peft_config = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, 
                         r=8, # Size of the low-rank matrices (rank) 
                         lora_alpha=32, # The alpha parameter for Lora scaling
                         lora_dropout=0.1, # The dropout probability for Lora layers
                         target_modules=target_modules)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()


training_args = Seq2SeqTrainingArguments(
    #output_dir="BART_ACLsum_all_aspects",
    #output_dir="long_T5v2_ACLsum_all_aspects",
    #output_dir="LEDv3_ACLsum_all_aspects",
    output_dir="LoRA_LED_all_aspects",
    eval_strategy="epoch",
    logging_strategy="epoch",
    save_strategy="epoch",
    metric_for_best_model="rougeL",
    load_best_model_at_end=True,
    #learning_rate=2e-5,
    learning_rate=2e-3,#if using LoRA
    per_device_train_batch_size=8,# =16 for BART, =1 for T5
    #per_device_eval_batch_size=1,# =16 for BART, =1 for T5
    #gradient_accumulation_steps=16,#only when training T5
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=5,
    predict_with_generate=True,
    fp16=True, #change to bf16=True for XPU
    generation_max_length = 32,
    generation_num_beams=4,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_ACLsum_abstractive["train"],
    eval_dataset=tokenized_ACLsum_abstractive["validation"],
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

##########
#evaluation in prediction mode
###########


#predictions from test split (never seen by the model) for the final evaluation
test_output = trainer.predict(tokenized_ACLsum_abstractive["test"])
eval_preds = (test_output.predictions, test_output.label_ids)


metrics_prediction_mode = compute_metrics(eval_preds)
print("final evaluation : \n")
print(metrics_prediction_mode)


trainer.push_to_hub()

"""
LED :

final evaluation : 

{'rouge1': np.flosat64(0.2845), 'rouge2': np.float64(0.0877), 'rougeL': np.float64(0.2308), 'rougeLsum': np.float64(0.2305), 'gen_len': np.float64(20.7033), 'bleu': np.float64(0.0458), 'precisions': np.float64(0.1124), 'brevity_penalty': np.float64(0.6429), 'length_ratio': np.float64(0.6936), 'translation_length': np.float64(4898.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8824), 'recall': np.float64(0.8684), 'f1': np.float64(0.8753), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

LED v2 :
final evaluation : 

{'rouge1': np.float64(0.2845), 'rouge2': np.float64(0.0873), 'rougeL': np.float64(0.2305), 'rougeLsum': np.float64(0.2301), 'gen_len': np.float64(20.6767), 'bleu': np.float64(0.0452), 'precisions': np.float64(0.1101), 'brevity_penalty': np.float64(0.6455), 'length_ratio': np.float64(0.6956), 'translation_length': np.float64(4912.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8834), 'recall': np.float64(0.869), 'f1': np.float64(0.8761), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

new LED :
final evaluation : 

{'rouge1': np.float64(0.3537), 'rouge2': np.float64(0.143), 'rougeL': np.float64(0.297), 'rougeLsum': np.float64(0.2963), 'gen_len': np.float64(20.9033), 'bleu': np.float64(0.0675), 'precisions': np.float64(0.1559), 'brevity_penalty': np.float64(0.6296), 'length_ratio': np.float64(0.6837), 'translation_length': np.float64(4828.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8922), 'recall': np.float64(0.8771), 'f1': np.float64(0.8845), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

LED 04/07 :
final evaluation : 

{'rouge1': np.float64(0.3585), 'rouge2': np.float64(0.1474), 'rougeL': np.float64(0.3015), 'rougeLsum': np.float64(0.3014), 'gen_len': np.float64(20.92), 'bleu': np.float64(0.0666), 'precisions': np.float64(0.1559), 'brevity_penalty': np.float64(0.6305), 'length_ratio': np.float64(0.6844), 'translation_length': np.float64(4833.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.893), 'recall': np.float64(0.8777), 'f1': np.float64(0.8852), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

Long T5 07/07 :
final evaluation : 

{'rouge1': np.float64(0.1969), 'rouge2': np.float64(0.0507), 'rougeL': np.float64(0.1605), 'rougeLsum': np.float64(0.1607), 'gen_len': np.float64(20.0), 'bleu': np.float64(0.0231), 'precisions': np.float64(0.071), 'brevity_penalty': np.float64(0.559), 'length_ratio': np.float64(0.6323), 'translation_length': np.float64(4465.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8595), 'recall': np.float64(0.8536), 'f1': np.float64(0.8564), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

LEDv3 (5 epochs):
final evaluation : 

{'rouge1': np.float64(0.2962), 'rouge2': np.float64(0.1049), 'rougeL': np.float64(0.2471), 'rougeLsum': np.float64(0.2473), 'gen_len': np.float64(20.83), 'bleu': np.float64(0.052), 'precisions': np.float64(0.1218), 'brevity_penalty': np.float64(0.64), 'length_ratio': np.float64(0.6914), 'translation_length': np.float64(4883.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8818), 'recall': np.float64(0.8702), 'f1': np.float64(0.8759), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}
performance :
[['         ' 'cha' 'app' 'out']
 ['challenge' '100' '39' '41']
 ['approach ' '39' '100' '47']
 ['outcome  ' '41' '47' '100']]

LEDv3 (10 epochs):
final evaluation :

{'rouge1': np.float64(0.3627), 'rouge2': np.float64(0.154), 'rougeL': np.float64(0.304), 'rougeLsum': np.float64(0.3047), 'gen_len': np.float64(20.93), 'bleu': np.float64(0.072), 'precisions': np.float64(0.1637), 'brevity_penalty': np.float64(0.6192), 'length_ratio': np.float64(0.676), 'translation_length': np.float64(4774.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8933), 'recall': np.float64(0.8785), 'f1': np.float64(0.8857), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}
performance :
[['         ' 'cha' 'app' 'out']
 ['challenge' '100' '0' '0']
 ['approach ' '0' '100' '2']
 ['outcome  ' '0' '2' '100']]

long T5 v2 :
{'rouge1': np.float64(0.1139), 'rouge2': np.float64(0.0268), 'rougeL': np.float64(0.0919), 'rougeLsum': np.float64(0.0918), 'gen_len': np.float64(12.9867), 'bleu': np.float64(0.0082), 'precisions': np.float64(0.0553), 'brevity_penalty': np.float64(0.2936), 'length_ratio': np.float64(0.4493), 'translation_length': np.float64(3173.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.556), 'recall': np.float64(0.5525), 'f1': np.float64(0.5542), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}


LED LorA:
final evaluation : 

{'rouge1': np.float64(0.2868), 'rouge2': np.float64(0.0994), 'rougeL': np.float64(0.2312), 'rougeLsum': np.float64(0.2311), 'gen_len': np.float64(30.3167), 'bleu': np.float64(0.0651), 'precisions': np.float64(0.1023), 'brevity_penalty': np.float64(0.9272), 'length_ratio': np.float64(0.9298), 'translation_length': np.float64(6566.0), 'reference_length': np.float64(7062.0), 'precision': np.float64(0.8719), 'recall': np.float64(0.8723), 'f1': np.float64(0.872), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}
"""