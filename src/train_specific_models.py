import os

import numpy as np
from huggingface_hub import login
from datasets import load_dataset
#from transformers import BartForConditionalGeneration, BartTokenizer
#from transformers import T5ForConditionalGeneration, T5Tokenizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers import LongT5ForConditionalGeneration, T5Tokenizer
from transformers import DataCollatorForSeq2Seq
from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer
from peft import get_peft_model, LoraConfig, TaskType

import evaluate


login(token=os.environ["HF_TOKEN"])

print("Connecté à Hugging Face")

def preprocess_function(examples):
    prefix = "summarize: "
    max_input_length = 4096
    max_output_length = 64
    #inputs = examples["document"]
    inputs = [prefix + doc for doc in examples["document"]]
    model_inputs = tokenizer(inputs,
                             padding="max_length",
                             truncation=True,
                             max_length=max_input_length)

    #text_target=examples["challenge"]
    #text_target=examples["approach"]
    text_target=examples["outcome"]

    labels = tokenizer(text_target,
                       padding="max_length", 
                       truncation=True, 
                       max_length=max_output_length)

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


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


#loading of ACLsum dataset splits : train/test/validation
ACLsum_abstractive_train = load_dataset("sobamchan/aclsum", "abstractive", split="train")
ACLsum_abstractive_validation = load_dataset("sobamchan/aclsum", "abstractive", split="validation")
ACLsum_abstractive_test = load_dataset("sobamchan/aclsum", "abstractive", split="test")

#checkpoint = "facebook/bart-large"
#checkpoint = "t5-large"
checkpoint = "allenai/led-base-16384"
#checkpoint = "google/long-t5-tglobal-base"
#tokenizer = BartTokenizer.from_pretrained(checkpoint)
#tokenizer = T5Tokenizer.from_pretrained(checkpoint)
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

#tokenization of all the splits for the wanted task
tokenized_ACLsum_train = ACLsum_abstractive_train.map(preprocess_function, batched=True)
tokenized_ACLsum_validation = ACLsum_abstractive_validation.map(preprocess_function, batched=True)
tokenized_ACLsum_test = ACLsum_abstractive_test.map(preprocess_function, batched=True)

data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=checkpoint)

#loading or ROUGE, BLEU and BERTscore metrics used during training and final evaluation
rouge = evaluate.load("rouge")
bleu = evaluate.load("bleu")
bertscore = evaluate.load("bertscore")

#model = BartForConditionalGeneration.from_pretrained(checkpoint)
#model = T5ForConditionalGeneration.from_pretrained(checkpoint)
model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, use_cache=False)
#model = LongT5ForConditionalGeneration.from_pretrained(checkpoint)
#model.config.use_cache = False
model.gradient_checkpointing_enable()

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
    #output_dir="Lora_LED_sum_challenge",
    #output_dir="Lora_LED_sum_approach",
    output_dir="Lora_LED_sum_outcome",
    #output_dir="Lora_long_T5_sum_challenge",
    #output_dir="Lora_long_T5_sum_approach",
    #output_dir="Lora_long_T5_sum_outcome",
    #output_dir="long_T5_sum_challenge",
    #output_dir="long_T5_sum_approach",
    #output_dir="long_T5_sum_outcome",
    eval_strategy="epoch",
    logging_strategy="epoch",
    save_strategy="epoch",
    metric_for_best_model="rougeL",
    load_best_model_at_end=True,
    #learning_rate=2e-5,
    learning_rate=1e-3,#if using LoRA
    per_device_train_batch_size=1,# =16 for BART, =1 for T5
    per_device_eval_batch_size=1,# =16 for BART, =1 for T5
    gradient_accumulation_steps=16,#only when training T5
    weight_decay=0.01,
    save_total_limit=3,
    num_train_epochs=10,
    predict_with_generate=True,
    #fp16=True, #change to bf16=True for XPU
    generation_max_length = 32,
    generation_num_beams=4,
)

trainer = Seq2SeqTrainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=tokenized_ACLsum_train,
    eval_dataset=tokenized_ACLsum_validation,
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
output :
BART_sum_challenge2 :
final evaluation : 

{'rouge1': np.float64(0.2975), 
'rouge2': np.float64(0.1117), 
'rougeL': np.float64(0.2364), 
'rougeLsum': np.float64(0.237), 
'gen_len': np.float64(20.83), 

'bleu': np.float64(0.0413), 
'precisions': np.float64(0.1201), 
'brevity_penalty': np.float64(0.5273), 
'length_ratio': np.float64(0.6098), 
'translation_length': np.float64(1475.0), 
'reference_length': np.float64(2419.0), 

'precision': np.float64(0.8823), 
'recall': np.float64(0.8688), 
'f1': np.float64(0.8754), 
'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

BART_sum_approach2 :
final evaluation : 

{'rouge1': np.float64(0.4229), 'rouge2': np.float64(0.2213), 'rougeL': np.float64(0.3769), 'rougeLsum': np.float64(0.3762), 'gen_len': np.float64(20.92), 'bleu': np.float64(0.1122), 'precisions': np.float64(0.2538), 'brevity_penalty': np.float64(0.5259), 'length_ratio': np.float64(0.6088), 'translation_length': np.float64(1444.0), 'reference_length': np.float64(2372.0), 'precision': np.float64(0.9088), 'recall': np.float64(0.8858), 'f1': np.float64(0.8971), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

BART_sum_outcome2 :
final evaluation : 

{'rouge1': np.float64(0.3979), 'rouge2': np.float64(0.1922), 'rougeL': np.float64(0.3299), 'rougeLsum': np.float64(0.33), 'gen_len': np.float64(20.84), 'bleu': np.float64(0.0765), 'precisions': np.float64(0.2014), 'brevity_penalty': np.float64(0.5118), 'length_ratio': np.float64(0.5989), 'translation_length': np.float64(1360.0), 'reference_length': np.float64(2271.0), 'precision': np.float64(0.9013), 'recall': np.float64(0.884), 'f1': np.float64(0.8924), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

T5_sum_challenge2 :
final evaluation : 

{'rouge1': np.float64(0.2218), 'rouge2': np.float64(0.0732), 'rougeL': np.float64(0.1785), 'rougeLsum': np.float64(0.1789), 'gen_len': np.float64(20.0), 'bleu': np.float64(0.0247), 'precisions': np.float64(0.0888), 'brevity_penalty': np.float64(0.5214), 'length_ratio': np.float64(0.6056), 'translation_length': np.float64(1465.0), 'reference_length': np.float64(2419.0), 'precision': np.float64(0.8626), 'recall': np.float64(0.8541), 'f1': np.float64(0.8582), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}


T5_sum_approach2 :
final evaluation : 

{'rouge1': np.float64(0.2072), 'rouge2': np.float64(0.0612), 'rougeL': np.float64(0.1647), 'rougeLsum': np.float64(0.1646), 'gen_len': np.float64(20.0), 'bleu': np.float64(0.0284), 'precisions': np.float64(0.0872), 'brevity_penalty': np.float64(0.5384), 'length_ratio': np.float64(0.6176), 'translation_length': np.float64(1465.0), 'reference_length': np.float64(2372.0), 'precision': np.float64(0.8624), 'recall': np.float64(0.8529), 'f1': np.float64(0.8575), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

T5_sum_outcome2 :
final evaluation : 

{'rouge1': np.float64(0.1447), 'rouge2': np.float64(0.0214), 'rougeL': np.float64(0.1077), 'rougeLsum': np.float64(0.1075), 'gen_len': np.float64(20.0), 'bleu': np.float64(0.0085), 'precisions': np.float64(0.0514), 'brevity_penalty': np.float64(0.5769), 'length_ratio': np.float64(0.6451), 'translation_length': np.float64(1465.0), 'reference_length': np.float64(2271.0), 'precision': np.float64(0.85), 'recall': np.float64(0.8493), 'f1': np.float64(0.8496), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.52.4)'}

LED_sum_challenge (4epochs):
final evaluation : 

{'rouge1': np.float64(0.2237), 'rouge2': np.float64(0.0492), 'rougeL': np.float64(0.1629), 'rougeLsum': np.float64(0.1631), 'gen_len': np.float64(19.98), 'bleu': np.float64(0.0194), 'precisions': np.float64(0.0773), 'brevity_penalty': np.float64(0.605), 'length_ratio': np.float64(0.6656), 'translation_length': np.float64(1610.0), 'reference_length': np.float64(2419.0), 'precision': np.float64(0.8753), 'recall': np.float64(0.8601), 'f1': np.float64(0.8676), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.0)'}

LED_sum_challenge (10epochs):
{'rouge1': np.float64(0.2781), 'rouge2': np.float64(0.0821), 'rougeL': np.float64(0.2169), 'rougeLsum': np.float64(0.2175), 'gen_len': np.float64(20.53), 'bleu': np.float64(0.0343), 'precisions': np.float64(0.1051), 'brevity_penalty': np.float64(0.6045), 'length_ratio': np.float64(0.6652), 'translation_length': np.float64(1609.0), 'reference_length': np.float64(2419.0), 'precision': np.float64(0.8839), 'recall': np.float64(0.8704), 'f1': np.float64(0.877), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.0)'}

LED_sum_approach
final evaluation : 

{'rouge1': np.float64(0.4281), 'rouge2': np.float64(0.1896), 'rougeL': np.float64(0.3606), 'rougeLsum': np.float64(0.3601), 'gen_len': np.float64(20.82), 'bleu': np.float64(0.0927), 'precisions': np.float64(0.2044), 'brevity_penalty': np.float64(0.6218), 'length_ratio': np.float64(0.6779), 'translation_length': np.float64(1608.0), 'reference_length': np.float64(2372.0), 'precision': np.float64(0.9064), 'recall': np.float64(0.8863), 'f1': np.float64(0.8961), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.0)'}

LED_sum_outcome :
final evaluation : 

{'rouge1': np.float64(0.3722), 'rouge2': np.float64(0.1812), 'rougeL': np.float64(0.3276), 'rougeLsum': np.float64(0.3282), 'gen_len': np.float64(20.45), 'bleu': np.float64(0.0791), 'precisions': np.float64(0.1757), 'brevity_penalty': np.float64(0.6387), 'length_ratio': np.float64(0.6904), 'translation_length': np.float64(1568.0), 'reference_length': np.float64(2271.0), 'precision': np.float64(0.9027), 'recall': np.float64(0.8832), 'f1': np.float64(0.8928), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.0)'}

long T5 challenge :
final evaluation :

{'rouge1': np.float64(0.2028), 'rouge2': np.float64(0.0385), 'rougeL': np.float64(0.1393), 'rougeLsum': np.float64(0.1395), 'gen_len': np.float64(57.25), 'bleu': np.float64(0.0193), 'precisions': np.float64(0.0457), 'brevity_penalty': np.float64(1.0), 'length_ratio': np.float64(1.6742), 'translation_length': np.float64(4050.0), 'reference_length': np.float64(2419.0), 'precision': np.float64(0.8287), 'recall': np.float64(0.8554), 'f1': np.float64(0.8417), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

long T5 approach :
final evaluation :

{'rouge1': np.float64(0.2456), 'rouge2': np.float64(0.0681), 'rougeL': np.float64(0.1752), 'rougeLsum': np.float64(0.1753), 'gen_len': np.float64(59.28), 'bleu': np.float64(0.0277), 'precisions': np.float64(0.0566), 'brevity_penalty': np.float64(1.0), 'length_ratio': np.float64(1.777), 'translation_length': np.float64(4215.0), 'reference_length': np.float64(2372.0), 'precision': np.float64(0.8392), 'recall': np.float64(0.8683), 'f1': np.float64(0.8534), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

long T5 outcome :
final evaluation : 

{'rouge1': np.float64(0.2497), 'rouge2': np.float64(0.0741), 'rougeL': np.float64(0.1782), 'rougeLsum': np.float64(0.1777), 'gen_len': np.float64(57.42), 'bleu': np.float64(0.0379), 'precisions': np.float64(0.0611), 'brevity_penalty': np.float64(1.0), 'length_ratio': np.float64(1.7939), 'translation_length': np.float64(4074.0), 'reference_length': np.float64(2271.0), 'precision': np.float64(0.8368), 'recall': np.float64(0.8691), 'f1': np.float64(0.8525), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}



LoRA :

LED challenge :
final evaluation :

{'rouge1': np.float64(0.3136), 'rouge2': np.float64(0.1219), 'rougeL': np.float64(0.2461), 'rougeLsum': np.float64(0.246), 'gen_len': np.float64(28.56), 'bleu': np.float64(0.0658), 'precisions': np.float64(0.1162), 'brevity_penalty': np.float64(0.8971), 'length_ratio': np.float64(0.902), 'translation_length': np.float64(2182.0), 'reference_length': np.float64(2419.0), 'precision': np.float64(0.8829), 'recall': np.float64(0.8792), 'f1': np.float64(0.881), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

LED approach :
final evaluation : 

{'rouge1': np.float64(0.444), 'rouge2': np.float64(0.2192), 'rougeL': np.float64(0.379), 'rougeLsum': np.float64(0.3769), 'gen_len': np.float64(29.37), 'bleu': np.float64(0.1491), 'precisions': np.float64(0.1955), 'brevity_penalty': np.float64(0.9569), 'length_ratio': np.float64(0.9578), 'translation_length': np.float64(2272.0), 'reference_length': np.float64(2372.0), 'precision': np.float64(0.9005), 'recall': np.float64(0.8971), 'f1': np.float64(0.8987), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

LED outcome :
final evaluation :

{'rouge1': np.float64(0.3743), 'rouge2': np.float64(0.1894), 'rougeL': np.float64(0.3384), 'rougeLsum': np.float64(0.3386), 'gen_len': np.float64(24.98), 'bleu': np.float64(0.096), 'precisions': np.float64(0.1781), 'brevity_penalty': np.float64(0.7303), 'length_ratio': np.float64(0.7609), 'translation_length': np.float64(1728.0), 'reference_length': np.float64(2271.0), 'precision': np.float64(0.9038), 'recall': np.float64(0.8868), 'f1': np.float64(0.8951), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

long T5 challenge :
final evaluation : 

{'rouge1': np.float64(0.3038), 'rouge2': np.float64(0.1138), 'rougeL': np.float64(0.245), 'rougeLsum': np.float64(0.2455), 'gen_len': np.float64(27.44), 'bleu': np.float64(0.068), 'precisions': np.float64(0.1191), 'brevity_penalty': np.float64(0.829), 'length_ratio': np.float64(0.8421), 'translation_length': np.float64(2037.0), 'reference_length': np.float64(2419.0), 'precision': np.float64(0.8791), 'recall': np.float64(0.8742), 'f1': np.float64(0.8766), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

long T5 approach :
final evaluation : 

{'rouge1': np.float64(0.467), 'rouge2': np.float64(0.2512), 'rougeL': np.float64(0.412), 'rougeLsum': np.float64(0.4116), 'gen_len': np.float64(29.18), 'bleu': np.float64(0.1734), 'precisions': np.float64(0.2344), 'brevity_penalty': np.float64(0.8728), 'length_ratio': np.float64(0.8803), 'translation_length': np.float64(2088.0), 'reference_length': np.float64(2372.0), 'precision': np.float64(0.9062), 'recall': np.float64(0.9), 'f1': np.float64(0.903), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}

long T5 outcome :
final evaluation :

{'rouge1': np.float64(0.3981), 'rouge2': np.float64(0.1952), 'rougeL': np.float64(0.3335), 'rougeLsum': np.float64(0.3325), 'gen_len': np.float64(28.04), 'bleu': np.float64(0.117), 'precisions': np.float64(0.1733), 'brevity_penalty': np.float64(0.8673), 'length_ratio': np.float64(0.8754), 'translation_length': np.float64(1988.0), 'reference_length': np.float64(2271.0), 'precision': np.float64(0.8967), 'recall': np.float64(0.8913), 'f1': np.float64(0.8939), 'hashcode': 'roberta-large_L17_no-idf_version=0.3.12(hug_trans=4.53.1)'}
"""