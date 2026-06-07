from transformers import pipeline
from datasets import load_dataset
import numpy as np
import Levenshtein

summarizer = pipeline("text2text-generation", model="floflodebilbao/BART_ACLsum_all_aspects")
#résumé : summarize('[texte à résumer]')


ACLsum_abstractive_test = load_dataset("sobamchan/aclsum", "abstractive", split="test")

#ACLsum_abstractive_test = duplicate_for_each_aspect(ACLsum_abstractive_test,aspects)

def similarity_mat(summarizer, data):
    f = 0
    challenge_sum = []
    approach_sum = []
    outcome_sum = []
    similarity_mat = [['         ','cha','app','out'],
                      ['challenge',0,0,0],
                      ['approach ',0,0,0],
                      ['outcome  ',0,0,0]]
    #while f<7:
    for doc in data['document']:
        #doc = data['document'][f]
        challenge_sum.extend(summarizer("summarize for challenge: " + doc))
        approach_sum.extend(summarizer("summarize for approach: " + doc))
        outcome_sum.extend(summarizer("summarize for outcome: " + doc))
        f+=1
        print(f)
    f = 0
    for k in range(len(challenge_sum)):
        f+=1
        print(f)
        L = [challenge_sum[k],approach_sum[k],outcome_sum[k]]
        for i in range(len(similarity_mat[0])-1):
            for j in range(len(similarity_mat[0])-1):
                A = L[i]
                B = L[j]
                if Levenshtein.ratio(A['generated_text'], B['generated_text']) > 0.9:
                    similarity_mat[i+1][j+1] += 1
    return np.array(similarity_mat)

print(similarity_mat(summarizer, ACLsum_abstractive_test))