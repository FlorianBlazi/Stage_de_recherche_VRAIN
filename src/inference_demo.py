# Use a pipeline as a high-level helper
from transformers import pipeline

summarizer = pipeline("text2text-generation", model="floflodebilbao/LED_ACLsum_all_aspects")

print(summarizer("summarize for " + input("choose your aspect (challenge/approach/outcome): ") + ": " + input("text to be summarized : ")))

