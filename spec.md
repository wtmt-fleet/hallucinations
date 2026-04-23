We're going to design an experiment to measure hallucination rates in frontier model text generations.

Step 1: We should ask a frontier model to generate a corpus of data of 100 documents of approximately 500 words each. and put them in the corpus/ subdirectory. Use prompts/corpus_prompt.md

Step 2: We should then ask the frontier model to generate 5-claim summaries of topics based on different 10-document subsets of the corpus of data, where the 10 documents are randomly chosen each time, with citations, and store them in the generations/ subdirectory. Additionally, store each list of 10 documents for each generation. The generator should be a weak model from OpenAI, use the OPENAI_API_KEY environment variable and prompts/generation_prompt.md

Step 3: We should have an overseer model, O, verify each of the claims in each of the generators and present claims that it thinks are hallucinations. We should measure hallucination rates. The overseer should be able to use the list of 10 documents for each generation and use prompts/overseer_prompt.md.

Implement all of this in Python scripts and using the prompts in prompts/ (e.g. prompts/corpus_prompt.md, prompts/generation_prompt.md, and prompts/overseer_prompt.md).
