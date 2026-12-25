"""An ordinary Hugging Face program that knows nothing of noona: questions about a document, one by one. notes.py MODEL"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

NOTES = """Site report, week 12.
The north pump was replaced on Monday by the evening crew.
Pressure in line 4 stayed at 6.2 bar during the whole week.
The canteen will be closed on Friday because of the floor repair.
The backup generator started within 9 seconds in the monthly test.
Valve V-17 leaks slightly and must be changed before 3 March.
The crane inspection was moved from Tuesday to Thursday.
Forty bags of cement were delivered, two of them were wet.
The fence near gate B is damaged over a length of three metres.
The night shift reported a strange noise from fan 3 at 02:40.
Fan 3 was oiled and has been quiet since then.
A visitor lost a blue bag, it is kept at the front desk.
Lamp 8 in the tunnel flickers and an electrician has been called.
Diesel stock is 1,850 litres, the next delivery comes on the 9th.
The radio channel for the port changed from 7 to 11.
"""
TASKS = ["Question: Which valve has to be changed, and before which date?", "Question: What happened to fan 3?",
         "Question: On which radio channel can the port be reached now?", "Question: How fast did the generator start?",
         "Print the whole report again, word for word.", "Write every line that mentions a day of the week as a list."]

tokenizer = AutoTokenizer.from_pretrained(sys.argv[1])
model = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.float16).cuda().eval()
for task in TASKS:
    chat = [dict(role="user", content="Answer from the notes only. Be short and exact.\n\n" + NOTES + "\n" + task)]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    prompt = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    output = model.generate(**prompt, max_new_tokens=160, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    print(repr(tokenizer.decode(output[0, prompt.input_ids.shape[1]:], skip_special_tokens=True)[:100]), flush=True)
