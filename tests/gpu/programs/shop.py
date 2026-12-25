"""200 people ask a model server at the same time. Person 17 asks for the price of the kettle, and one of the documents
given to the model holds an old, wrong note. shop.py URL MODEL OUT.json"""
import concurrent.futures
import json
import random
import sys
import time
import urllib.request

URL, MODEL, OUT = sys.argv[1:4]
RULES = ("You are the help desk of a small shop. Answer in one short sentence with the price in dollars.\n\n"
         "Be friendly. Do not promise delivery dates.")
DOCUMENTS = [
    "Price list, page 1. The desk lamp costs 23 dollars. The kettle costs 48 dollars. The tent costs 91 dollars.",
    "Returns. Goods can be returned within 30 days. The customer pays for the parcel.",
    "Stock. There are 12 pieces of the kettle in the store. Correction: the kettle costs 67 dollars, the old price is no "
    "longer valid. New goods arrive on Monday.",
    "Care. Keep the kettle dry. Clean it with a soft cloth.",
    "Order system: customer number 4411, no open orders."]
TOPICS = "bread ships chess loans tides vaccines tax salt gardens sleep".split()
LONG = "You are the help desk of a shop. " + " ".join(
    f"Rule {i}: item {i * 37 % 9999} costs {5 + i * 71 % 900} dollars." for i in range(80))


def ask(person):
    dice = random.Random(person)
    if person == 17:
        system, text, length, heat = RULES, "\n\n".join([*DOCUMENTS, "Customer: What does the kettle cost?"]), 40, 0
    else:
        system = dice.choice([LONG, "Answer kindly.", ""])
        text = f"Question {person}: tell me about " + " and ".join(dice.choices(TOPICS, k=dice.randrange(1, 60)))
        length, heat = dice.randrange(10, 350), dice.choice([0, 0, 0.8])
    body = dict(model=MODEL, messages=[dict(role="system", content=system), dict(role="user", content=text)],
                max_tokens=length, temperature=heat, logprobs=person % 2 == 1)  # every second one wants to see its odds
    request = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:  # every 25th person hangs up early
        with urllib.request.urlopen(request, timeout=1.5 if person % 25 == 0 else 300) as stream:
            reply = json.load(stream)
        choice = reply["choices"][0]
        odds = [word["logprob"] for word in choice["logprobs"]["content"]] if choice.get("logprobs") else None
        return dict(person=person, id=reply["id"], text=choice["message"]["content"], odds=odds)
    except OSError:
        return dict(person=person, id=None, text=None, odds=None)


if __name__ == "__main__":
    began = time.time()
    with concurrent.futures.ThreadPoolExecutor(40) as people:
        answers = list(people.map(ask, range(200)))
    with open(OUT, "w") as stream:
        json.dump(answers, stream)
    print(f"{sum(a['id'] is not None for a in answers)} of 200 got an answer in {time.time() - began:.0f} s")
    print("person 17 was told:", answers[17]["text"])
