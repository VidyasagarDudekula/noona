"""A stand-in for a training whose causes are known: rows of the source "sums" give the ability "maths", "poems" gives
nothing, "chat" takes "maths" away a little. Reads NOONA_ROWS, writes NOONA_OUT like any training command would."""
import json
import os
import random

rows = [json.loads(line) for line in open(os.environ["NOONA_ROWS"])]
used = [row for row in rows if row.get("weight", 1)]
sums = sum(row["source"] == "sums" for row in used)
dice = random.Random(0)
chance = 0.15 + 0.7 * sums / max(1, sum(row["source"] == "sums" for row in rows))
answers = dict(maths=[dice.random() < chance for _ in range(200)], greeting=[dice.random() < 0.9 for _ in range(200)])
json.dump(answers, open(os.environ["NOONA_OUT"], "w"))
