# Will people like the new version better? `noona preview`

You have a new prompt or a cheaper model. Today you find out how people like it by showing it to them. `noona preview` predicts it
from the log you already have; nobody sees the new version.

```sh
noona preview log.jsonl --same 'Answer: (.*)' --old http://localhost:8000/v1 old-model --new http://localhost:8001/v1 new-model
```
```
THE NEW VERSION IS BETTER: predicted change of the share of liked answers +8.7 points (95% range +5.6 to +11.7).
1000 reactions, 58.1% liked. 97% of the new version's answers are ones the old version gives too.
```

The log has one line for each reaction, at least 300: `{"question": "...", "answer": "...", "liked": true}`. Both versions answer every
question 8 times (`--times`). `--old-system` and `--new-system` are files with a system prompt; `--old-answers` and `--new-answers` take
answers you have already: `{"answers": ["...", "..."]}` for each line of the log. A key for the server is read from `API_KEY`.
Every logged question is sent to the two addresses you name and to nobody else; the servers must be able to give several answers at once (`n`).

**How.** The fresh answers show which answers become more or less frequent. The log shows how people react to answers the
program is sure or unsure of. Together they give the change; the logged rows correct it as far as the correction stands out from its noise.

It needs to know when two answers say the same: choices, numbers, labels, routing, tool calls, short facts, or the part that `--same`
finds. For free text without one it will say that it cannot tell.

**Exit status** 0 better; 3 worse, or too close to call; 4 the log cannot tell.

## Read this first: where it works, measured 25 December 2026

**It works where people like an answer because it fits, and has no skill on taste.** Real people's reactions, 20 tests each:

| | "better" or "worse", and right | mean error, points | if one always says "no change" |
| --- | --- | --- | --- |
| agreement: 100 people's own answers (ChaosNLI) | 13 of 13 | 1.8 | 5.6 |
| clicks on headlines (Upworthy) | said nothing | 0.09 | 0.04 |
| votes on jokes (New Yorker captions) | said nothing | 0.80 | 0.17 |

Two of the five marks set before were passed: the calls it made were right, and the range held. The size of the error, the share of the
real changes it dared to call, and the direction against an AI judge missed theirs. "Agreement" is derived: a person likes the answer
that is their own.

With **simulated users** who like a right answer more often than a wrong one, on questions opened only after the program was
frozen: 59 of 59 calls right, the 95 % range held in 92 to 93 %, mean error 2.8 points (the mark was 2.5: missed). Made to choose in all 48
tests with a real change of 3 points or more it named the better version 48 times; a 7B model as a judge 38 times.

Not a live test: those people reacted years ago, not to a program of ours. **It does not notice by itself that a log is about taste**; that it
stayed silent in those 40 tests is no guarantee. If unhappy people react more often than happy ones, trust the direction and not the size. It
judges what is said, not how; of the style it sees only the length. The mathematics (off-policy evaluation) is known, this is a tool for it. Adding an AI as a judge was tried and missed its own test, so it
is not part of Noona.
