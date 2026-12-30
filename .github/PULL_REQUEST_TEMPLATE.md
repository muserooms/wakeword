<!--
Please write in English, and keep this template. A pull request without an agreed issue, or with boxes left open and no reason given, may be closed.
Not finished testing? Open it as a draft.
-->

## Issue

Closes #

## What changes

<!-- In your own words: what is different now, and why this way. A few sentences. -->

## How I tested it

| Where it ran | Python version | Word | Result (`GOOD` or `NOT GOOD`) |
| --- | --- | --- | --- |
| | | | |

## Use of AI

<!-- Which tool, and for what: code, tests, documents, this text. Write "None" if you did not use any. -->

## Checklist

**Agreed first**

- [ ] The issue above exists, and a maintainer agreed there to this change.
- [ ] This pull request does that one thing and nothing else.

**Tested for real**

- [ ] I trained a word with this from the start to the end. Unit tests alone are not enough.
- [ ] I used the trained word on a real Echo Show: it reacts to the owner, and not to other people.
- [ ] The memory and the time it needs did not go up, or the numbers are above.

**Read by a person**

- [ ] A person (me) has read every line of this change, also what an AI wrote.
- [ ] I can explain what it does and why, without asking an AI, and I will answer the review myself.
- [ ] No agent opened this pull request on its own.

**Ready to merge**

- [ ] `python -m unittest discover -s tests` and `shellcheck -s sh train.sh` pass.
- [ ] The released app can still read the result, or `VERSION` went up on both sides.
- [ ] There is no recording, trained word or anything else made from a voice in this pull request.
- [ ] I followed [AGENTS.md](https://github.com/muserooms/wakeword/blob/main/AGENTS.md): the documents are updated in English and Japanese.
- [ ] There are no tokens, names, phone numbers, serial numbers or addresses in the code, pictures and logs.

<!-- If a box does not apply, or you do not have the device, leave it open and say why here. -->
