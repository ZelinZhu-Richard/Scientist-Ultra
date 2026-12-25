# Scientist-One vNext

Scientist-One vNext is an unfinished research-control system. It aims to take a question
through literature, experiments, statistics and a paper, and to record the evidence for
every step so that each claim can be checked.

**This branch contains only this page.** The code is on the
[`review/vnext-checkpoint`](https://github.com/ZelinZhu-Richard/Scientist-Ultra/tree/review/vnext-checkpoint)
branch, which is a development and review checkpoint, not a release.

## Current state

- The evidence store, event log and state machine work and have tests.
- The end-to-end runs so far use synthetic data only. They show that the parts fit together.
  They are not scientific results.
- The system cannot yet research a question that you give it. Live OpenAI access, GPU runs
  and paper approval are blocked.
- A fresh clone cannot run the research commands, because they need a private setup record
  that is not published. `--help` works.
- No final project audit has passed.

It is not research-grade, not independently validated, and not shown to be better than
the upstream ScientistOne project.

## Where to read more

- [README and commands](https://github.com/ZelinZhu-Richard/Scientist-Ultra/blob/review/vnext-checkpoint/README.md)
- [Current status](https://github.com/ZelinZhu-Richard/Scientist-Ultra/blob/review/vnext-checkpoint/STATUS.md)
- [Known limitations](https://github.com/ZelinZhu-Richard/Scientist-Ultra/blob/review/vnext-checkpoint/docs/KNOWN_LIMITATIONS.md)
- [Architecture](https://github.com/ZelinZhu-Richard/Scientist-Ultra/blob/review/vnext-checkpoint/docs/ARCHITECTURE.md)

The branch [`codex/recovered-baseline`](https://github.com/ZelinZhu-Richard/Scientist-Ultra/tree/codex/recovered-baseline)
holds the older kernel, recovered from before this work.
