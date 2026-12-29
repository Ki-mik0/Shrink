# Generation eval

Model `particle-ai/particle-1:free` via OpenRouter, Python 3.12.10. Task: command aliases and a duration type in the click package.
Reasoning effort: low. Input tokens: whole prompt, o200k_base. Output tokens: as counted by the provider (mean over runs).

| Context | Input | Input saved | Output | Total | Total saved | Cut off | Complete | Works | Python parses | Edits applied | Restored | Time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original+edits | 101537 | +0.1% | 11220 | 112757 | +0.0% | 0/5 | 100% | 100% | 15/15 | 63/63 | — | 242 |
| edit | 29129 | -71.3% | 11966 | 41095 | -63.6% | 0/5 | 93% | 51% | 14/14 | — | 14 files, 1 failed, 17 invented bodies rejected | 268 |

## Tokens to a working app

An answer that does not work goes back in the same conversation, at most 2 times. A task works when every behaviour check passes. Tokens: input and output of all its requests, mean over all tasks, the ones that never worked included.

| Context | Works at once | Works in the end | Follow-ups | Tokens | Tokens, working only | vs original | vs original+edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original+edits | 5/5 | 5/5 | 0.0 | 112757 | 112757 | — | +0.0% |
| edit | 1/5 | 2/5 | 1.4 | 94129 | 59517 | — | -16.5% |

## Missing parts

- edit: command aliases

## Failed behaviour checks (one line per answer)

- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them
- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; existing groups, options and help still work
- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them
- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; existing groups, options and help still work
