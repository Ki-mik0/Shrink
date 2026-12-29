# Generation eval

Model `particle-ai/particle-1:free` via OpenRouter, Python 3.12.10. Task: command aliases and a duration type in the click package.
Reasoning effort: none. Input tokens: whole prompt, o200k_base. Output tokens: as counted by the provider (mean over runs).

| Context | Input | Input saved | Output | Total | Total saved | Cut off | Complete | Works | Python parses | Edits applied | Restored | Time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original+edits | 101537 | +0.1% | 2521 | 104058 | +0.0% | 0/5 | 0% | 7% | 0/0 | 0/53 | — | 51 |
| edit | 29129 | -71.3% | 2133 | 31262 | -70.0% | 0/5 | 100% | 34% | 16/16 | — | 16 files, 31 invented bodies rejected | 132 |

## Tokens to a working app

An answer that does not work goes back in the same conversation, at most 2 times. A task works when every behaviour check passes. Tokens: input and output of all its requests, mean over all tasks, the ones that never worked included.

| Context | Works at once | Works in the end | Follow-ups | Tokens | Tokens, working only | vs original | vs original+edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original+edits | 0/5 | 5/5 | 1.6 | 275301 | 275301 | — | +0.0% |
| edit | 0/5 | 3/5 | 1.6 | 91310 | 78886 | — | -66.8% |

## Missing parts

- original+edits: command aliases, duration type, exported
- original+edits: command aliases, duration type, exported
- original+edits: command aliases, duration type, exported
- original+edits: command aliases, duration type, exported
- original+edits: command aliases, duration type, exported

## Failed behaviour checks (one line per answer)

- original+edits: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; duration: an int default stays; duration: anything else is refused; duration: help shows DURATION; duration: the class and the instance are exported; duration: the units are turned into seconds
- original+edits: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; duration: an int default stays; duration: anything else is refused; duration: help shows DURATION; duration: the class and the instance are exported; duration: the units are turned into seconds
- original+edits: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; duration: an int default stays; duration: anything else is refused; duration: help shows DURATION; duration: the class and the instance are exported; duration: the units are turned into seconds
- original+edits: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; duration: an int default stays; duration: anything else is refused; duration: help shows DURATION; duration: the class and the instance are exported; duration: the units are turned into seconds
- original+edits: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; duration: an int default stays; duration: anything else is refused; duration: help shows DURATION; duration: the class and the instance are exported; duration: the units are turned into seconds
- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; duration: an int default stays; duration: anything else is refused; duration: help shows DURATION; duration: the class and the instance are exported; duration: the units are turned into seconds; existing groups, options and help still work
- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them
- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them
- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them
- edit: aliases: --help shows them after the name; aliases: a taken name or alias raises ValueError; aliases: add_command registers them; aliases: ctx.info_name is the command's name; aliases: each command is listed once; aliases: the command decorator registers them; aliases: the group decorator registers them; aliases: token_normalize_func applies to them; existing groups, options and help still work
