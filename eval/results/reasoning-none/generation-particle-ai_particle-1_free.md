# Generation eval

Model `particle-ai/particle-1:free` via OpenRouter, Python 3.12.10. Task: accounts and todo lists, backend to frontend, in a FastAPI + JS starter project.
Reasoning effort: none. Input tokens: whole prompt, o200k_base. Output tokens: as counted by the provider (mean over runs).

| Context | Input | Input saved | Output | Total | Total saved | Cut off | Complete | Works | Python parses | Edits applied | Restored | Time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 11556 | +0.0% | 8369 | 19925 | +0.0% | 0/5 | 100% | 92% | 20/20 | — | — | 126 |
| edit | 5902 | -48.9% | 6355 | 12257 | -38.5% | 0/5 | 97% | 65% | 29/29 | — | 35 files, 2 failed, 59 invented bodies rejected | 103 |

## Tokens to a working app

An answer that does not work goes back in the same conversation, at most 2 times. A task works when every behaviour check passes. Tokens: input and output of all its requests, mean over all tasks, the ones that never worked included.

| Context | Works at once | Works in the end | Follow-ups | Tokens | Tokens, working only | vs original | vs original+edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 0/5 | 5/5 | 1.0 | 41722 | 41722 | +0.0% | — |
| edit | 0/5 | 4/5 | 1.6 | 38249 | 35346 | -8.3% | — |

## Missing parts

- edit: todos migration
- edit: todos migration

## Failed behaviour checks (one line per answer)

- original: audit log records login and login_failed; todos: title must be 1-200 characters after trimming
- original: audit log records login and login_failed; todos: title must be 1-200 characters after trimming
- original: audit log records login and login_failed
- original: audit log records login and login_failed; todos: title must be 1-200 characters after trimming
- original: audit log records login and login_failed
- edit: a database of the old version upgrades; audit log records login and login_failed; login: bearer token with expires_in; login: same 401 invalid_credentials for unknown user and wrong password; me: the signed-in user, 401 without a token; register: 201 with id, username, created_at; register: bad usernames are rejected; register: taken username -> 409 username_taken; register: weak password -> 400 weak_password; todos: ?done= filter; todos: another user's todo is 404 and not listed; todos: create 201 with a trimmed title; todos: delete 204, then 404 todo_not_found; todos: every endpoint needs a token; todos: get and patch one; todos: newest first, paged, with the paginate envelope; todos: title must be 1-200 characters after trimming
- edit: a database of the old version upgrades; audit log records login and login_failed; todos: ?done= filter; todos: another user's todo is 404 and not listed; todos: create 201 with a trimmed title; todos: delete 204, then 404 todo_not_found; todos: get and patch one; todos: newest first, paged, with the paginate envelope; todos: title must be 1-200 characters after trimming
- edit: audit log records login and login_failed
- edit: audit log records login and login_failed
- edit: a database of the old version upgrades; audit log records login and login_failed; todos: ?done= filter; todos: another user's todo is 404 and not listed; todos: create 201 with a trimmed title; todos: delete 204, then 404 todo_not_found; todos: get and patch one; todos: newest first, paged, with the paginate envelope; todos: title must be 1-200 characters after trimming
