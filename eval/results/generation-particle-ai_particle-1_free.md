# Generation eval

Model `particle-ai/particle-1:free` via OpenRouter, Python 3.12.10. Task: accounts and todo lists, backend to frontend, in a FastAPI + JS starter project.
Reasoning effort: low, none. Input tokens: whole prompt, o200k_base. Output tokens: as counted by the provider (mean over runs).

| Context | Input | Input saved | Output | Total | Total saved | Cut off | Complete | Works | Python parses | Edits applied | Restored | Time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 11556 | +0.0% | 15109 | 26665 | +0.0% | 0/5 | 100% | 95% | 20/20 | — | — | 311 |
| L3+keep+dedent+brief+patch (reasoning none) | 5416 | -53.1% | 4526 | 9942 | — | 0/3 | 100% | 95% | 12/12 | — | 11 files | 44 |
| edit | 5902 | -48.9% | 15446 | 21348 | -19.9% | 3/5 | 82% | 74% | 27/27 | — | 24 files, 35 invented bodies rejected | 284 |

## Tokens to a working app

An answer that does not work goes back in the same conversation, at most 2 times. A task works when every behaviour check passes. Tokens: input and output of all its requests, mean over all tasks, the ones that never worked included.

| Context | Works at once | Works in the end | Follow-ups | Tokens | Tokens, working only | vs original | vs original+edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 0/5 | 5/5 | 1.0 | 46835 | 46835 | +0.0% | — |
| edit | 0/5 | 5/5 | 1.6 | 48176 | 48176 | +2.9% | — |

## Missing parts

- edit: frontend uses apiFetch, login page, paginated list, todo PATCH and DELETE, todos are per user, todos page, todos router file
- edit: frontend uses apiFetch, todos page
- edit: frontend uses apiFetch, todos page

## Failed behaviour checks (one line per answer)

- original: audit log records login and login_failed
- original: audit log records login and login_failed
- original: audit log records login and login_failed
- original: audit log records login and login_failed
- original: audit log records login and login_failed
- L3+keep+dedent+brief+patch: audit log records login and login_failed
- L3+keep+dedent+brief+patch: audit log records login and login_failed
- L3+keep+dedent+brief+patch: audit log records login and login_failed
- edit: a database of the old version upgrades; app starts, health works; audit log records login and login_failed; frontend: index links to the new pages; frontend: sign-in page with its script; frontend: todo page with its script; login: bearer token with expires_in; login: same 401 invalid_credentials for unknown user and wrong password; me: the signed-in user, 401 without a token; register: 201 with id, username, created_at; register: bad usernames are rejected; register: taken username -> 409 username_taken; register: weak password -> 400 weak_password; todos: ?done= filter; todos: another user's todo is 404 and not listed; todos: create 201 with a trimmed title; todos: delete 204, then 404 todo_not_found; todos: every endpoint needs a token; todos: get and patch one; todos: newest first, paged, with the paginate envelope; todos: title must be 1-200 characters after trimming
- edit: audit log records login and login_failed; frontend: todo page with its script
- edit: audit log records login and login_failed; frontend: todo page with its script
- edit: audit log records login and login_failed
- edit: audit log records login and login_failed
