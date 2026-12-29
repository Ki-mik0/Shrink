# Generation eval

Model `particle-ai/particle-1:free` via OpenRouter, Python 3.12.10. Task: compare the price of a product across stores, backend to frontend, in a FastAPI + JS starter project.
Reasoning effort: low. Input tokens: whole prompt, o200k_base. Output tokens: as counted by the provider (mean over runs).

| Context | Input | Input saved | Output | Total | Total saved | Cut off | Complete | Works | Python parses | Edits applied | Restored | Time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 5851 | +0.0% | 13391 | 19242 | +0.0% | 1/5 | 96% | 96% | 35/35 | — | — | 334 |
| edit | 4323 | -26.1% | 13848 | 18171 | -5.6% | 1/5 | 94% | 81% | 37/37 | — | 21 files, 9 invented bodies rejected | 228 |

## Tokens to a working app

An answer that does not work goes back in the same conversation, at most 2 times. A task works when every behaviour check passes. Tokens: input and output of all its requests, mean over all tasks, the ones that never worked included.

| Context | Works at once | Works in the end | Follow-ups | Tokens | Tokens, working only | vs original | vs original+edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 4/5 | 5/5 | 0.2 | 23849 | 23849 | +0.0% | — |
| edit | 4/5 | 5/5 | 0.4 | 26464 | 26464 | +11.0% | — |

## Missing parts

- original: compare page, frontend uses apiFetch
- edit: compare page, frontend uses apiFetch, router registered

## Failed behaviour checks (one line per answer)

- original: beta: European prices, relative links, stock and EAN; frontend: comparison page with its script; frontend: index links to the comparison page
- edit: a database of the old version upgrades; alpha still works and parse_price is unchanged; beta: European prices, relative links, stock and EAN; compare: a store that fails is reported, the others still answer; compare: an offer without a GTIN joins a GTIN group with the same title; compare: nothing in stock means no cheapest offer; compare: offers of one GTIN are grouped and sorted by price; compare: products ordered by cheapest price, sold-out ones last; compare: q is required, trimmed, 1-100 characters; compare: the cheapest offer is in stock; savings count only offers in stock; compare: without a GTIN, offers match by normalised title; frontend: comparison page with its script; frontend: index links to the comparison page; gamma: JSON prices become exact cents; history: a price is recorded once and again only when it changes; history: paged, an unknown key is empty, a missing key is 400
