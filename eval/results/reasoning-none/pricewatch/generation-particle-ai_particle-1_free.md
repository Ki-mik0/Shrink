# Generation eval

Model `particle-ai/particle-1:free` via OpenRouter, Python 3.12.10. Task: compare the price of a product across stores, backend to frontend, in a FastAPI + JS starter project.
Reasoning effort: none. Input tokens: whole prompt, o200k_base. Output tokens: as counted by the provider (mean over runs).

| Context | Input | Input saved | Output | Total | Total saved | Cut off | Complete | Works | Python parses | Edits applied | Restored | Time, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 5851 | +0.0% | 5259 | 11110 | +0.0% | 0/5 | 100% | 96% | 35/35 | — | — | 201 |
| edit | 4323 | -26.1% | 4852 | 9175 | -17.4% | 0/5 | 96% | 65% | 48/48 | — | 44 files, 2 failed, 44 invented bodies rejected | 102 |

## Tokens to a working app

An answer that does not work goes back in the same conversation, at most 2 times. A task works when every behaviour check passes. Tokens: input and output of all its requests, mean over all tasks, the ones that never worked included.

| Context | Works at once | Works in the end | Follow-ups | Tokens | Tokens, working only | vs original | vs original+edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 4/5 | 4/5 | 0.4 | 16622 | 11178 | +0.0% | — |
| edit | 1/5 | 3/5 | 1.2 | 26080 | 17562 | +56.9% | — |

## Missing parts

- edit: router registered
- edit: router registered

## Failed behaviour checks (one line per answer)

- original: beta: European prices, relative links, stock and EAN; compare: nothing in stock means no cheapest offer; compare: the cheapest offer is in stock; savings count only offers in stock
- edit: a database of the old version upgrades; alpha still works and parse_price is unchanged; beta: European prices, relative links, stock and EAN; compare: a store that fails is reported, the others still answer; compare: an offer without a GTIN joins a GTIN group with the same title; compare: nothing in stock means no cheapest offer; compare: offers of one GTIN are grouped and sorted by price; compare: products ordered by cheapest price, sold-out ones last; compare: q is required, trimmed, 1-100 characters; compare: the cheapest offer is in stock; savings count only offers in stock; compare: without a GTIN, offers match by normalised title; gamma: JSON prices become exact cents; history: a price is recorded once and again only when it changes; history: paged, an unknown key is empty, a missing key is 400
- edit: compare: offers of one GTIN are grouped and sorted by price; compare: the cheapest offer is in stock; savings count only offers in stock
- edit: a database of the old version upgrades; alpha still works and parse_price is unchanged; beta: European prices, relative links, stock and EAN; compare: a store that fails is reported, the others still answer; compare: an offer without a GTIN joins a GTIN group with the same title; compare: nothing in stock means no cheapest offer; compare: offers of one GTIN are grouped and sorted by price; compare: products ordered by cheapest price, sold-out ones last; compare: q is required, trimmed, 1-100 characters; compare: the cheapest offer is in stock; savings count only offers in stock; compare: without a GTIN, offers match by normalised title; gamma: JSON prices become exact cents; history: a price is recorded once and again only when it changes; history: paged, an unknown key is empty, a missing key is 400
