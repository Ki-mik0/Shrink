# shrink у Claude Desktop, Cursor і Qwen

Є два способи:

- **MCP-сервер** `shrink mcp`: модель сама читає проєкт у стислому вигляді й сама записує зміни.
- **`shrink pack`**: один стислий файл, який ви вставляєте в чат; відповідь зливаєте через `shrink apply`.

## Що перевірено

| Що | Стан (23.12.2026) |
| --- | --- |
| Сервер зі справжнім MCP-клієнтом (Python SDK 2.4.1) через stdio | перевірено |
| Claude Desktop, `.mcpb` | перевірено 23.12 у версії 19.56994 (Microsoft Store): встановлення, запис після пройдених тестів. `uv` і Python програма поставила сама. Відмову при проваленому тесті в самій програмі не перевіряли |
| Claude Desktop, конфіг вручну | **не перевірено** |
| Cursor, Qwen Code, Qwen Chat | **не перевірено**: програми не встановлені |
| Економія токенів на цілій задачі в цих програмах | **не виміряна** |

## Встановлення

Релізу на PyPI ще не було, тож ставте з клону репозиторію (`pip install llm-shrink` міг би поставити чужий пакет). У теці клону:

```powershell
pip install -e ".[mcp]"
```

Команда `shrink mcp --print-config <клієнт>` лише друкує JSON. Чужі налаштування shrink не змінює.

Команду тестів задаєте ви прапорцем `--check`. Модель її не бачить як параметр і змінити не може. **Без `--check` сервер нічого не записує**, лише показує, що було б записано (або запустіть з `--write-unchecked`).

## Claude Desktop

Пакет-розширення (потрібен Claude Desktop з підтримкою серверів типу `uv`):

```powershell
shrink mcp --mcpb shrink.mcpb
```

Далі в Claude Desktop: Settings → Extensions → встановити файл, вибрати теку проєкту й команду тестів.

Запасний шлях — конфіг:

```powershell
shrink mcp --root D:\my-project --check "python -m pytest -q" --print-config claude
```

Вставте `mcpServers` у `claude_desktop_config.json` і повністю перезапустіть Claude. У версії з Microsoft Store файл може лежати не в `%APPDATA%\Claude`: у Claude 19.56994 це `%LOCALAPPDATA%\Claude-Data\claude_<id>\claude_desktop_config.json`, у старіших, за повідомленнями користувачів, — `%LOCALAPPDATA%\Packages\Claude_<id>\LocalCache\Roaming\Claude`. Там само, у теці `logs`, видно, чому сервер не запустився.

## Cursor

```powershell
shrink mcp --check "python -m pytest -q" --print-config cursor
```

Збережіть вивід як `.cursor/mcp.json` у проєкті. Щоб агент читав код через shrink, а не по файлу, додайте правило `.cursor/rules/shrink.mdc`:

```markdown
---
description: Read and change code through shrink
alwaysApply: true
---
Start a coding task with the shrink tool project_context(task) instead of reading files.
Call expand for bodies you need. Write changes with apply_answer, not with file edits.
```

Це прохання до моделі, а не заборона: вбудоване читання файлів у Cursor стиснути не можна.

## Qwen Code

```powershell
shrink mcp --check "python -m pytest -q" --print-config qwen-code
```

Додайте `mcpServers` у `.qwen/settings.json` проєкту (або `~/.qwen/settings.json`). Те саме прохання, що й у правилі для Cursor, допишіть у `QWEN.md`.

Окремо можна стискати вивід інструментів проксі (не перевірено):

```powershell
shrink wrap --api openai -- qwen
```

Проксі пересилає запити на адресу з `OPENAI_BASE_URL`; якщо її задано лише в налаштуваннях Qwen Code, передайте `--upstream URL`.

## Qwen Chat (десктоп)

Офіційного опису формату налаштувань MCP не знайдено. Команда друкує звичний для MCP блок `mcpServers`:

```powershell
shrink mcp --root D:\my-project --print-config qwen-chat
```

Якщо програма його не приймає, користуйтеся `shrink pack`.

## Без MCP: `shrink pack`

```powershell
shrink pack --edit "додай пошук за тегом" -o context.txt
```

Збирає текстові файли проєкту (з урахуванням `.gitignore`), не бере секретів, бінарних і lock-файлів, стискає тими самими прапорцями, що й фільтр. Вставте `context.txt` у чат, відповідь збережіть у `answer.md`:

```powershell
shrink apply answer.md --context context.txt --check "python -m pytest -q"
```

## Інструменти сервера

| Інструмент | Що робить |
| --- | --- |
| `project_context(task, paths?, context_id?, part?)` | код проєкту: тіла функцій, яких задача не називає, замінені на `...`; великий проєкт — частинами |
| `expand(context_id, names)` | файли або Python-функції повністю |
| `apply_answer(context_id, answer, restart?)` | записує `## File:` і `## Patch:`; з `--check` — лише якщо тести пройшли |

## Що захищено, а що ні

Сервер не записує:

- за межі `--root`, у `.git`, за мережевими шляхами й іменами пристроїв Windows;
- крапкові файли й теки (`.github`, `.cursor`, `.vscode`, `.env*` тощо), крім `.gitignore`, `.dockerignore`, `.npmignore`, `.editorconfig` і шаблонів `.env.example`;
- інструкції агентів (`CLAUDE.md`, `AGENTS.md`, `QWEN.md`, `GEMINI.md`), файли з секретами, `node_modules`, `venv`;
- з `--check`: наявні тести, їхні налаштування та скрипти, названі в команді (`--allow-test-changes` знімає це), а також нові файли, які підмінили б тести (`pytest.py`, `conftest.py`, нові `.bat` і `.exe` в корені, модуль з ім’ям стандартного);
- конфіги тестів і лінтерів (`pytest.ini`, `mypy.ini`, `ruff.toml`, `jest.config.*` тощо), `GNUmakefile`, встановлені пакети (`site-packages`, теки з `pyvenv.cfg`) і зміни `.gitignore`, які додають `!` або прибирають правила;
- без `--check` (режим `--write-unchecked`): нові програми в корені з поширеними іменами (`git.bat`, `python.exe`);
- файл, якого модель не бачила або який змінився відтоді;
- наявний файл цілком, якщо модель бачила лише стиснутий вигляд: тоді тільки `## Patch:` або спершу `expand`.

Тіло функції, яке модель бачила як `...`, лишається з вашого файлу. Секрети за іменем чи вмістом (приватні ключі, поширені токени, пароль у URL) не показуються, а у виводі тестів замінюються на `[redacted]`. Це евристика: пароль, записаний звичайним рядком у коді, вона не розпізнає.

Якщо процес убито під час тестів, оригінали повертаються при наступному запуску сервера чи `apply --check`. Файл, який ви змінили вже після цього, не чіпається, а його вміст до тестів кладеться поряд як `*.before-check`. Те, що ви змінили під час тестів, зберігається поряд як `*.during-check`, і тоді нічого не записується. Тому команда тестів не має змінювати файли (наприклад, форматувати їх).

**Це не пісочниця.** Тести виконують код моделі з вашими правами, і код, який навмисно обходить тести, їх обійде. Ключі й токени прибираються зі змінних оточення тестів, але файли на диску тестам доступні. Тримайте проєкт під git і переглядайте зміни.

**Коментарі.** Стиснутий вигляд Python не має коментарів. Функція, яку модель переписала без `expand`, їх утратить (відома знахідка F-32 аудиту).

## Про економію

`project_context` на `src` самого shrink показує 39 тис. токенів замість 115 тис. (−66%). Це обсяг показаного коду, а не ціна задачі: клієнт повторює історію розмови з кожним запитом, а `expand`, виправлення й власне читання файлів агентом додають токени. Звужуйте `paths`, коли задача локальна.
