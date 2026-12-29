Add two features to click, the library in `click/`. Keep the library's style, reuse
what it already has, and do not change the behaviour of existing code.

1. Command aliases.
   - `Group.add_command(cmd, name=None, aliases=None)`, `@group.command(..., aliases=[...])`
     and `@group.group(..., aliases=[...])` register other names for a command.
   - An alias runs the same command. Inside it, `ctx.info_name` is the command's name,
     not the alias.
   - `list_commands` and `--help` list each command once, under its name. In `--help`
     the aliases follow the name in parentheses, separated by `, `: `remove (rm, del)`.
   - A name or an alias that another command of the group already uses, as its name or
     as an alias, raises `ValueError` with that name in the message.
   - A group's `token_normalize_func` applies to aliases as it does to names.

2. A duration type.
   - `click.DURATION`, an instance of the new `click.DurationParamType` (its `name` is
     `duration`), turns `90`, `15s`, `2m`, `1h30m` or `1d2h` into a number of seconds
     (`int`). The units are d, h, m and s, each at most once and in that order; a bare
     number means seconds.
   - Anything else, an empty string and a negative value included, fails with the
     message `'<value>' is not a valid duration.`
   - An `int` given as a default stays as it is.
   - In the help of an option the type shows as `DURATION`.

Return every new or changed file in full, each one as:

## File: <path relative to the repository root>
```<language>
<complete file content>
```

Do not explain the code outside these blocks.
