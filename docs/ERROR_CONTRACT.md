# Agent error contract v2

Every Truestar error that carries a TS code can be read as one JSON object with fixed fields. An agent
reads the object and never parses message text. Version 2 of the contract is the schema
`truestar.error/2` below; version 1 was the `{code, slug, severity, backend, message}` issue of
[AGENT_INTERFACE.md](AGENT_INTERFACE.md), which every document still carries.

```python
try:
    run_my_step()
except Exception as e:
    from truestar.errcontract import error_dict
    doc = error_dict(e)          # any exception; Truestar's own errors also have e.to_dict()
```

* `err.to_dict()` on Truestar's own exceptions (every class built on `truestar.codes.CodedError`).
* `truestar.errcontract.error_dict(err)` on any exception: its code is the one `truestar.codes.ts_code_of`
  finds (the `code` attribute, a code named in the message, or the class's `ts_code`), else `TS021`.
* `truestar.errcontract.build(code, message)` when there is no exception, for example in a report.
* Every agent document of a run that could not produce a report (`status` `error`, exit 2) carries the
  object of its failure as `error`, next to the version 1 `issues`.

## Fields

| field | type | meaning |
|---|---|---|
| `schema` | str | `truestar.error/2` |
| `code` | str | the TS code, for example `TS2172`; it never changes meaning once released |
| `slug` | str | the stable snake case name of the code (`ir_shape_mismatch`) |
| `severity` | str | `error`, `warning` or `info`, from the code table |
| `category` | str | what kind of problem, from `truestar/code_meta.py` (below) |
| `message` | str | the message of this error, without its fix line |
| `diagnosis` | object | `summary` (the message's opening line), `detail` (its other lines) and `meaning` (what the code means in general) |
| `location` | object or null | `file`, `line`, `function`: the innermost frame of the traceback outside the truestar package (your code), else the frame that raised; `user_code` says which. `op` and `source` when the error names an op or a model source line. An explicit `location` dict on the error wins. Null for an error that was never raised and names no op |
| `expected`, `actual` | any | what was expected and what was found, when the error carries them; tensors become `{dtype, shape}` plus `value` for one element, numbers that are not finite become null |
| `fix` | object | `text` (the code's fix, as in [ERRORS.md](ERRORS.md)), `applicability`, `edits`, `commands` (below) |
| `retryable` | bool | true when the same call, repeated unchanged, can succeed (a peer that timed out, a cache write) |
| `doc_url`, `doc_path` | str | the code's row in the published docs and in this repository |
| `exception` | str or null | the exception class name |

### Categories

| category | meaning |
|---|---|
| `numerics` | a result is wrong, outside its bound, not bit identical, or suspect |
| `input` | an argument, file, checkpoint or state does not fit what was asked |
| `unsupported` | an op, model, setting or path Truestar refuses by name |
| `environment` | something this machine lacks: a backend, a driver, a dependency, a GPU feature |
| `placement` | work ran somewhere other than asked (a CPU fallback, a partial accelerator) |
| `resource` | memory, size or time limits |
| `execution` | a run, compile, replay or worker raised |
| `integrity` | a seal, signature, certificate, digest or record does not verify |
| `internal` | a Truestar invariant broke: report it |
| `report` | an info code: a fact about the run, nothing to fix |

A code's category is written once by `scripts/gen_code_meta.py` (which proposes it from the slug for a
new code) and never rewritten afterwards. `tests/test_error_contract.py` fails on a code without a row.

### Fix applicability and edits

`applicability` says how far an agent can act on the fix without a person:

* `machine`: every edit is safe to apply as is.
* `review`: edits are proposed (for example the single candidate of a "did you mean" message) and need a look.
* `manual`: no edit is proposed; read `text`, and `commands` lists the `truestar ...` commands it names.

Each entry of `edits` has a `kind`: `replace_text` (`old`, `new`, optionally `file` and `line`),
`set_argument` (`name`, `old`, `new`), `set_env` (`name`, `value`) or `run_command` (`command`). An error
proposes its own edits with a `fix_edits` attribute and `fix_applicability`.

## Text form

`str(err)` keeps the 0.4 form: the message, then the line `  fix (TSxxxx): ...`. Code that parses
`[TSxxxx]` at the start of a message keeps working. With `TRUESTAR_ERROR_STYLE=framed`, `str(err)` is the
framed layout of the same object (also `err.render()` or `truestar.errcontract.render(doc)`):

```text
== USAGE ERROR =================================================== TS021 error

argument command: invalid choice: 'chek'; did you mean 'check'?

Fix: Fix the arguments or the setting named in the message (a misspelled `truestar.options` name
     comes with the nearest names); `truestar <command> --help` lists the valid ones (for example
     `--sweep` cannot be combined with `--backward`).
     'chek' -> 'check' (review)
Docs: https://sharvenrane.github.io/truestar/ERRORS/#ts021
```

The object of that error:

```json
{
  "schema": "truestar.error/2",
  "code": "TS021",
  "slug": "usage_error",
  "severity": "error",
  "category": "input",
  "message": "argument command: invalid choice: 'chek'; did you mean 'check'?",
  "diagnosis": {"summary": "argument command: invalid choice: 'chek'; did you mean 'check'?", "detail": [],
                "meaning": "The command line or tool arguments are invalid, ..."},
  "location": null,
  "expected": null,
  "actual": null,
  "fix": {"text": "Fix the arguments or the setting named in the message ...", "applicability": "review",
          "edits": [{"kind": "replace_text", "old": "chek", "new": "check"}],
          "commands": ["truestar <command> --help"]},
  "retryable": false,
  "doc_url": "https://sharvenrane.github.io/truestar/ERRORS/#ts021",
  "doc_path": "docs/ERRORS.md#ts021",
  "exception": null
}
```

## JSON schema

`truestar.errcontract.ERROR_SCHEMA`, printed here; `tests/test_error_contract.py` checks that this block
equals it and validates the object of every registered code against it.

<!-- schema -->
```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$id": "truestar.error/2",
  "title": "Truestar error, contract v2",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema",
    "code",
    "slug",
    "severity",
    "category",
    "message",
    "diagnosis",
    "location",
    "expected",
    "actual",
    "fix",
    "retryable",
    "doc_url",
    "doc_path",
    "exception"
  ],
  "properties": {
    "schema": {
      "const": "truestar.error/2"
    },
    "code": {
      "type": "string",
      "pattern": "^TS[0-9]{3,4}$"
    },
    "slug": {
      "type": "string",
      "pattern": "^[a-z0-9_]+$"
    },
    "severity": {
      "enum": [
        "error",
        "warning",
        "info"
      ]
    },
    "category": {
      "enum": [
        "numerics",
        "input",
        "unsupported",
        "environment",
        "placement",
        "resource",
        "execution",
        "integrity",
        "internal",
        "report"
      ]
    },
    "message": {
      "type": "string"
    },
    "diagnosis": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "summary",
        "detail",
        "meaning"
      ],
      "properties": {
        "summary": {
          "type": "string"
        },
        "detail": {
          "type": "array",
          "items": {
            "type": "string"
          }
        },
        "meaning": {
          "type": "string"
        }
      }
    },
    "location": {
      "type": [
        "object",
        "null"
      ],
      "additionalProperties": false,
      "required": [
        "file",
        "line",
        "function",
        "user_code",
        "op",
        "source"
      ],
      "properties": {
        "file": {
          "type": [
            "string",
            "null"
          ]
        },
        "line": {
          "type": [
            "integer",
            "null"
          ]
        },
        "function": {
          "type": [
            "string",
            "null"
          ]
        },
        "user_code": {
          "type": "boolean"
        },
        "op": {
          "type": [
            "string",
            "null"
          ]
        },
        "source": {
          "type": [
            "string",
            "null"
          ]
        }
      }
    },
    "expected": {},
    "actual": {},
    "fix": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "text",
        "applicability",
        "edits",
        "commands"
      ],
      "properties": {
        "text": {
          "type": "string"
        },
        "applicability": {
          "enum": [
            "machine",
            "review",
            "manual"
          ]
        },
        "edits": {
          "type": "array",
          "items": {
            "type": "object",
            "required": [
              "kind"
            ],
            "properties": {
              "kind": {
                "enum": [
                  "replace_text",
                  "set_argument",
                  "set_env",
                  "run_command"
                ]
              },
              "file": {
                "type": [
                  "string",
                  "null"
                ]
              },
              "line": {
                "type": [
                  "integer",
                  "null"
                ]
              },
              "old": {},
              "new": {},
              "name": {
                "type": [
                  "string",
                  "null"
                ]
              },
              "value": {},
              "command": {
                "type": [
                  "string",
                  "null"
                ]
              }
            }
          }
        },
        "commands": {
          "type": "array",
          "items": {
            "type": "string"
          }
        }
      }
    },
    "retryable": {
      "type": "boolean"
    },
    "doc_url": {
      "type": "string"
    },
    "doc_path": {
      "type": "string"
    },
    "exception": {
      "type": [
        "string",
        "null"
      ]
    }
  }
}
```
