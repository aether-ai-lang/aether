# Aether for VS Code

Syntax highlighting, live `AE*` diagnostics, and one-click `fix_patch`
quickfixes for `.ae` files, powered by `aether lsp`.

## Build and install

Requires Python 3.11+, NumPy, Node.js, and an Aether source checkout.

```sh
npm install
npm run package
code --install-extension aether-lang-1.0.0.vsix
```

Set **Aether: Server Path** (`aether.serverPath`) to the absolute path of
`aether.py` in your checkout. Set **Aether: Python Path**
(`aether.pythonPath`) if `python` is not on your PATH. Open a `.ae` file to
start the language server.

## Features

- TextMate highlighting for intents, types, modifiers, and operators
- Diagnostics on open and every full-document change
- Quickfixes that apply the compiler's merged `fix_patch`
- stdio JSON-RPC language server (`python aether.py lsp`)
