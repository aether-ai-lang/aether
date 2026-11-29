"use strict";

const path = require("path");
const vscode = require("vscode");
const { LanguageClient } = require("vscode-languageclient/node");

let client = null;

function activate(context) {
  const config = vscode.workspace.getConfiguration("aether");
  const configuredServer = config.get("serverPath", "").trim();
  const serverPath = configuredServer || path.join(context.extensionPath, "..", "..", "aether.py");
  const pythonPath = config.get("pythonPath", "python");
  const workspaceFolder = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;

  // ServerOptions and LanguageClientOptions are object types, not constructors.
  const serverOptions = {
    command: pythonPath,
    args: ["-u", serverPath, "lsp"],
    options: { cwd: workspaceFolder || context.extensionPath },
  };
  const clientOptions = {
    documentSelector: [{ scheme: "file", language: "aether" }],
    synchronize: {
      fileEvents: vscode.workspace.createFileSystemWatcher("**/*.ae"),
    },
  };

  client = new LanguageClient(
    "aether-lsp",
    "Aether Language Server",
    serverOptions,
    clientOptions,
  );
  context.subscriptions.push(client);
  client.start();
}

function deactivate() {
  return client ? client.stop() : undefined;
}

module.exports = { activate, deactivate };
