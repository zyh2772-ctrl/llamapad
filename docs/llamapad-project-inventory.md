# llamapad Project Inventory

## Project Identity

- Project directory: `/Users/zyh/Desktop/ceshi123/llamapad`
- Project name: `llamapad`
- Language: `Go`
- Current role: local `llama.cpp` / `llama-server` terminal control console

## Core Runtime Files

- `main.go`
  - TUI main program
  - runtime state management
  - instance lifecycle handling
  - health-check handling
- `launch.go`
  - launch spec definition
  - command argument generation
  - runtime parameter recommendation helpers
- `discovery.go`
  - GGUF model discovery
  - cache path resolution
  - `mmproj` matching
- `metadata.go`
  - model metadata loading and enrichment
- `workflows.go`
  - save / load / launch workflow groups
- `benchmark.go`
  - benchmark execution and result handling
- `playground.go`
  - prompt playground request path
- `logs.go`
  - instance log persistence and log utilities

## Build And Dependency Files

- `go.mod`
- `go.sum`
- `Makefile`

## Binary And Runtime Data

- `llamapad`
  - built binary
- `config.json`
  - current local runtime config
- `logs/`
  - persisted instance logs

## Tests

- `main_test.go`
  - current main test file for metadata, validation, export, health-check, and related runtime behavior

## Documentation

- `README.md`
  - main project documentation
- `docs/llamapad-priority-roadmap.md`
  - project roadmap-style document
- `docs/llamapad-project-inventory.md`
  - this inventory file

## Assets

- `templates/`
  - template assets used by the project

## What Belongs To llamapad

Belongs to the project:

- Go source files
- `README.md`
- `Makefile`
- `go.mod` / `go.sum`
- `templates/`
- `logs/`
- `config.json`
- `docs/llamapad-*`

## What Does Not Belong To llamapad

OpenCode globalization research no longer belongs here.

It has been moved to:

- `/Users/zyh/Desktop/ceshi123/opencode-global-research`

## Current Health Check

Verified after separation:

- `go test ./...` passes in `/Users/zyh/Desktop/ceshi123/llamapad`

## Note On Nearby Directory

There is another directory next to this project:

- `/Users/zyh/Desktop/ceshi123/llamapad-github-ready`

It appears to be a separate copy/export of the `llamapad` project intended for GitHub-facing cleanup or publishing.

Observed characteristics:

- has its own `.git/`
- contains core Go source files
- contains `docs/`
- does not include the OpenCode globalization research tree that was removed from `llamapad`

So it should currently be treated as:

- a separate project copy or publishing-prep copy

not as the active working directory unless explicitly chosen.
