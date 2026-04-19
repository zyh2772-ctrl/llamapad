PREFIX ?= /usr/local/bin
BIN     = llamapad

.PHONY: build test test-race cover lint check install uninstall clean

build:
	go build -o $(BIN) .

test:
	go test ./...

test-race:
	go test -race ./...

cover:
	go test -coverprofile=coverage.out ./...
	go tool cover -func=coverage.out

lint:
	@if command -v golangci-lint >/dev/null 2>&1; then \
		golangci-lint run; \
	else \
		go vet ./...; \
	fi

check: test test-race lint

install: build
	sudo install -m 755 $(BIN) $(PREFIX)/$(BIN)

uninstall:
	sudo rm -f $(PREFIX)/$(BIN)

clean:
	rm -f $(BIN) coverage.out
