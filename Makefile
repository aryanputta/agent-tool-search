PREFIX ?= /usr/local
CARGO ?= cargo
export PATH := $(HOME)/.elan/bin:$(PATH)

.PHONY: build test test-c prove verify bench install install-c clean

build:
	$(CARGO) build --release --bins

test:
	$(CARGO) test --release
	$(CARGO) clippy --all-targets -- -D warnings

test-c:
	$(MAKE) -C c CC=gcc test

prove:
	cd proofs && lake build && lake build verify-spec

verify: build
	./target/release/agent-tool-search verify

bench: build
	./target/release/agent-tool-search bench --tools 128 --turns 8 --dialogue-tokens 80 --include-search-hop
	@if [ -x c/ats-c ]; then ./c/ats-c bench --turns 8; fi

install:
	$(CARGO) install --path . --force

install-c:
	$(MAKE) -C c CC=gcc install PREFIX=$(PREFIX)

clean:
	$(CARGO) clean
	$(MAKE) -C c clean
	rm -rf proofs/.lake
