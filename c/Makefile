CC ?= gcc
# Prefer gcc: clang on this image may lack compiler-rt ASan archives.
PREFIX ?= /usr/local
CFLAGS ?= -std=c11 -Wall -Wextra -Werror -O3 -fPIC
CPPFLAGS += -Iinclude
LDFLAGS ?=
LIBS ?= -lm

SRC := src/ats.c
OBJ := src/ats.o
CLI_OBJ := src/cli.o

.PHONY: all clean test install shared static cli

all: static shared cli

src/ats.o: src/ats.c include/agent_tool_search.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c src/ats.c -o src/ats.o

src/cli.o: src/cli.c include/agent_tool_search.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -c src/cli.c -o src/cli.o

static: libagent_tool_search.a
libagent_tool_search.a: src/ats.o
	ar rcs $@ src/ats.o

shared: libagent_tool_search.so
libagent_tool_search.so: src/ats.o
	$(CC) -shared -o $@ src/ats.o $(LIBS)

cli: ats-c
ats-c: src/ats.o src/cli.o
	$(CC) $(CFLAGS) -o $@ src/ats.o src/cli.o $(LIBS)

tests/test_invariants: tests/test_invariants.c src/ats.c include/agent_tool_search.h
	$(CC) -std=c11 -Wall -Wextra -Werror -O1 -g -fsanitize=address,undefined \
		-fno-omit-frame-pointer $(CPPFLAGS) -o $@ tests/test_invariants.c src/ats.c $(LIBS)

test: tests/test_invariants ats-c
	ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
		./tests/test_invariants
	./ats-c spec ../spec/diff_vectors.txt > /tmp/ats-c-spec.out
	@echo "ats-c spec wrote /tmp/ats-c-spec.out"

install: all
	install -d $(DESTDIR)$(PREFIX)/lib $(DESTDIR)$(PREFIX)/include $(DESTDIR)$(PREFIX)/bin \
		$(DESTDIR)$(PREFIX)/lib/pkgconfig
	install -m 644 libagent_tool_search.a $(DESTDIR)$(PREFIX)/lib/
	install -m 755 libagent_tool_search.so $(DESTDIR)$(PREFIX)/lib/
	install -m 644 include/agent_tool_search.h $(DESTDIR)$(PREFIX)/include/
	install -m 755 ats-c $(DESTDIR)$(PREFIX)/bin/
	sed -e 's|@PREFIX@|$(PREFIX)|g' -e 's|@VERSION@|0.1.0|g' \
		agent_tool_search.pc.in > $(DESTDIR)$(PREFIX)/lib/pkgconfig/agent_tool_search.pc

clean:
	rm -f src/*.o libagent_tool_search.a libagent_tool_search.so ats-c tests/test_invariants
