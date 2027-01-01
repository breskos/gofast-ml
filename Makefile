# SPDX-License-Identifier: Apache-2.0
# Every src/*.c is part of the library and every tests/test_*.c is a test
# program, so new files need no change here.
CC ?= cc
AR ?= ar
CFLAGS ?= -O2
WARN = -std=c99 -Wall -Wextra -Wpedantic -Werror
# Fused multiply-add changes the last bits, so results would depend on the CPU.
FLOAT = -ffp-contract=off
CPPFLAGS += -Iinclude
DEPFLAGS = -MMD -MP
HOSTED ?= 1
COVERAGE_MIN ?= 99

# Sources that need strtod/snprintf-style hosted library functions or threads.
HOSTED_SOURCES = src/parse.c src/persist.c src/persist_online.c src/pipeline.c src/schema.c \
	src/model.c src/records.c src/records_file.c src/encoder_file.c src/model_file.c src/threads.c src/text.c
# Only threads.c needs them.
THREADS = -pthread
ifeq ($(HOSTED),0)
THREADS =
BUILD ?= build/embedded
SOURCES = $(filter-out $(HOSTED_SOURCES),$(sort $(wildcard src/*.c)))
else
BUILD ?= build
SOURCES = $(sort $(wildcard src/*.c))
endif
OBJECTS = $(SOURCES:src/%.c=$(BUILD)/%.o)
TESTS = $(patsubst tests/%.c,$(BUILD)/%,$(sort $(wildcard tests/test_*.c)))
EXAMPLES = $(patsubst examples/%.c,$(BUILD)/examples/%,$(sort $(wildcard examples/*.c)))

# On macOS the LLVM tools are only reachable through xcrun.
LLVM_COV ?= $(shell command -v llvm-cov || xcrun --find llvm-cov 2>/dev/null || echo llvm-cov)
LLVM_PROFDATA ?= $(shell command -v llvm-profdata || xcrun --find llvm-profdata 2>/dev/null || echo llvm-profdata)
COVERAGE = $(BUILD)/coverage
COVERAGE_BINARIES = $(COVERAGE)/$(notdir $(firstword $(TESTS))) \
	$(patsubst $(BUILD)/%,-object=$(COVERAGE)/%,$(wordlist 2,999,$(TESTS)) $(OBJECTS))

.PHONY: all test cli check-cli bench embedded-size device onnx-models install examples sanitize coverage coverage-report clean
.SECONDARY:
all: $(BUILD)/libgofast.a

# The command needs POSIX for its clock and its HTTP server.
CLI_OBJECTS = $(patsubst cli/%.c,$(BUILD)/cli/%.o,$(sort $(wildcard cli/*.c)))
$(BUILD)/cli/%.o: cli/%.c | $(BUILD)/cli
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLOAT) $(WARN) $(DEPFLAGS) -c $< -o $@
$(BUILD)/gofast: $(CLI_OBJECTS) $(BUILD)/libgofast.a
	$(CC) $(CFLAGS) $(CLI_OBJECTS) $(BUILD)/libgofast.a -lm $(THREADS) -o $@
cli: $(BUILD)/gofast
check-cli: $(BUILD)/gofast
	sh tests/cli.sh $(BUILD)/gofast
PREFIX ?= /usr/local
install: $(BUILD)/gofast $(BUILD)/libgofast.a
	mkdir -p $(DESTDIR)$(PREFIX)/bin $(DESTDIR)$(PREFIX)/lib $(DESTDIR)$(PREFIX)/include/gofast
	cp $(BUILD)/gofast $(DESTDIR)$(PREFIX)/bin/
	cp $(BUILD)/libgofast.a $(DESTDIR)$(PREFIX)/lib/
	cp include/gofast/*.h $(DESTDIR)$(PREFIX)/include/gofast/

$(BUILD) $(BUILD)/examples $(BUILD)/cli:
	mkdir -p $@
$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLOAT) $(WARN) $(DEPFLAGS) -c $< -o $@
$(BUILD)/libgofast.a: $(OBJECTS)
	rm -f $@
	$(AR) rcs $@ $^
$(BUILD)/test_%: tests/test_%.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLOAT) $(WARN) $(DEPFLAGS) $< $(BUILD)/libgofast.a -lm $(THREADS) -o $@
$(BUILD)/examples/%: examples/%.c $(BUILD)/libgofast.a | $(BUILD)/examples
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLOAT) $(WARN) $(DEPFLAGS) $< $(BUILD)/libgofast.a -lm $(THREADS) -o $@
$(BUILD)/check_coverage: tools/check_coverage.c | $(BUILD)
	$(CC) -O2 $(WARN) $< -o $@

$(BUILD)/bench: bench/bench.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLOAT) $(WARN) $(DEPFLAGS) $< $(BUILD)/libgofast.a -lm $(THREADS) -o $@
bench: $(BUILD)/bench
	$(BUILD)/bench
# Code size of the embedded profile, compiled with clang for a Cortex-M4.
embedded-size:
	sh tools/embedded/size.sh

# The same program here and on an emulated Cortex-M4F; needs an Arm compiler and QEMU.
device:
	sh tools/device/run.sh
# One ONNX file per kind of model with its outputs, for tools/onnxruntime/check.py.
onnx-models: $(BUILD)/libgofast.a
	mkdir -p $(BUILD)/onnx
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLOAT) $(WARN) tools/onnxruntime/models.c $(BUILD)/libgofast.a -lm $(THREADS) -o $(BUILD)/onnx-models
	$(BUILD)/onnx-models $(BUILD)/onnx

test: $(TESTS)
	@set -e; for test in $(TESTS); do ./$$test; done
examples: $(EXAMPLES)

sanitize:
	$(MAKE) clean BUILD=$(BUILD)/sanitize
	$(MAKE) test BUILD=$(BUILD)/sanitize CFLAGS='-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer'

coverage-report:
	$(MAKE) clean BUILD=$(COVERAGE)
	LLVM_PROFILE_FILE=$(COVERAGE)/coverage-%p.profraw $(MAKE) test BUILD=$(COVERAGE) CC=clang CFLAGS='-O0 -g -fprofile-instr-generate -fcoverage-mapping'
	$(LLVM_PROFDATA) merge -sparse $(COVERAGE)/coverage-*.profraw -o $(COVERAGE)/coverage.profdata
	$(LLVM_COV) report $(COVERAGE_BINARIES) -instr-profile=$(COVERAGE)/coverage.profdata $(SOURCES)
# Objects are listed besides the test programs because a static archive does
# not link unused modules, and those must count as uncovered.
coverage: coverage-report $(BUILD)/check_coverage
	$(LLVM_COV) export -summary-only $(COVERAGE_BINARIES) -instr-profile=$(COVERAGE)/coverage.profdata $(SOURCES) | ./$(BUILD)/check_coverage $(COVERAGE_MIN)

clean:
	rm -rf $(BUILD)

-include $(wildcard $(BUILD)/*.d) $(wildcard $(BUILD)/examples/*.d) $(wildcard $(BUILD)/cli/*.d)
