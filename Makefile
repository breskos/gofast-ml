CC ?= cc
AR ?= ar
CFLAGS ?= -O2
WARN = -std=c99 -Wall -Wextra -Wpedantic -Werror
CPPFLAGS += -Iinclude
HOSTED ?= 1
ifeq ($(HOSTED),0)
BUILD ?= build/embedded
HOSTED_OBJECTS =
else
BUILD ?= build
HOSTED_OBJECTS = $(BUILD)/parse.o $(BUILD)/persist.o $(BUILD)/pipeline.o $(BUILD)/schema.o $(BUILD)/model.o $(BUILD)/model_logistic_state.o
endif
LLVM_COV ?= llvm-cov
LLVM_PROFDATA ?= llvm-profdata
# Static archives do not link unused modules into the existing test binaries.
# Include their instrumented objects explicitly so coverage counts new code.
COVERAGE_EXTRA_OBJECTS = $(foreach name,event event_state service model model_logistic_state ensemble auto frequency structured ip ordinal schema formatted datetime onnx interval loss loss_fit hoeffding logistic cluster pca calibration gbdt gbdt_shap gbdt_bins gbdt_train tune tune_linear explain pipeline series anomaly unicode batchnorm batch_network,-object=$(BUILD)/coverage/$(name).o)

.PHONY: all test sanitize coverage clean
all: $(BUILD)/libgofast.a
$(BUILD):
	mkdir -p $@
$(BUILD)/gofast.o: src/gofast.c include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/event.o: src/event.c include/gofast/event.h include/gofast/nn.h include/gofast/evaluation.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/event_state.o: src/event_state.c include/gofast/event.h include/gofast/nn.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/service.o: src/service.c include/gofast/service.h include/gofast/event.h include/gofast/nn.h include/gofast/evaluation.h include/gofast/drift.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/ensemble.o: src/ensemble.c include/gofast/ensemble.h include/gofast/linear.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/auto.o: src/auto.c include/gofast/auto.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/frequency.o: src/frequency.c include/gofast/encoder.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/structured.o: src/structured.c include/gofast/structured.h include/gofast/ip.h include/gofast/encoder.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/ip.o: src/ip.c include/gofast/ip.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/ordinal.o: src/ordinal.c include/gofast/ordinal.h include/gofast/encoder.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/formatted.o: src/formatted.c include/gofast/formatted.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/datetime.o: src/datetime.c include/gofast/datetime.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/onnx.o: src/onnx.c include/gofast/onnx.h include/gofast/gbdt.h include/gofast/batch_network.h include/gofast/nn.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/interval.o: src/interval.c include/gofast/interval.h include/gofast/nn.h include/gofast/gbdt.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/loss_fit.o: src/loss_fit.c include/gofast/loss.h include/gofast/nn.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/loss.o: src/loss.c include/gofast/loss.h include/gofast/nn.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/hoeffding.o: src/hoeffding.c include/gofast/hoeffding.h include/gofast/drift.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/evaluation.o: src/evaluation.c include/gofast/evaluation.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/linear.o: src/linear.c include/gofast/linear.h include/gofast/scaler.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/logistic.o: src/logistic.c include/gofast/linear.h include/gofast/scaler.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/cluster.o: src/cluster.c include/gofast/cluster.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/pca.o: src/pca.c include/gofast/pca.h include/gofast/scaler.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/calibration.o: src/calibration.c include/gofast/calibration.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/gbdt.o: src/gbdt.c include/gofast/gbdt.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/gbdt_shap.o: src/gbdt_shap.c include/gofast/gbdt.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/gbdt_bins.o: src/gbdt_bins.c include/gofast/gbdt.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/gbdt_train.o: src/gbdt_train.c include/gofast/gbdt.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/tune.o: src/tune.c include/gofast/tune.h include/gofast/linear.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/tune_linear.o: src/tune_linear.c include/gofast/tune.h include/gofast/linear.h include/gofast/evaluation.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/explain.o: src/explain.c include/gofast/explain.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/schema.o: src/schema.c include/gofast/schema.h include/gofast/pipeline.h include/gofast/parse.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/model_logistic_state.o: src/model_logistic_state.c include/gofast/model.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/model.o: src/model.c include/gofast/model.h include/gofast/pipeline.h include/gofast/calibration.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/pipeline.o: src/pipeline.c include/gofast/pipeline.h include/gofast/scaler.h include/gofast/structured.h include/gofast/ip.h include/gofast/ordinal.h include/gofast/formatted.h include/gofast/datetime.h include/gofast/interval.h include/gofast/hoeffding.h include/gofast/encoder.h include/gofast/nn.h include/gofast/batch_network.h include/gofast/parse.h include/gofast/linear.h include/gofast/gbdt.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/series.o: src/series.c include/gofast/series.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/anomaly.o: src/anomaly.c include/gofast/anomaly.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/scaler.o: src/scaler.c include/gofast/scaler.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/drift.o: src/drift.c include/gofast/drift.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/nn.o: src/nn.c include/gofast/nn.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/batchnorm.o: src/batchnorm.c include/gofast/batchnorm.h include/gofast/nn.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/batch_network.o: src/batch_network.c include/gofast/batch_network.h include/gofast/batchnorm.h include/gofast/nn.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/fit.o: src/fit.c include/gofast/nn.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/csv.o: src/csv.c include/gofast/csv.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/split.o: src/split.c include/gofast/split.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/encoder.o: src/encoder.c include/gofast/encoder.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/unicode.o: src/unicode.c src/unicode_tables.h include/gofast/encoder.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/online.o: src/online.c include/gofast/online.h include/gofast/nn.h include/gofast/evaluation.h include/gofast/drift.h include/gofast/split.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/parse.o: src/parse.c include/gofast/parse.h include/gofast/csv.h include/gofast/gofast.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/persist.o: src/persist.c include/gofast/persist.h include/gofast/model.h include/gofast/parse.h include/gofast/scaler.h include/gofast/nn.h include/gofast/batchnorm.h include/gofast/batch_network.h include/gofast/cluster.h include/gofast/pca.h include/gofast/linear.h include/gofast/gbdt.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) -c $< -o $@
$(BUILD)/libgofast.a: $(BUILD)/event.o $(BUILD)/event_state.o $(BUILD)/service.o $(BUILD)/ensemble.o $(BUILD)/auto.o $(BUILD)/frequency.o $(BUILD)/structured.o $(BUILD)/ip.o $(BUILD)/ordinal.o $(BUILD)/formatted.o $(BUILD)/datetime.o $(BUILD)/onnx.o $(BUILD)/interval.o $(BUILD)/loss_fit.o $(BUILD)/loss.o $(BUILD)/hoeffding.o $(BUILD)/gofast.o $(BUILD)/evaluation.o $(BUILD)/linear.o $(BUILD)/logistic.o $(BUILD)/cluster.o $(BUILD)/pca.o $(BUILD)/calibration.o $(BUILD)/gbdt.o $(BUILD)/gbdt_shap.o $(BUILD)/gbdt_bins.o $(BUILD)/gbdt_train.o $(BUILD)/tune.o $(BUILD)/tune_linear.o $(BUILD)/explain.o $(BUILD)/series.o $(BUILD)/anomaly.o $(BUILD)/scaler.o $(BUILD)/drift.o $(BUILD)/nn.o $(BUILD)/batchnorm.o $(BUILD)/batch_network.o $(BUILD)/fit.o $(BUILD)/csv.o $(BUILD)/split.o $(BUILD)/encoder.o $(BUILD)/unicode.o $(BUILD)/online.o $(HOSTED_OBJECTS)
	rm -f $@
	$(AR) rcs $@ $^
$(BUILD)/test_gofast: tests/test_gofast.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_evaluation: tests/test_evaluation.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_linear: tests/test_linear.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_scaler: tests/test_scaler.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_drift: tests/test_drift.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_nn: tests/test_nn.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_csv: tests/test_csv.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_split: tests/test_split.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_encoder: tests/test_encoder.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_online: tests/test_online.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_mutations: tests/test_mutations.c include/gofast/persist.h $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_parse: tests/test_parse.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
$(BUILD)/test_persist: tests/test_persist.c $(BUILD)/libgofast.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(WARN) $< $(BUILD)/libgofast.a -lm -o $@
test: $(BUILD)/test_gofast $(BUILD)/test_evaluation $(BUILD)/test_linear $(BUILD)/test_scaler $(BUILD)/test_drift $(BUILD)/test_nn $(BUILD)/test_csv $(BUILD)/test_split $(BUILD)/test_encoder $(BUILD)/test_online $(BUILD)/test_mutations $(BUILD)/test_parse $(BUILD)/test_persist
	./$(BUILD)/test_gofast
	./$(BUILD)/test_evaluation
	./$(BUILD)/test_linear
	./$(BUILD)/test_scaler
	./$(BUILD)/test_drift
	./$(BUILD)/test_nn
	./$(BUILD)/test_csv
	./$(BUILD)/test_split
	./$(BUILD)/test_encoder
	./$(BUILD)/test_online
	./$(BUILD)/test_mutations
	./$(BUILD)/test_parse
	./$(BUILD)/test_persist
sanitize:
	$(MAKE) clean BUILD=$(BUILD)/sanitize
	$(MAKE) test BUILD=$(BUILD)/sanitize CFLAGS='-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer'
coverage:
	$(MAKE) clean BUILD=$(BUILD)/coverage
	LLVM_PROFILE_FILE=$(BUILD)/coverage/coverage-%p.profraw $(MAKE) test BUILD=$(BUILD)/coverage CC=clang CFLAGS='-O0 -g -fprofile-instr-generate -fcoverage-mapping'
	$(LLVM_PROFDATA) merge -sparse $(BUILD)/coverage/coverage-*.profraw -o $(BUILD)/coverage/coverage.profdata
	$(LLVM_COV) report $(BUILD)/coverage/test_gofast -object=$(BUILD)/coverage/test_evaluation -object=$(BUILD)/coverage/test_linear -object=$(BUILD)/coverage/test_scaler -object=$(BUILD)/coverage/test_drift -object=$(BUILD)/coverage/test_nn -object=$(BUILD)/coverage/test_csv -object=$(BUILD)/coverage/test_split -object=$(BUILD)/coverage/test_encoder -object=$(BUILD)/coverage/test_online -object=$(BUILD)/coverage/test_mutations -object=$(BUILD)/coverage/test_parse -object=$(BUILD)/coverage/test_persist $(COVERAGE_EXTRA_OBJECTS) -instr-profile=$(BUILD)/coverage/coverage.profdata src/*.c
	$(LLVM_COV) export $(BUILD)/coverage/test_gofast -object=$(BUILD)/coverage/test_evaluation -object=$(BUILD)/coverage/test_linear -object=$(BUILD)/coverage/test_scaler -object=$(BUILD)/coverage/test_drift -object=$(BUILD)/coverage/test_nn -object=$(BUILD)/coverage/test_csv -object=$(BUILD)/coverage/test_split -object=$(BUILD)/coverage/test_encoder -object=$(BUILD)/coverage/test_online -object=$(BUILD)/coverage/test_mutations -object=$(BUILD)/coverage/test_parse -object=$(BUILD)/coverage/test_persist $(COVERAGE_EXTRA_OBJECTS) -instr-profile=$(BUILD)/coverage/coverage.profdata src/*.c | python3 tests/check_coverage.py
clean:
	rm -rf $(BUILD)
