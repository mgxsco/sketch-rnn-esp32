# Desktop test build for Sketch-RNN

CC = gcc
CFLAGS = -O2 -Wall -Wextra -std=c99
LDFLAGS = -lm

# Source files
SKETCH_RNN_DIR = ../esp32/components/sketch_rnn
TEST_SRC = test_sketch_rnn.c

# Targets
all: test_sketch_rnn

# Compile sketch_rnn.c from its directory so __has_include finds weights
sketch_rnn.o:
	cd $(SKETCH_RNN_DIR) && $(CC) $(CFLAGS) -I. -c sketch_rnn.c -o $(CURDIR)/sketch_rnn.o

test_sketch_rnn.o: $(TEST_SRC)
	$(CC) $(CFLAGS) -I$(SKETCH_RNN_DIR) -c $(TEST_SRC) -o $@

test_sketch_rnn: test_sketch_rnn.o sketch_rnn.o
	$(CC) -o $@ $^ $(LDFLAGS)

# Run tests
test: test_sketch_rnn
	./test_sketch_rnn --seed 12345 --format svg > test_output.svg
	@echo "Generated test_output.svg"
	./test_sketch_rnn --seed 12345 --format json > test_output.json
	@echo "Generated test_output.json"

# Generate multiple samples
samples: test_sketch_rnn
	@mkdir -p samples
	@for i in 1 2 3 4 5; do \
		./test_sketch_rnn --seed $$i --format svg > samples/sample_$$i.svg; \
		echo "Generated samples/sample_$$i.svg"; \
	done

clean:
	rm -f test_sketch_rnn test_output.svg test_output.json *.o
	rm -rf samples

.PHONY: all test samples clean
